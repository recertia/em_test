"""Time-loop runner: segments, CFL/halving, landing, steady, outcomes.

Implements S5.5 (dt policy, halving, landing), S5.6 restart semantics, S6
per-step invariant gates, and S7.2/S17 outcomes. The core writes no
files itself: M2 artefacts (snapshots, checkpoints, features, JSONL)
flow through the optional writer/sink hooks (all None by default).
"""

from __future__ import annotations

import logging
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cfd_search.benchmarks import cylinder, mms
from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry import tierc as tierc_mod
from cfd_search.geometry.mask import SolidInput
from cfd_search.geometry.tierc import GhostField
from cfd_search.serialize.config import ValidatedConfig, validate_config
from cfd_search.solver import boundary, divgrad, invariants, poisson, projection, schemes
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import (
    CompatibilityError,
    ConfigurationError,
    HelmholtzNonConvergenceError,
    SolverNonConvergenceError,
)
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

MAX_HALVINGS = 3
# Snap-to-t_end below this fraction of dt: avoids degenerate landing steps
# (a <=1e-9*dt step evolves nothing but costs a full solve plus a flush).
SNAP_REL = 1e-9

AbortHook = Callable[[int, float], bool]
EventSink = Callable[[dict[str, Any]], None]
StateSink = Callable[[SimState], str]
BoundaryHook = Callable[[SimState, Grid, int, float], None]

LOG = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Complete in-memory outcome of one ``run``/``restart_run`` call."""

    run_id: str
    outcome: str
    failure_detail: str | None
    traceback_str: str | None
    state: SimState
    events: list[dict[str, Any]]
    steps_taken: int
    steady_reached: bool
    dt_history: list[float]
    bootstrap_count: int
    u_ref: float
    l_ref: float
    ke_bound: float
    pressure_solver_detail: str = ""


@dataclass
class _Scales:
    u_ref: float
    l_ref: float
    ke_bound: float
    nu: float


class _Emitter:
    """Numbered S7.6-envelope event records for one execution."""

    def __init__(self, run_id: str, sink: EventSink | None = None) -> None:
        self._run_id = run_id
        self._seq = 0
        self.events: list[dict[str, Any]] = []
        self._sink = sink

    def __call__(self, level: str, event: str, step: int, sim_time: float, **data: Any) -> None:
        self._seq += 1
        record = {
            "sequence_no": self._seq,
            "timestamp": datetime.now(UTC).isoformat(),
            "level": level,
            "event": event,
            "run_id": self._run_id,
            "step": step,
            "sim_time": sim_time,
        }
        record.update(data)
        self.events.append(record)
        if self._sink is not None:
            try:
                self._sink(record)
            except Exception as exc:
                print(f"event sink failed: {exc}", file=sys.stderr)


class _ForwardingHandler(logging.Handler):
    """Forward ``cfd_search.*`` stdlib records into the run event stream."""

    def __init__(self) -> None:
        super().__init__()
        self._emit: Callable[..., None] | None = None
        self._state: SimState | None = None

    def bind(self, emit: Callable[..., None], state: SimState) -> None:
        self._emit = emit
        self._state = state

    def unbind(self) -> None:
        self._emit = None
        self._state = None

    def emit(self, record: logging.LogRecord) -> None:
        if self._emit is None or self._state is None:
            return
        if record.levelno >= logging.ERROR:
            level = "error"
        elif record.levelno >= logging.WARNING:
            level = "warning"
        else:
            level = "info"
        self._emit(
            level,
            "log",
            self._state.step,
            self._state.t,
            message=record.getMessage(),
            logger=record.name,
        )


_BRIDGE = _ForwardingHandler()


_BRIDGE_LEVEL: int | None = None


def _attach_bridge(emit: _Emitter, state: SimState) -> None:
    global _BRIDGE_LEVEL
    _BRIDGE.bind(emit, state)
    logger = logging.getLogger("cfd_search")
    if _BRIDGE not in logger.handlers:
        _BRIDGE_LEVEL = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(_BRIDGE)


def _detach_bridge() -> None:
    global _BRIDGE_LEVEL
    logger = logging.getLogger("cfd_search")
    if _BRIDGE in logger.handlers:
        logger.removeHandler(_BRIDGE)
    if _BRIDGE_LEVEL is not None:
        logger.setLevel(_BRIDGE_LEVEL)
        _BRIDGE_LEVEL = None
    _BRIDGE.unbind()


def s_conv(state: SimState, grid: Grid, mask: SolidInput = None) -> float:
    """Convective rate ``max_fluid(|u_c|/dx + |v_c|/dy + |w_c|/dz)`` (S5.5)."""
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    rate = np.abs(uc) / grid.dx + np.abs(vc) / grid.dy + np.abs(wc) / grid.dz
    fluid = ~maskmod.as_solid(mask, grid)
    if not bool(fluid.any()):
        raise ConfigurationError("no fluid cells for s_conv")
    return float(rate[fluid].max())


def dt_diffusion(nu: float, grid: Grid) -> float:
    """Explicit diffusion limit ``1/(2 nu sum 1/h^2)`` (S5.5)."""
    return 1.0 / (2.0 * nu * (1.0 / grid.dx**2 + 1.0 / grid.dy**2 + 1.0 / grid.dz**2))


def build_initial_state(validated: ValidatedConfig) -> SimState:
    """Sample the configured IC, enforce faces, and set the pressure kind.

    Prescribed faces follow the boundary conditions (BCs win over the
    analytic/preset field). ``projected_initial`` projects once with an
    arbitrary dt of 1.0 (the projection is dt-independent up to solver
    tolerance); ``mms_b4`` samples the B1 field (B4 is B1 on the
    production path).
    """
    grid = validated.grid
    bcs = validated.bcs
    cfg = validated.config
    vel = cfg["initial_condition"]["velocity"]
    kind = vel["kind"]
    if kind == "zero":
        u = np.zeros(grid.shape_u, dtype=np.float64)
        v = np.zeros(grid.shape_v, dtype=np.float64)
        w = np.zeros(grid.shape_w, dtype=np.float64)
    elif kind == "uniform":
        vec = vel["vector"]
        u = np.full(grid.shape_u, float(vec[0]), dtype=np.float64)
        v = np.full(grid.shape_v, float(vec[1]), dtype=np.float64)
        w = np.full(grid.shape_w, float(vec[2]), dtype=np.float64)
    elif kind == "named_analytic":
        ident = vel["analytic_id"]
        if ident == "mms_b2":
            u, v, w = mms.b2_velocity_faces(grid)
        elif ident in ("mms_b1", "mms_b4"):
            u, v, w = mms.b1_velocity_faces(grid, 0.0)
        elif ident in ("cylinder_base", "cylinder_perturbed"):
            seed = int(cfg["random"]["seed"])
            return cylinder.cylinder_initial_state(
                grid,
                bcs,
                build_mask(validated),
                seed,
                perturbed=(ident == "cylinder_perturbed"),
            )
        else:
            raise ConfigurationError(f"velocity.analytic_id: unknown {ident!r}")
    else:
        raise ConfigurationError(f"velocity.kind: unknown {kind!r}")
    mask = build_mask(validated)
    boundary.enforce_face_velocities(u, v, w, grid, bcs)
    pressure_kind = cfg["initial_condition"]["pressure"]["kind"]
    if pressure_kind == "zero":
        phi: NDArray[np.float64] | None = np.zeros(grid.shape_c, dtype=np.float64)
    elif pressure_kind == "projected_initial":
        u, v, w, phi = projection.project(u, v, w, grid, bcs, mask, 1.0)
    else:
        raise ConfigurationError(f"pressure.kind: unknown {pressure_kind!r}")
    return SimState(u=u, v=v, w=w, phi=phi)


def _resolve_scales(
    validated: ValidatedConfig, state: SimState, mask: SolidInput = None
) -> _Scales:
    cfg = validated.config
    grid = validated.grid
    nu = float(cfg["materials"]["mu"]) / float(cfg["materials"]["rho"])
    l_ref = min(grid.x1 - grid.x0, grid.y1 - grid.y0, grid.z1 - grid.z0)
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    if not bool(fluid.any()):
        raise ConfigurationError("no fluid cells for scales")
    ke_c = uc * uc + vc * vc + wc * wc
    rms = float(np.sqrt(float(ke_c[fluid].mean())))
    initial_ke = invariants.specific_ke(state.u, state.v, state.w, grid, mask)
    chars = cfg["characteristics"]
    char_v = chars["characteristic_velocity"]
    force_v = chars["forcing_velocity"]
    configured = chars["ke_bound"]
    u_ref = invariants.resolve_u_ref(float(char_v) if char_v is not None else 0.0, rms, nu, l_ref)
    ke_bound = invariants.resolve_ke_bound(
        float(configured) if configured is not None else 0.0,
        float(force_v) if force_v is not None else 0.0,
        initial_ke,
    )
    return _Scales(u_ref=u_ref, l_ref=l_ref, ke_bound=ke_bound, nu=nu)


def _require_m4_scope(validated: ValidatedConfig) -> None:
    tier = validated.config["geometry"]["tier"]
    if tier == "A":
        raise ConfigurationError("geometry.tier 'A': Tier A solids are BC-declared (no SDF tier)")
    if tier not in ("none", "B", "C"):
        raise ConfigurationError(f"geometry.tier {tier!r}: M4 runs tiers none/B/C")


def build_mask(validated: ValidatedConfig) -> SolidInput:
    """Tier B/C solid geometry from the config SDF (None for tier none)."""
    geometry = validated.config["geometry"]
    if geometry["tier"] == "none":
        return None
    node = sdfmod.resolve_config_geometry(geometry)
    if node is None:
        raise ConfigurationError(f"geometry.tier {geometry['tier']!r} requires an SDF tree")
    return maskmod.tierb_from_sdf(node, validated.grid)


def build_ghost(validated: ValidatedConfig, mask: SolidInput) -> GhostField | None:
    """Tier C ghost field, or None for tiers none/B."""
    if validated.config["geometry"]["tier"] != "C":
        return None
    node = sdfmod.resolve_config_geometry(validated.config["geometry"])
    if node is None:
        raise ConfigurationError("geometry.tier 'C' requires an SDF tree")
    return tierc_mod.build_ghosts(node, validated.grid, maskmod.as_solid(mask, validated.grid))


def _initial_dt(
    validated: ValidatedConfig,
    state: SimState,
    scales: _Scales,
    mask: SolidInput = None,
) -> tuple[float, bool]:
    """Fresh-run dt0 per S5.5; fixed violations reject (never replaced)."""
    time = validated.config["time"]
    grid = validated.grid
    target = float(time["cfl_target"])
    rate = s_conv(state, grid, mask)
    dt_diff = dt_diffusion(scales.nu, grid)
    if time["dt_mode"] == "fixed":
        dt = float(time["dt_fixed"])
        cfl = dt * rate
        if cfl > target:
            raise ConfigurationError(
                f"time.dt_fixed: initial CFL {cfl} exceeds cfl_target {target} "
                "(rejected_configuration)"
            )
        if time["scheme"] == "explicit-ref" and dt > 0.9 * dt_diff:
            raise ConfigurationError(
                f"time.dt_fixed: {dt} exceeds 0.9 * dt_diff {0.9 * dt_diff} "
                "(rejected_configuration)"
            )
        return dt, False
    if rate == 0.0:
        expected = scales.u_ref * (1.0 / grid.dx + 1.0 / grid.dy + 1.0 / grid.dz)
        dt = min(float(time["t_end"]) / 10.0, target / expected)
        fallback = True
    else:
        dt = target / rate
        fallback = False
    if time["scheme"] == "explicit-ref":
        dt = min(dt, 0.9 * dt_diff)
    return dt, fallback


def _check_invariants(
    state: SimState,
    grid: Grid,
    bcs: DomainBCs,
    scales: _Scales,
    mask: SolidInput = None,
    ib: invariants.IbMasks | None = None,
) -> tuple[str, str, float] | None:
    """Post-step hard gates in S6 order; returns (check, detail, value)."""
    phi = state.phi
    assert phi is not None
    finite = invariants.check_finite(state.u, state.v, state.w, phi)
    if not finite.passed:
        return ("finite", "nan_detected", finite.value)
    div = invariants.check_divergence(
        state.u, state.v, state.w, grid, scales.u_ref, scales.l_ref, mask
    )
    if not div.passed:
        return ("divergence", "div_exceeded_gate", div.value)
    faces = invariants.check_boundary_faces(state.u, state.v, state.w, grid, bcs, mask, ib)
    if not faces.passed:
        return ("faces", "faces_exceeded_gate", faces.value)
    ke = invariants.specific_ke(state.u, state.v, state.w, grid, mask)
    if not invariants.check_ke(ke, scales.ke_bound).passed:
        return ("ke", "ke_exceeded_bound", ke)
    return None


def _execute(
    validated: ValidatedConfig,
    state: SimState,
    dt_current: float,
    scales: _Scales,
    fallback: bool,
    *,
    restarted: bool,
    should_abort: AbortHook | None,
    event_sink: EventSink | None = None,
    snapshot_writer: StateSink | None = None,
    checkpoint_writer: StateSink | None = None,
    feature_writer: StateSink | None = None,
    boundary_hook: BoundaryHook | None = None,
) -> RunResult:
    cfg = validated.config
    grid = validated.grid
    bcs = validated.bcs
    time = cfg["time"]
    run_id = str(cfg["run_id"])
    scheme = str(time["scheme"])
    target = float(time["cfl_target"])
    t_end = float(time["t_end"])
    max_steps = int(time["max_steps"])
    interval = int(cfg["checkpoint"]["interval_steps"])
    steady_mode = str(time["run_mode"]) == "steady"
    force = schemes.resolve_force(cfg["body_force"])
    mask = build_mask(validated)
    ghost = build_ghost(validated, mask)
    ib = tierc_mod.ib_masks(ghost) if ghost is not None else None
    ctx = schemes.StepContext(
        grid=grid,
        bcs=bcs,
        mask=mask,
        nu=scales.nu,
        force=force,
        pressure_method=str(cfg["pressure"]["method"]),
        ghost=ghost,
        pressure_rtol=float(cfg["pressure"].get("rtol", poisson.PRESSURE_RTOL)),
        pressure_max_iter=int(cfg["pressure"].get("max_iter", poisson.PRESSURE_MAX_ITER)),
    )
    emit = _Emitter(run_id, event_sink)
    _attach_bridge(emit, state)
    snap_interval = int(cfg["outputs"]["snapshot_interval_steps"])
    feat_interval = int(cfg["outputs"]["feature_interval_steps"])
    last_snapshot_step = -1
    last_feature_step = -1
    pressure_detail = ""
    dt_diff = dt_diffusion(scales.nu, grid)
    started_data: dict[str, Any] = {
        "scheme": scheme,
        "run_mode": str(time["run_mode"]),
        "dt": dt_current,
        "dt_diff": dt_diff,
        "s_conv": s_conv(state, grid, mask),
        "cfl_target": target,
    }
    if fallback:
        started_data["dt_fallback_zero_velocity"] = True
    emit("warning" if fallback else "info", "run_started", state.step, state.t, **started_data)
    if restarted:
        emit(
            "info",
            "restart_loaded",
            state.step,
            state.t,
            segment_id=state.segment_id,
            dt=dt_current,
        )
    snapshot = state.copy()
    seg_start_step = state.step
    steps_taken = 0
    bootstrap_count = 0
    sustain = 0
    dt_history: list[float] = []
    outcome: str | None = None
    detail: str | None = None
    tb: str | None = None
    steady_reached = False
    steady_tol = float(cfg["steady"]["residual_tolerance"]) if steady_mode else 0.0
    steady_sustain = int(cfg["steady"]["sustain_steps"]) if steady_mode else 0
    steady_max = int(cfg["steady"]["max_steps"]) if steady_mode else 0

    while True:
        remainder = t_end - state.t
        snap = dt_current * SNAP_REL
        if remainder <= snap:
            state.t = t_end
            break
        if should_abort is not None and should_abort(steps_taken, state.t):
            outcome, detail = "cancelled", None
            if checkpoint_writer is not None:
                try:
                    ckpt_path = checkpoint_writer(state)
                except Exception as exc:
                    emit("error", "checkpoint_write_failed", state.step, state.t, error=str(exc))
                    LOG.error("final checkpoint write failed: %s", exc)
                else:
                    emit(
                        "info",
                        "checkpoint_written",
                        state.step,
                        state.t,
                        path=ckpt_path,
                        final=True,
                    )
            break
        if boundary_hook is not None:
            boundary_hook(state, grid, steps_taken, state.t)
        rate = s_conv(state, grid, mask)
        cfl = dt_current * rate
        if cfl > target:
            if state.halving_count >= MAX_HALVINGS:
                emit(
                    "error",
                    "cfl_violation",
                    state.step,
                    state.t,
                    cfl=cfl,
                    cfl_target=target,
                    halving_count=state.halving_count,
                    dt_new=None,
                    restored_t=snapshot.t,
                    segment_start_step=seg_start_step,
                    halving_exhausted=True,
                )
                restored = snapshot.copy()
                state.u, state.v, state.w, state.phi = (
                    restored.u,
                    restored.v,
                    restored.w,
                    restored.phi,
                )
                state.t, state.step = restored.t, restored.step
                state.conv_prev, state.history_valid = None, False
                outcome, detail = "diverged", "cfl_halving_exhausted"
                break
            state.halving_count += 1
            dt_current /= 2.0
            state.dt = dt_current
            restored = snapshot.copy()
            state.u, state.v, state.w, state.phi = (
                restored.u,
                restored.v,
                restored.w,
                restored.phi,
            )
            state.t, state.step = restored.t, restored.step
            state.conv_prev, state.history_valid = None, False
            emit(
                "warning",
                "cfl_violation",
                state.step,
                state.t,
                cfl=cfl,
                cfl_target=target,
                halving_count=state.halving_count,
                dt_new=dt_current,
                restored_t=snapshot.t,
                segment_start_step=seg_start_step,
                halving_exhausted=False,
            )
            snapshot = state.copy()
            state.segment_id += 1
            seg_start_step = state.step
            continue
        landing = remainder < dt_current
        dt_step = remainder if landing else dt_current
        prev = (state.u.copy(), state.v.copy(), state.w.copy())
        info: schemes.ExRefInfo | schemes.AB2CNInfo | schemes.BootstrapInfo
        try:
            if scheme == "explicit-ref":
                info = schemes.explicit_ref_step(state, ctx, dt_step)
            elif state.history_valid and state.conv_prev is not None:
                info = schemes.ab2cn_step(state, ctx, dt_step)
            else:
                info = schemes.bootstrap_step(state, ctx, dt_step)
                bootstrap_count += 1
            if not pressure_detail:
                solved = info.pressure_info
                extra = ",".join(solved.transforms) if solved.transforms else solved.preconditioner
                pressure_detail = f"{solved.method}:{extra}"
        except HelmholtzNonConvergenceError:
            outcome, detail = "failed_pressure", "helmholtz_nonconvergence"
            break
        except CompatibilityError:
            outcome, detail = "failed_pressure", "incompatible_rhs"
            break
        except SolverNonConvergenceError:
            outcome, detail = "failed_pressure", "pressure_nonconvergence"
            break
        except ConfigurationError:
            _detach_bridge()
            raise
        except Exception:
            outcome, detail, tb = "crashed", None, traceback.format_exc()
            break
        dt_history.append(dt_step)
        steps_taken += 1
        failed = _check_invariants(state, grid, bcs, scales, mask, ib)
        if failed is not None:
            check, detail, value = failed
            emit(
                "error",
                "invariant_violation",
                state.step,
                state.t,
                check=check,
                detail=detail,
                value=value,
            )
            outcome = "diverged"
            break
        emit("info", "step_completed", state.step, state.t, dt=dt_step, cfl=cfl)
        if landing:
            state.t = t_end
            state.conv_prev, state.history_valid = None, False
            emit(
                "info",
                "segment_landing_step",
                state.step,
                state.t,
                dt_used=dt_step,
                reason="t_end",
            )
            snapshot = state.copy()
            state.segment_id += 1
            seg_start_step = state.step
        elif state.step % interval == 0:
            snapshot = state.copy()
            state.segment_id += 1
            seg_start_step = state.step
        if checkpoint_writer is not None and state.step % interval == 0:
            try:
                ckpt_path = checkpoint_writer(state)
            except Exception as exc:
                emit("error", "checkpoint_write_failed", state.step, state.t, error=str(exc))
                LOG.error("checkpoint write failed at step %s: %s", state.step, exc)
            else:
                emit("info", "checkpoint_written", state.step, state.t, path=ckpt_path)
        if snapshot_writer is not None and snap_interval > 0 and state.step % snap_interval == 0:
            try:
                snapshot_writer(state)
            except Exception as exc:
                emit("error", "hdf5_write_failed", state.step, state.t, error=str(exc))
                LOG.error("snapshot write failed at step %s: %s", state.step, exc)
            else:
                last_snapshot_step = state.step
        if feature_writer is not None and feat_interval > 0 and state.step % feat_interval == 0:
            try:
                feature_writer(state)
            except Exception as exc:
                LOG.error("feature write failed at step %s: %s", state.step, exc)
            else:
                last_feature_step = state.step
        if steady_mode:
            update = (
                max(
                    float(np.abs(state.u - prev[0]).max()),
                    float(np.abs(state.v - prev[1]).max()),
                    float(np.abs(state.w - prev[2]).max()),
                )
                / dt_step
            )
            if update < steady_tol:
                sustain += 1
            else:
                sustain = 0
            if sustain >= steady_sustain:
                steady_reached = True
                outcome = "completed"
                break
            if steps_taken >= steady_max:
                outcome, detail = "diverged", "steady_not_converged"
                break
        if state.step >= max_steps and t_end - state.t > dt_current * SNAP_REL:
            outcome, detail = "diverged", "max_steps_exceeded"
            break

    _detach_bridge()
    if outcome is None:
        if steady_mode and not steady_reached:
            outcome, detail = "diverged", "steady_not_converged"
        else:
            outcome, detail = "completed", None
    if outcome == "completed":
        if snapshot_writer is not None and last_snapshot_step != state.step:
            try:
                snapshot_writer(state)
            except Exception as exc:
                emit("error", "hdf5_write_failed", state.step, state.t, error=str(exc))
                LOG.error("final snapshot write failed: %s", exc)
        if feature_writer is not None and last_feature_step != state.step:
            try:
                feature_writer(state)
            except Exception as exc:
                LOG.error("final feature write failed: %s", exc)
        emit(
            "info",
            "run_completed",
            state.step,
            state.t,
            outcome=outcome,
            steps_taken=steps_taken,
            steady_reached=steady_reached,
        )
    else:
        emit(
            "error",
            "run_failed",
            state.step,
            state.t,
            outcome=outcome,
            failure_detail=detail,
            traceback_str=tb,
        )
    return RunResult(
        run_id=run_id,
        outcome=outcome,
        failure_detail=detail,
        traceback_str=tb,
        state=state,
        events=emit.events,
        steps_taken=steps_taken,
        steady_reached=steady_reached,
        dt_history=dt_history,
        bootstrap_count=bootstrap_count,
        u_ref=scales.u_ref,
        l_ref=scales.l_ref,
        ke_bound=scales.ke_bound,
        pressure_solver_detail=pressure_detail,
    )


def run(
    config: dict[str, Any] | ValidatedConfig,
    *,
    should_abort: AbortHook | None = None,
    event_sink: EventSink | None = None,
    snapshot_writer: StateSink | None = None,
    checkpoint_writer: StateSink | None = None,
    feature_writer: StateSink | None = None,
    boundary_hook: BoundaryHook | None = None,
) -> RunResult:
    """Validate (if needed), build the IC, and run the time loop."""
    validated = config if isinstance(config, ValidatedConfig) else validate_config(config)
    _require_m4_scope(validated)
    state = build_initial_state(validated)
    state.rng = np.random.default_rng(int(validated.config["random"]["seed"]))
    mask = build_mask(validated)
    scales = _resolve_scales(validated, state, mask)
    dt0, fallback = _initial_dt(validated, state, scales, mask)
    state.dt = dt0
    return _execute(
        validated,
        state,
        dt0,
        scales,
        fallback,
        restarted=False,
        should_abort=should_abort,
        event_sink=event_sink,
        snapshot_writer=snapshot_writer,
        checkpoint_writer=checkpoint_writer,
        feature_writer=feature_writer,
        boundary_hook=boundary_hook,
    )


def restart_run(
    config: dict[str, Any] | ValidatedConfig,
    state: SimState,
    *,
    should_abort: AbortHook | None = None,
    event_sink: EventSink | None = None,
    snapshot_writer: StateSink | None = None,
    checkpoint_writer: StateSink | None = None,
    feature_writer: StateSink | None = None,
    boundary_hook: BoundaryHook | None = None,
) -> RunResult:
    """Resume from fields: new segment, checkpoint dt, bootstrap if history-less.

    The caller's state is copied, never mutated. ``state.dt`` seeds the new
    segment (S7.5); a non-positive dt falls back to fresh dt0 selection.
    """
    validated = config if isinstance(config, ValidatedConfig) else validate_config(config)
    _require_m4_scope(validated)
    work = state.copy()
    work.segment_id += 1
    if work.rng is None:
        work.rng = np.random.default_rng(int(validated.config["random"]["seed"]))
    mask = build_mask(validated)
    scales = _resolve_scales(validated, work, mask)
    if work.dt > 0.0:
        dt, fallback = work.dt, False
    else:
        dt, fallback = _initial_dt(validated, work, scales, mask)
    work.dt = dt
    return _execute(
        validated,
        work,
        dt,
        scales,
        fallback,
        restarted=True,
        should_abort=should_abort,
        event_sink=event_sink,
        snapshot_writer=snapshot_writer,
        checkpoint_writer=checkpoint_writer,
        feature_writer=feature_writer,
        boundary_hook=boundary_hook,
    )
