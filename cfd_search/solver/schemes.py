"""Time integration schemes: explicit-ref, ab2-cn, bootstrap (S5.2, S5.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cfd_search.benchmarks import mms
from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import tierc
from cfd_search.geometry.mask import SolidInput
from cfd_search.geometry.tierc import GhostField
from cfd_search.solver import (
    boundary,
    convection,
    divgrad,
    helmholtz,
    laplacian,
    outlet,
    poisson,
    projection,
)
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import (
    ConfigurationError,
    HelmholtzNonConvergenceError,
    SolverNonConvergenceError,
)
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

_MANUFACTURED_FORCELESS = frozenset({"mms_b1", "mms_b4"})


@dataclass(frozen=True)
class ForceSpec:
    """Resolved body force: constant vector or a zero manufactured force."""

    kind: str
    vector: tuple[float, float, float] | None = None
    manufactured_id: str | None = None


ZERO_FORCE = ForceSpec(kind="none")


def resolve_force(body_force: dict[str, Any]) -> ForceSpec:
    """Resolve a validated ``body_force`` mapping.

    Unsteady manufactured cases carry their analytic source (B1/B4:
    ``f = C(u)`` with ``p = 0``); the steady manufactured case has an
    intractable source (F-02) and needs an analytically-forced
    manufactured case, which does not exist.
    """
    kind = body_force.get("kind")
    if kind == "none":
        return ZERO_FORCE
    if kind == "constant":
        vec = body_force["vector_acceleration"]
        return ForceSpec(kind="constant", vector=(float(vec[0]), float(vec[1]), float(vec[2])))
    if kind == "manufactured":
        ident = body_force["manufactured_id"]
        if ident in _MANUFACTURED_FORCELESS:
            return ForceSpec(kind="manufactured", manufactured_id=ident)
        raise ConfigurationError(f"manufactured case {ident} has no resolved body force (F-02)")
    raise ConfigurationError(f"unknown body_force kind {kind!r}")


def eval_force(
    spec: ForceSpec, grid: Grid, t: float, nu: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Face-centred body acceleration at time ``t`` (run viscosity ``nu``)."""
    if spec.kind == "none":
        return (
            np.zeros(grid.shape_u),
            np.zeros(grid.shape_v),
            np.zeros(grid.shape_w),
        )
    if spec.kind == "manufactured":
        assert spec.manufactured_id in ("mms_b1", "mms_b4")
        return mms.b1_source_faces(grid, t, nu)
    if spec.kind == "constant":
        assert spec.vector is not None
        return (
            np.full(grid.shape_u, spec.vector[0]),
            np.full(grid.shape_v, spec.vector[1]),
            np.full(grid.shape_w, spec.vector[2]),
        )
    raise ConfigurationError(f"unknown body_force kind {spec.kind!r}")


@dataclass(frozen=True)
class StepContext:
    """Frozen per-run inputs shared by every step."""

    grid: Grid
    bcs: DomainBCs
    mask: SolidInput
    nu: float
    force: ForceSpec
    pressure_method: str = "auto"
    ghost: GhostField | None = None
    pressure_rtol: float = poisson.PRESSURE_RTOL
    pressure_max_iter: int = poisson.PRESSURE_MAX_ITER


@dataclass
class ExRefInfo:
    """Explicit-reference step diagnostics."""

    u_star: NDArray[np.float64]
    v_star: NDArray[np.float64]
    w_star: NDArray[np.float64]
    psi: NDArray[np.float64]
    pressure_info: poisson.SolveInfo


@dataclass
class AB2CNInfo:
    """AB2-Crank-Nicolson step diagnostics."""

    u_star: NDArray[np.float64]
    v_star: NDArray[np.float64]
    w_star: NDArray[np.float64]
    psi: NDArray[np.float64]
    pressure_info: poisson.SolveInfo


@dataclass
class BootstrapInfo:
    """Bootstrap (two half-step CN) diagnostics."""

    u_half: NDArray[np.float64]
    v_half: NDArray[np.float64]
    w_half: NDArray[np.float64]
    phi_half: NDArray[np.float64]
    psi: NDArray[np.float64]
    pressure_info: poisson.SolveInfo


def _ensure_phi(state: SimState, ctx: StepContext) -> NDArray[np.float64]:
    """Project the initial field once when no pressure potential exists (S5.6)."""
    if state.phi is not None:
        return state.phi
    u, v, w, phi = projection.project(
        state.u,
        state.v,
        state.w,
        ctx.grid,
        ctx.bcs,
        ctx.mask,
        1.0,
        ctx.pressure_method,
        ctx.pressure_rtol,
        ctx.pressure_max_iter,
    )
    state.u, state.v, state.w, state.phi = u, v, w, phi
    return phi


def _scaled_laplacian(
    op: helmholtz.HelmholtzOp, base: NDArray[np.float64], scale: float
) -> NDArray[np.float64]:
    """Viscous term, skipped when the Helmholtz operator is the identity."""
    if scale == 0.0:
        return np.zeros_like(base)
    return scale * op.apply_laplacian_full(base)


IbFaces = tuple[
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]],
]


def _ib_faces(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    ctx: StepContext,
) -> IbFaces | None:
    """Tier C IB faces from a face field, or None without ghosts."""
    if ctx.ghost is None:
        return None
    uc, vc, wc = divgrad.to_cell_centres(u, v, w, ctx.grid)
    return tierc.ib_faces(uc, vc, wc, ctx.ghost)


def _enforce_solids(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    ctx: StepContext,
    ib: IbFaces | None,
) -> None:
    """Write closed faces in place: Tier B zeros, Tier C IB data."""
    if ctx.ghost is None and not maskmod.has_solid(ctx.mask, ctx.grid):
        return
    if ib is None:
        u[maskmod.face_solid_u(ctx.mask, ctx.grid)] = 0.0
        v[maskmod.face_solid_v(ctx.mask, ctx.grid)] = 0.0
        w[maskmod.face_solid_w(ctx.mask, ctx.grid)] = 0.0
        return
    (ibu, ibv, ibw), (mu, mv, mw) = ib
    u[maskmod.face_solid_u(ctx.mask, ctx.grid) & ~mu] = 0.0
    v[maskmod.face_solid_v(ctx.mask, ctx.grid) & ~mv] = 0.0
    w[maskmod.face_solid_w(ctx.mask, ctx.grid) & ~mw] = 0.0
    u[mu] = ibu[mu]
    v[mv] = ibv[mv]
    w[mw] = ibw[mw]


def _cn_predict(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    conv: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    phi: NDArray[np.float64],
    force: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    ctx: StepContext,
    h: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """One Crank-Nicolson predictor about the stage-base field (S5.2)."""
    gx, gy, gz = divgrad.gradient(phi, ctx.grid, ctx.bcs, mask=ctx.mask)
    ib = _ib_faces(u, v, w, ctx)
    ib_vals = ib[0] if ib is not None else (None, None, None)
    fields = (u, v, w)
    grads = (gx, gy, gz)
    stars: list[NDArray[np.float64]] = []
    for comp, base, cterm, grad, fcomp, solid in zip(
        "uvw", fields, conv, grads, force, ib_vals, strict=True
    ):
        op = helmholtz.HelmholtzOp(
            ctx.grid, ctx.bcs, comp, h, ctx.nu, mask=ctx.mask, solid_values=solid
        )
        rhs = base + h * (-cterm + _scaled_laplacian(op, base, ctx.nu / 2.0) - grad + fcomp)
        try:
            solution, _ = helmholtz.helmholtz_solve(
                rhs, ctx.grid, ctx.bcs, comp, h, ctx.nu, mask=ctx.mask, solid_values=solid
            )
        except SolverNonConvergenceError as exc:
            raise HelmholtzNonConvergenceError(
                str(exc),
                residual=exc.residual,
                tolerance=exc.tolerance,
                iterations=exc.iterations,
            ) from exc
        stars.append(solution)
    outlet.outlet_update(stars[0], stars[1], stars[2], u, v, w, ctx.grid, ctx.bcs, h)
    _enforce_solids(stars[0], stars[1], stars[2], ctx, ib)
    # ADR-010: zero net u* before projection (global mass conservation).
    # Without it the S15.3 update leaves net(u*) != 0 and the projection
    # keeps uniform div = net/V, failing the S6 gate (measured 2.8e-4 on
    # step 1). No-op without outlet faces.
    outlet.flux_shift(stars[0], stars[1], stars[2], ctx.grid, ctx.bcs, ctx.mask, stage="predictor")
    return stars[0], stars[1], stars[2]


@dataclass
class _Projected:
    u: NDArray[np.float64]
    v: NDArray[np.float64]
    w: NDArray[np.float64]
    phi: NDArray[np.float64]
    psi: NDArray[np.float64]
    info: poisson.SolveInfo


def _rotational_project(
    u_star: NDArray[np.float64],
    v_star: NDArray[np.float64],
    w_star: NDArray[np.float64],
    phi_old: NDArray[np.float64],
    ctx: StepContext,
    h: float,
) -> _Projected:
    """Project a predictor and advance pressure rotationally (S5.2)."""
    psi, info = projection.correction_potential(
        u_star,
        v_star,
        w_star,
        ctx.grid,
        ctx.bcs,
        ctx.mask,
        h,
        ctx.pressure_method,
        ctx.pressure_rtol,
        ctx.pressure_max_iter,
    )
    u, v, w = projection.apply_correction(
        u_star, v_star, w_star, psi, ctx.grid, ctx.bcs, ctx.mask, h
    )
    _enforce_solids(u, v, w, ctx, _ib_faces(u, v, w, ctx))
    outlet.flux_shift(u, v, w, ctx.grid, ctx.bcs, ctx.mask, stage="correction")
    lap = laplacian.LaplacianOp(ctx.grid, ctx.bcs, mask=ctx.mask)
    phi = phi_old + psi - (h * ctx.nu / 2.0) * lap.apply_full(psi)
    return _Projected(u=u, v=v, w=w, phi=phi, psi=psi, info=info)


def explicit_ref_step(state: SimState, ctx: StepContext, dt: float) -> ExRefInfo:
    """Forward-Euler predictor + non-incremental projection (S5.2)."""
    phi_old = _ensure_phi(state, ctx)
    cu, cv, cw = convection.convection(state.u, state.v, state.w, ctx.grid, ctx.bcs)
    fx, fy, fz = eval_force(ctx.force, ctx.grid, state.t, ctx.nu)
    ib = _ib_faces(state.u, state.v, state.w, ctx)
    ib_vals = ib[0] if ib is not None else (None, None, None)
    parts: list[NDArray[np.float64]] = []
    for comp, base, cterm, fcomp, solid in zip(
        "uvw", (state.u, state.v, state.w), (cu, cv, cw), (fx, fy, fz), ib_vals, strict=True
    ):
        op = helmholtz.HelmholtzOp(
            ctx.grid, ctx.bcs, comp, dt, ctx.nu, mask=ctx.mask, solid_values=solid
        )
        parts.append(base + dt * (-cterm + _scaled_laplacian(op, base, ctx.nu) + fcomp))
    boundary.enforce_face_velocities(parts[0], parts[1], parts[2], ctx.grid, ctx.bcs)
    outlet.outlet_update(
        parts[0], parts[1], parts[2], state.u, state.v, state.w, ctx.grid, ctx.bcs, dt
    )
    _enforce_solids(parts[0], parts[1], parts[2], ctx, ib)
    # ADR-010: zero net u* before projection; see _cn_predict.
    outlet.flux_shift(parts[0], parts[1], parts[2], ctx.grid, ctx.bcs, ctx.mask, stage="predictor")
    psi, info = projection.correction_potential(
        parts[0],
        parts[1],
        parts[2],
        ctx.grid,
        ctx.bcs,
        ctx.mask,
        dt,
        ctx.pressure_method,
        ctx.pressure_rtol,
        ctx.pressure_max_iter,
    )
    u, v, w = projection.apply_correction(
        parts[0], parts[1], parts[2], psi, ctx.grid, ctx.bcs, ctx.mask, dt
    )
    _enforce_solids(u, v, w, ctx, _ib_faces(u, v, w, ctx))
    outlet.flux_shift(u, v, w, ctx.grid, ctx.bcs, ctx.mask, stage="correction")
    state.u, state.v, state.w, state.phi = u, v, w, psi
    state.t += dt
    state.step += 1
    state.dt = dt
    del phi_old
    return ExRefInfo(u_star=parts[0], v_star=parts[1], w_star=parts[2], psi=psi, pressure_info=info)


def ab2cn_step(state: SimState, ctx: StepContext, dt: float) -> AB2CNInfo:
    """AB2 convection + Crank-Nicolson diffusion + rotational projection (S5.2)."""
    if not state.history_valid or state.conv_prev is None:
        raise ValueError("AB2 history invalid; bootstrap before ab2cn_step")
    phi_old = _ensure_phi(state, ctx)
    assert state.phi is not None
    cu, cv, cw = convection.convection(state.u, state.v, state.w, ctx.grid, ctx.bcs)
    pu, pv, pw = state.conv_prev
    c_term = (1.5 * cu - 0.5 * pu, 1.5 * cv - 0.5 * pv, 1.5 * cw - 0.5 * pw)
    fx, fy, fz = eval_force(ctx.force, ctx.grid, state.t + dt / 2.0, ctx.nu)
    u_star, v_star, w_star = _cn_predict(
        state.u, state.v, state.w, c_term, state.phi, (fx, fy, fz), ctx, dt
    )
    proj = _rotational_project(u_star, v_star, w_star, state.phi, ctx, dt)
    state.u, state.v, state.w, state.phi = proj.u, proj.v, proj.w, proj.phi
    state.conv_prev = (cu, cv, cw)
    state.t += dt
    state.step += 1
    state.dt = dt
    del phi_old
    return AB2CNInfo(
        u_star=u_star, v_star=v_star, w_star=w_star, psi=proj.psi, pressure_info=proj.info
    )


def bootstrap_step(state: SimState, ctx: StepContext, dt: float) -> BootstrapInfo:
    """Two half-step CN stages starting a step-doubling pair (S5.6)."""
    phi0 = _ensure_phi(state, ctx)
    assert state.phi is not None
    h = dt / 2.0
    c0 = convection.convection(state.u, state.v, state.w, ctx.grid, ctx.bcs)
    f1 = eval_force(ctx.force, ctx.grid, state.t + dt / 4.0, ctx.nu)
    u_half_s, v_half_s, w_half_s = _cn_predict(state.u, state.v, state.w, c0, state.phi, f1, ctx, h)
    half = _rotational_project(u_half_s, v_half_s, w_half_s, state.phi, ctx, h)
    u_half, v_half, w_half, phi_half = half.u, half.v, half.w, half.phi
    c_half = convection.convection(u_half, v_half, w_half, ctx.grid, ctx.bcs)
    f2 = eval_force(ctx.force, ctx.grid, state.t + dt / 2.0, ctx.nu)
    u_star, v_star, w_star = _cn_predict(state.u, state.v, state.w, c_half, state.phi, f2, ctx, dt)
    proj = _rotational_project(u_star, v_star, w_star, state.phi, ctx, dt)
    state.u, state.v, state.w, state.phi = proj.u, proj.v, proj.w, proj.phi
    state.conv_prev = c0
    state.history_valid = True
    state.t += dt
    state.step += 1
    state.dt = dt
    del phi0
    return BootstrapInfo(
        u_half=u_half,
        v_half=v_half,
        w_half=w_half,
        phi_half=phi_half,
        psi=proj.psi,
        pressure_info=proj.info,
    )
