"""SYS-INV-01: planted divergence and wall violation detected (SPEC S6)."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.solver import divgrad, invariants, schemes
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState
from cfd_search.tests.helpers import make_config, make_wall_box_config, set_b1_domain

StepFn = Callable[[SimState, schemes.StepContext, float], Any]

GRID = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def test_planted_divergence_detected() -> None:
    bcs = DomainBCs.periodic_box()
    bcs.validate(GRID)
    rng = np.random.default_rng(500)
    u = rng.standard_normal(GRID.shape_u)
    v = rng.standard_normal(GRID.shape_v)
    w = rng.standard_normal(GRID.shape_w)
    div = divgrad.divergence(u, v, w, GRID)
    assert float(np.abs(div).max()) > 1e-6
    result = invariants.check_divergence(u, v, w, GRID, u_ref=1.0, l_ref=1.0)
    assert not result.passed
    assert result.value > 1e-6


def test_clean_field_passes_divergence() -> None:
    bcs = DomainBCs.periodic_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    result = invariants.check_divergence(u, v, w, GRID, u_ref=1.0, l_ref=1.0)
    assert result.passed
    assert result.value == 0.0


def test_planted_wall_violation_detected() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    u[4, 4, 0] = 1e-3
    result = invariants.check_boundary_faces(u, v, w, GRID, bcs)
    assert not result.passed
    assert result.value == 1e-3


def test_clean_boundaries_pass() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    result = invariants.check_boundary_faces(u, v, w, GRID, bcs)
    assert result.passed
    assert result.value == 0.0


def test_planted_nan_detected() -> None:
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    phi = np.zeros(GRID.shape_c, dtype=np.float64)
    assert invariants.check_finite(u, v, w, phi).passed
    u[0, 0, 0] = float("nan")
    assert not invariants.check_finite(u, v, w, phi).passed
    u[0, 0, 0] = 0.0
    phi[1, 1, 1] = float("inf")
    result = invariants.check_finite(u, v, w, phi)
    assert not result.passed
    assert result.value == 1


def test_ke_and_reference_quantities() -> None:
    assert (
        invariants.specific_ke(
            np.ones(GRID.shape_u), np.zeros(GRID.shape_v), np.zeros(GRID.shape_w), GRID
        )
        == 0.5
    )
    assert invariants.resolve_u_ref(2.0, 1.0, 0.01, 1.0) == 2.0
    assert invariants.resolve_u_ref(0.0, 3.0, 0.01, 1.0) == 3.0
    assert invariants.resolve_u_ref(0.0, 0.0, 0.01, 2.0) == 0.005
    assert invariants.resolve_ke_bound(0.5, 0.0, 0.0) == 0.5
    assert invariants.resolve_ke_bound(0.0, 2.0, 0.0) == 2.0
    assert invariants.resolve_ke_bound(0.0, 0.0, 0.7) == 0.7
    result = invariants.check_ke(1.0, 1.0)
    assert result.passed
    assert not invariants.check_ke(1.6, 1.0).passed
    with pytest.raises(ConfigurationError):
        invariants.resolve_u_ref(0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ConfigurationError):
        invariants.resolve_ke_bound(0.0, 0.0, 0.0)


# ADR-007: no tangential hard gate (SYS-INV-06 removed as unimplementable:
# ghost-identity reconstruction holds for every field, extrapolation
# false-fires on physical curvature, and any enforcement establishing it
# would break post-projection divergence). Machinery pinned by SYS-OP-07.


def test_tangential_planes_not_gated() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    u[1:-1, 0, 1:-1] = 999.0
    u[1:-1, -1, 1:-1] = 999.0
    u[0, 1:-1, 1:-1] = 999.0
    u[-1, 1:-1, 1:-1] = 999.0
    assert invariants.check_boundary_faces(u, v, w, GRID, bcs).passed


def _b1_run_config() -> dict[str, Any]:
    cfg = set_b1_domain(make_config())
    cfg["initial_condition"] = {
        "velocity": {"kind": "named_analytic", "analytic_id": "mms_b1"},
        "pressure": {"kind": "zero"},
    }
    cfg["body_force"] = {"kind": "manufactured", "manufactured_id": "mms_b1"}
    cfg["characteristics"] = {
        "characteristic_velocity": None,
        "forcing_velocity": None,
        "ke_bound": None,
    }
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    return cfg


def _violation_events(result: runner.RunResult) -> list[dict[str, Any]]:
    return [e for e in result.events if e["event"] == "invariant_violation"]


def test_run_divergence_gate_holds() -> None:
    cfg = _b1_run_config()
    cfg["time"]["t_end"] = 0.03
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert not _violation_events(result)
    two_pi = 6.283185307179586
    validated_grid = Grid(8, 8, 8, 0.0, two_pi, 0.0, two_pi, 0.0, two_pi)
    _, norm = invariants.divergence_norms(
        result.state.u,
        result.state.v,
        result.state.w,
        validated_grid,
        None,
        u_ref=result.u_ref,
        l_ref=result.l_ref,
    )
    assert norm < 1e-6


def test_run_divergence_violation_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    real_ab2 = schemes.ab2cn_step
    real_bs = schemes.bootstrap_step

    def _corrupt(fn: StepFn) -> StepFn:
        def _wrap(state: SimState, ctx: schemes.StepContext, dt: float) -> Any:
            info = fn(state, ctx, dt)
            rng = np.random.default_rng(42)
            state.u += rng.standard_normal(state.u.shape)
            return info

        return _wrap

    monkeypatch.setattr("cfd_search.solver.schemes.ab2cn_step", _corrupt(real_ab2))
    monkeypatch.setattr("cfd_search.solver.schemes.bootstrap_step", _corrupt(real_bs))
    cfg = _b1_run_config()
    cfg["time"]["t_end"] = 0.01
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "div_exceeded_gate"
    events = _violation_events(result)
    assert len(events) == 1
    assert events[0]["check"] == "divergence"


def _wall_run_config() -> dict[str, Any]:
    cfg = make_wall_box_config()
    cfg["initial_condition"] = {
        "velocity": {"kind": "uniform", "vector": [1.0, 0.0, 0.0]},
        "pressure": {"kind": "projected_initial"},
    }
    cfg["characteristics"]["ke_bound"] = 10.0
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.005
    return cfg


def test_run_faces_gate_holds() -> None:
    cfg = _wall_run_config()
    cfg["time"]["t_end"] = 0.015
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert not _violation_events(result)


def test_run_faces_violation_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    real_ab2 = schemes.ab2cn_step
    real_bs = schemes.bootstrap_step

    def _corrupt(fn: StepFn) -> StepFn:
        def _wrap(state: SimState, ctx: schemes.StepContext, dt: float) -> Any:
            info = fn(state, ctx, dt)
            state.u[:, :, 0] += 1e-9
            return info

        return _wrap

    monkeypatch.setattr("cfd_search.solver.schemes.ab2cn_step", _corrupt(real_ab2))
    monkeypatch.setattr("cfd_search.solver.schemes.bootstrap_step", _corrupt(real_bs))
    cfg = _wall_run_config()
    cfg["time"]["t_end"] = 0.005
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "faces_exceeded_gate"
    events = _violation_events(result)
    assert len(events) == 1
    assert events[0]["check"] == "faces"


def test_run_ke_violation_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    real_ab2 = schemes.ab2cn_step
    real_bs = schemes.bootstrap_step

    def _corrupt(fn: StepFn) -> StepFn:
        def _wrap(state: SimState, ctx: schemes.StepContext, dt: float) -> Any:
            info = fn(state, ctx, dt)
            state.u *= 100.0
            state.v *= 100.0
            state.w *= 100.0
            return info

        return _wrap

    monkeypatch.setattr("cfd_search.solver.schemes.ab2cn_step", _corrupt(real_ab2))
    monkeypatch.setattr("cfd_search.solver.schemes.bootstrap_step", _corrupt(real_bs))
    cfg = _b1_run_config()
    cfg["characteristics"]["ke_bound"] = 1.0
    cfg["time"]["t_end"] = 0.01
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "ke_exceeded_bound"
    events = _violation_events(result)
    assert len(events) == 1
    assert events[0]["check"] == "ke"


def _driven_config() -> dict[str, Any]:
    cfg = make_config()
    cfg["body_force"] = {"kind": "constant", "vector_acceleration": [0.1, 0.0, 0.0]}
    cfg["characteristics"] = {
        "characteristic_velocity": None,
        "forcing_velocity": 2.0,
        "ke_bound": None,
    }
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.02
    return cfg


def test_run_uref_fallback_no_div0() -> None:
    result = runner.run(_driven_config())
    assert result.outcome == "completed"
    assert result.u_ref == 0.1


def test_run_ke_bound_from_forcing() -> None:
    result = runner.run(_driven_config())
    assert result.outcome == "completed"
    assert result.ke_bound == 2.0


def test_run_finite_violation_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    real_bs = schemes.bootstrap_step

    def _wrap(state: SimState, ctx: schemes.StepContext, dt: float) -> Any:
        info = real_bs(state, ctx, dt)
        state.u[0, 0, 0] = float("nan")
        return info

    monkeypatch.setattr("cfd_search.solver.schemes.bootstrap_step", _wrap)
    cfg = _b1_run_config()
    cfg["time"]["t_end"] = 0.01
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "nan_detected"
    events = _violation_events(result)
    assert len(events) == 1
    assert events[0]["check"] == "finite"
