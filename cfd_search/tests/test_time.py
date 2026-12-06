"""Runner time-stepping: TIME-01..05, outcomes, and setup gates."""

from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.serialize.config import validate_config
from cfd_search.solver import convection
from cfd_search.solver.exceptions import (
    CompatibilityError,
    ConfigurationError,
    SolverNonConvergenceError,
)
from cfd_search.solver.invariants import specific_ke
from cfd_search.tests.helpers import make_config, set_b1_domain


def _b1_config() -> dict[str, Any]:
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
    return cfg


def _events_by_name(result: runner.RunResult, name: str) -> list[dict[str, Any]]:
    return [e for e in result.events if e["event"] == name]


def test_bootstrap_first_step_ab2cn() -> None:
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.01
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.bootstrap_count == 1
    assert result.steps_taken == 1
    assert result.state.history_valid
    assert not _events_by_name(result, "segment_landing_step")
    validated = validate_config(cfg)
    ic = runner.build_initial_state(validated)
    cu, _, _ = convection.convection(ic.u, ic.v, ic.w, validated.grid, validated.bcs)
    assert result.state.conv_prev is not None
    np.testing.assert_allclose(result.state.conv_prev[0], cu, rtol=0, atol=1e-14)
    assert result.u_ref > 0.0
    assert result.ke_bound == specific_ke(ic.u, ic.v, ic.w, validated.grid)


def test_fixed_dt_initial_cfl_violation_rejected() -> None:
    cfg = make_config()
    cfg["initial_condition"] = {
        "velocity": {"kind": "uniform", "vector": [1.0, 0.0, 0.0]},
        "pressure": {"kind": "zero"},
    }
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.1
    with pytest.raises(ConfigurationError, match="rejected_configuration"):
        runner.run(cfg)


def test_computed_halving_on_growth() -> None:
    cfg = make_config()
    cfg["body_force"] = {"kind": "constant", "vector_acceleration": [1.0, 0.0, 0.0]}
    cfg["characteristics"]["ke_bound"] = 100.0
    cfg["time"]["t_end"] = 4.0
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.state.t == 4.0
    assert result.state.halving_count == 1
    assert result.dt_history[0] == pytest.approx(0.5 / 24.0)
    assert min(result.dt_history) == pytest.approx(0.5 / 48.0)
    violations = _events_by_name(result, "cfl_violation")
    assert len(violations) == 1
    assert violations[0]["level"] == "warning"
    assert violations[0]["restored_t"] == 0.0
    assert violations[0]["segment_start_step"] == 0


def test_halving_exhaustion_diverges() -> None:
    cfg = make_config()
    cfg["body_force"] = {"kind": "constant", "vector_acceleration": [100.0, 0.0, 0.0]}
    cfg["characteristics"]["ke_bound"] = 1000.0
    cfg["time"]["t_end"] = 0.3
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "cfl_halving_exhausted"
    assert result.state.halving_count == 3
    assert result.state.t < 0.3
    violations = _events_by_name(result, "cfl_violation")
    assert len(violations) == 4
    assert [v["level"] for v in violations] == ["warning"] * 3 + ["error"]


def test_zero_velocity_dt_fallback_warns() -> None:
    cfg = make_config()
    cfg["characteristics"]["characteristic_velocity"] = 2.0
    cfg["time"]["t_end"] = 1.0
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.state.t == 1.0
    assert result.u_ref == 2.0
    assert result.dt_history[0] == pytest.approx(0.5 / 48.0)
    started = _events_by_name(result, "run_started")
    assert len(started) == 1
    assert started[0]["level"] == "warning"
    assert started[0]["dt_fallback_zero_velocity"] is True


def test_fixed_dt_passes_through() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.125
    cfg["time"]["t_end"] = 0.625
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.dt_history == [0.125] * 5
    assert not _events_by_name(result, "segment_landing_step")


def _three_step_b1() -> tuple[dict[str, Any], runner.RunResult]:
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.0625
    cfg["time"]["t_end"] = 0.1875
    return cfg, runner.run(cfg)


def test_restart_without_history_bootstraps() -> None:
    cfg, first = _three_step_b1()
    assert first.outcome == "completed"
    assert first.state.t == 0.1875
    assert first.state.history_valid
    cfg["time"]["t_end"] = 0.3125
    state = first.state.copy()
    state.conv_prev = None
    state.history_valid = False
    result = runner.restart_run(cfg, state)
    assert result.outcome == "completed"
    assert result.state.t == 0.3125
    assert result.steps_taken == 2
    assert result.dt_history == [0.0625, 0.0625]
    assert result.bootstrap_count >= 1
    loaded = _events_by_name(result, "restart_loaded")
    assert len(loaded) == 1
    assert loaded[0]["step"] == 3
    assert loaded[0]["sim_time"] == 0.1875


def test_restart_with_history_no_bootstrap() -> None:
    cfg, first = _three_step_b1()
    cfg["time"]["t_end"] = 0.3125
    result = runner.restart_run(cfg, first.state)
    assert result.outcome == "completed"
    assert result.state.t == 0.3125
    assert result.bootstrap_count == 0
    assert first.state.step == 3


def test_landing_hits_t_end_exactly() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.02
    cfg["time"]["t_end"] = 0.05
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.state.t == 0.05
    assert result.steps_taken == 3
    assert result.bootstrap_count == 1
    assert not result.state.history_valid
    landings = _events_by_name(result, "segment_landing_step")
    assert len(landings) == 1
    assert landings[0]["dt_used"] == pytest.approx(0.01)
    assert landings[0]["reason"] == "t_end"


def test_checkpoint_boundary_keeps_history() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.125
    cfg["time"]["t_end"] = 0.375
    cfg["checkpoint"]["interval_steps"] = 2
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.state.t == 0.375
    assert result.steps_taken == 3
    assert result.state.history_valid
    assert result.state.segment_id == 1
    assert not _events_by_name(result, "segment_landing_step")


def test_steady_converges_trivially() -> None:
    cfg = make_config()
    cfg["time"]["run_mode"] = "steady"
    cfg["time"]["t_end"] = 1.0
    cfg["steady"] = {"residual_tolerance": 1e-8, "sustain_steps": 3, "max_steps": 100}
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.steady_reached
    assert result.steps_taken == 3


def test_steady_not_converged_diverges() -> None:
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 1.0
    cfg["time"]["run_mode"] = "steady"
    cfg["steady"] = {"residual_tolerance": 1e-12, "sustain_steps": 100, "max_steps": 5}
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "steady_not_converged"
    assert result.steps_taken == 5
    assert not result.steady_reached


def test_crash_maps_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("cfd_search.solver.schemes.ab2cn_step", _boom)
    monkeypatch.setattr("cfd_search.solver.schemes.bootstrap_step", _boom)
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.02
    result = runner.run(cfg)
    assert result.outcome == "crashed"
    assert result.traceback_str is not None and "boom" in result.traceback_str
    failed = _events_by_name(result, "run_failed")
    assert len(failed) == 1
    assert failed[0]["outcome"] == "crashed"


def test_abort_hook_cancels() -> None:
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.05
    result = runner.run(cfg, should_abort=lambda n, t: n >= 1)
    assert result.outcome == "cancelled"
    assert result.steps_taken == 1


def test_helmholtz_failure_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: object, **kwargs: object) -> object:
        raise SolverNonConvergenceError("no", residual=1.0, tolerance=0.5, iterations=7)

    monkeypatch.setattr("cfd_search.solver.helmholtz.helmholtz_solve", _fail)
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.02
    result = runner.run(cfg)
    assert result.outcome == "failed_pressure"
    assert result.failure_detail == "helmholtz_nonconvergence"


def test_pressure_compatibility_failure_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: object, **kwargs: object) -> object:
        raise CompatibilityError("bad rhs")

    monkeypatch.setattr("cfd_search.solver.poisson.solve_pressure", _fail)
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.02
    result = runner.run(cfg)
    assert result.outcome == "failed_pressure"
    assert result.failure_detail == "incompatible_rhs"


def test_pressure_nonconvergence_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: object, **kwargs: object) -> object:
        raise SolverNonConvergenceError("no", residual=1.0, tolerance=0.5, iterations=7)

    monkeypatch.setattr("cfd_search.solver.poisson.solve_pressure", _fail)
    cfg = _b1_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.02
    result = runner.run(cfg)
    assert result.outcome == "failed_pressure"
    assert result.failure_detail == "pressure_nonconvergence"


def test_geometry_tier_rejected() -> None:
    cfg = make_config()
    cfg["geometry"] = {"tier": "A", "sdf": "none", "parameters": {}}
    with pytest.raises(ConfigurationError, match="tier"):
        runner.run(cfg)


def test_ke_bound_unavailable_rejected() -> None:
    cfg = make_config()
    cfg["characteristics"] = {
        "characteristic_velocity": None,
        "forcing_velocity": None,
        "ke_bound": None,
    }
    with pytest.raises(ConfigurationError, match="KE_bound"):
        runner.run(cfg)


def test_explicit_diffusion_violation_rejected() -> None:
    cfg = make_config()
    cfg["time"]["scheme"] = "explicit-ref"
    cfg["initial_condition"] = {
        "velocity": {"kind": "uniform", "vector": [1.0, 0.0, 0.0]},
        "pressure": {"kind": "zero"},
    }
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.05
    with pytest.raises(ConfigurationError, match="rejected_configuration"):
        runner.run(cfg)


def test_ab2cn_logs_diffusion_only() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.05
    cfg["time"]["t_end"] = 0.05
    result = runner.run(cfg)
    assert result.outcome == "completed"
    started = _events_by_name(result, "run_started")
    assert started[0]["level"] == "info"
    assert started[0]["dt_diff"] == pytest.approx(1.0 / 38.4)


def test_max_steps_cap_diverges() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 10.0
    cfg["time"]["max_steps"] = 2
    result = runner.run(cfg)
    assert result.outcome == "diverged"
    assert result.failure_detail == "max_steps_exceeded"
    assert result.steps_taken == 2


def test_event_envelope() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.01
    result = runner.run(cfg)
    first = result.events[0]
    assert first["sequence_no"] == 1
    assert first["event"] == "run_started"
    assert first["run_id"] == "time-test"
    assert first["timestamp"]
    last = result.events[-1]
    assert last["event"] == "run_completed"
    assert last["outcome"] == "completed"
