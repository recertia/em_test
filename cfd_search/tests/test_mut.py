"""SYS-MUT-01..05 mutation validation/application/queue/baseline (S8.1)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest

from cfd_search.ai import mutations
from cfd_search.serialize import canonical
from cfd_search.serialize.config import validate_config
from cfd_search.serialize.manifest import write_baseline
from cfd_search.solver.exceptions import BaselineError, MutationError
from cfd_search.tests.helpers import make_config


def _mutation(mutation_id: str, changes: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.1.0", "mutation_id": mutation_id, "changes": changes}


def _inflow_baseline() -> dict[str, Any]:
    cfg = make_config()
    cfg["boundary_conditions"]["x_min"] = {
        "type": "uniform_inflow",
        "normal_value": 1.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    cfg["boundary_conditions"]["x_max"] = {
        "type": "convective_outflow",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    cfg["baseline_mutation_policy"]["inflow_velocity_range"] = [0.5, 2.0]
    validate_config(cfg)
    return cfg


def test_mut01_invalid_material_rejected() -> None:
    base = make_config()
    cases = [
        ({"material": {"mu": -1.0}}, "material_mu_nonpositive"),
        ({"material": {"mu": 0.0}}, "material_mu_nonpositive"),
        ({"material": {"rho": 0.0}}, "material_rho_nonpositive"),
        ({"material": {"mu": 0.15}}, "material_mu_outside_20pct"),
        ({"material": {"rho": 1.5}}, "material_rho_outside_20pct"),
    ]
    for changes, reason in cases:
        verdict = mutations.validate_mutation(_mutation("m", changes), base)
        assert not verdict.accepted
        assert verdict.reason == reason


def test_mut01_boundary_materializes_only_with_inflow_and_range() -> None:
    plain = make_config()
    change = {"boundary": {"inflow_velocity": 1.5}}
    assert mutations.validate_mutation(_mutation("m", change), plain).reason == (
        "boundary_inflow_undeclared"
    )
    inflow = _inflow_baseline()
    inflow["baseline_mutation_policy"]["inflow_velocity_range"] = None
    assert mutations.validate_mutation(_mutation("m", change), inflow).reason == (
        "boundary_inflow_no_policy_range"
    )
    inflow["baseline_mutation_policy"]["inflow_velocity_range"] = [0.5, 2.0]
    assert mutations.validate_mutation(_mutation("m", change), inflow).accepted
    over = mutations.validate_mutation(
        _mutation("m", {"boundary": {"inflow_velocity": 3.0}}), inflow
    )
    assert over.reason == "boundary_inflow_out_of_range"


def test_mut01_schema_json_whitelist_restart_rejected() -> None:
    base = make_config()
    good = _mutation("m", {"material": {"mu": 0.11}})
    assert mutations.validate_mutation(good, base, restart_pending=True).reason == (
        "restart_with_mutation"
    )
    assert mutations.validate_mutation([1, 2], base).reason == "not_an_object"
    assert mutations.validate_mutation(_mutation("m", {}), base).reason == "empty_changes"
    bad_version = _mutation("m", {"material": {"mu": 0.11}})
    bad_version["schema_version"] = "2.0.0"
    assert mutations.validate_mutation(bad_version, base).reason == "schema_violation"
    bad_scheme = _mutation("m", {"time": {"scheme": "bdf2"}})
    assert mutations.validate_mutation(bad_scheme, base).reason == "schema_violation"
    direct_nu = {
        "schema_version": "1.1.0",
        "mutation_id": "m",
        "changes": {"material": {"nu": 0.1}},
    }
    assert mutations.validate_mutation(direct_nu, base).reason == "schema_violation"
    injected = {"schema_version": "1.1.0", "mutation_id": "m", "changes": {"network": {}}}
    assert mutations.validate_mutation(injected, base).reason == "schema_violation"
    for cfl in (0.0, -0.5, 1.5):
        verdict = mutations.validate_mutation(_mutation("m", {"time": {"cfl_target": cfl}}), base)
        assert verdict.reason == "time_cfl_out_of_range"
    assert mutations.validate_mutation(_mutation("m", {"time": {"cfl_target": 1.0}}), base).accepted


def test_mut02_successive_judged_vs_original_baseline() -> None:
    base = make_config()
    first = _mutation("m1", {"material": {"mu": 0.12}})
    assert mutations.validate_mutation(first, base).accepted
    applied = mutations.apply_mutation(base, first)
    assert applied["materials"]["mu"] == pytest.approx(0.12)
    second = _mutation("m2", {"material": {"mu": 0.144}})
    verdict = mutations.validate_mutation(second, base)
    assert not verdict.accepted
    assert verdict.reason == "material_mu_outside_20pct"
    repeat = mutations.validate_mutation(_mutation("m3", {"material": {"mu": 0.12}}), base)
    assert repeat.accepted


def test_mut03_refinement_rounding_caps_presolve() -> None:
    assert mutations.refined_count(5, 1.5) == 8
    assert mutations.refined_count(8, 1.5) == 12
    assert mutations.refined_count(8, 2.0) == 16
    base = make_config()
    base["limits"] = {"max_cells": 768, "memory_budget_bytes": 240 * 768}
    ok = mutations.validate_mutation(
        _mutation("m", {"grid_refinement": {"factors": {"x": 1.5}}}), base
    )
    assert ok.accepted
    applied = mutations.apply_mutation(
        base, _mutation("m", {"grid_refinement": {"factors": {"x": 1.5}}})
    )
    assert applied["domain"]["cells"] == [12, 8, 8]
    base["limits"] = {"max_cells": 512, "memory_budget_bytes": 240 * 512}
    tiny = copy.deepcopy(base)
    tiny["domain"]["cells"] = [2, 8, 8]
    verdict = mutations.validate_mutation(
        _mutation("m", {"grid_refinement": {"factors": {"x": 1.5}}}), tiny
    )
    assert verdict.reason == "refinement_below_minimum_cells"
    big = mutations.validate_mutation(
        _mutation("m", {"grid_refinement": {"factors": {"x": 2.0, "y": 2.0, "z": 2.0}}}), base
    )
    assert big.reason == "refinement_exceeds_max_cells"
    bad_factor = mutations.validate_mutation(
        _mutation("m", {"grid_refinement": {"factors": {"x": 1.7}}}), base
    )
    assert bad_factor.reason == "refinement_factor_not_allowed"


def test_mut03_tie_rounds_up_end_to_end() -> None:
    base = make_config()
    base["domain"]["cells"] = [5, 8, 8]
    base["limits"] = {"max_cells": 512, "memory_budget_bytes": 240 * 512}
    applied = mutations.apply_mutation(
        base, _mutation("m", {"grid_refinement": {"factors": {"x": 1.5}}})
    )
    assert applied["domain"]["cells"] == [8, 8, 8]


def test_mut04_undeclared_boundary_rejected() -> None:
    plain = make_config()
    verdict = mutations.validate_mutation(
        _mutation("m", {"boundary": {"outlet_pressure_pa": 1.0}}), plain
    )
    assert verdict.reason == "boundary_outlet_undeclared"
    cfg = _inflow_baseline()
    cfg["boundary_conditions"]["z_min"] = {
        "type": "pressure_outlet",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "dirichlet",
        "pressure_value": 0.0,
    }
    cfg["boundary_conditions"]["z_max"] = {
        "type": "no_slip",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    cfg["baseline_mutation_policy"]["outlet_pressure_range_pa"] = [0.0, 5.0]
    validate_config(cfg)
    nonzero = _mutation("m", {"boundary": {"outlet_pressure_pa": 2.0}})
    assert mutations.validate_mutation(nonzero, cfg).accepted
    moved_outlet = mutations.apply_mutation(cfg, nonzero)
    assert moved_outlet["boundary_conditions"]["z_min"]["pressure_value"] == pytest.approx(2.0)
    validate_config(moved_outlet)
    zero = _mutation("m", {"boundary": {"outlet_pressure_pa": 0.0}})
    assert mutations.validate_mutation(zero, cfg).accepted
    applied = mutations.apply_mutation(cfg, zero)
    assert applied["boundary_conditions"]["z_min"]["pressure_value"] == pytest.approx(0.0)
    inflow = _mutation("m", {"boundary": {"inflow_velocity": 1.5}})
    assert mutations.validate_mutation(inflow, cfg).accepted
    moved = mutations.apply_mutation(cfg, inflow)
    assert moved["boundary_conditions"]["x_min"]["normal_value"] == pytest.approx(1.5)


def test_mut05_baseline_fail_closed(tmp_path: Path) -> None:
    base = make_config()
    _, digest = write_baseline(tmp_path, base)
    assert mutations.load_run_baseline(tmp_path)["run_id"] == base["run_id"]
    assert mutations.load_run_baseline(tmp_path, expected_sha256=digest)["run_id"] == base["run_id"]
    with pytest.raises(BaselineError):
        mutations.load_run_baseline(tmp_path, expected_sha256="0" * 64)
    target = tmp_path / "baseline" / "baseline_config.json"
    os.chmod(target, 0o666)
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(BaselineError):
        mutations.load_run_baseline(tmp_path)
    os.chmod(target, 0o666)
    target.unlink()
    with pytest.raises(BaselineError):
        mutations.load_run_baseline(tmp_path)


def test_mut05_verified_file_form(tmp_path: Path) -> None:
    base = make_config()
    raw = canonical.canonical_bytes(base)
    digest = canonical.sha256_hex(raw)
    path = tmp_path / "baseline.json"
    path.write_bytes(raw)
    assert mutations.load_verified_baseline_file(path, digest)["run_id"] == base["run_id"]
    path.write_bytes(raw + b"x")
    with pytest.raises(BaselineError):
        mutations.load_verified_baseline_file(path, digest)
    with pytest.raises(BaselineError):
        mutations.load_verified_baseline_file(tmp_path / "missing.json", digest)


def test_mut_queue_order_overflow_solve_active_and_events() -> None:
    base = make_config()
    events: list[dict[str, Any]] = []
    queue = mutations.MutationQueue()
    for ident in ("m1", "m2", "m3"):
        verdict = queue.submit(
            _mutation(ident, {"material": {"mu": 0.11}}), base, event_sink=events.append
        )
        assert verdict.accepted
    ids: list[str] = []
    for _ in range(3):
        record = queue.drain_one()
        assert record is not None
        ids.append(record.mutation_id)
    assert ids == ["m1", "m2", "m3"]
    assert queue.drain_one() is None
    kinds = [record["event"] for record in events]
    assert kinds == [
        "mutation_received",
        "mutation_validated",
        "mutation_queued",
        "mutation_received",
        "mutation_validated",
        "mutation_queued",
        "mutation_received",
        "mutation_validated",
        "mutation_queued",
    ]
    queue.solve_active = True
    verdict = queue.submit(
        _mutation("mx", {"material": {"mu": 0.11}}), base, event_sink=events.append
    )
    assert verdict.reason == "solve_active"
    assert events[-1] == {
        "event": "mutation_rejected",
        "mutation_id": "mx",
        "rejection_reason": "solve_active",
    }
    queue.solve_active = False
    for index in range(32):
        queue.submit(_mutation(f"q{index}", {"material": {"mu": 0.11}}), base)
    verdict = queue.submit(_mutation("q32", {"material": {"mu": 0.11}}), base)
    assert verdict.reason == "mutation_queue_full"
    assert len(queue) == 32


def test_mut_apply_next_records_lineage_event() -> None:
    base = make_config()
    events: list[dict[str, Any]] = []
    queue = mutations.MutationQueue()
    queue.submit(_mutation("m1", {"material": {"mu": 0.11}, "time": {"cfl_target": 0.4}}), base)
    record, applied = queue.apply_next(base, event_sink=events.append) or (None, None)
    assert record is not None and applied is not None
    assert applied["materials"]["mu"] == pytest.approx(0.11)
    assert applied["time"]["cfl_target"] == pytest.approx(0.4)
    assert events[-1]["event"] == "mutation_applied"
    assert events[-1]["whitelist_fields_changed"] == ["material.mu", "time.cfl_target"]
    assert (
        mutations.build_lineage(
            mutation_id=record.mutation_id,
            parent_hash=record.parent_hash,
            result_hash=events[-1]["resulting_config_hash"],
            fields_changed=events[-1]["whitelist_fields_changed"],
            validator_schema_version="1.1.0",
            outcome="accepted",
        )["outcome"]
        == "accepted"
    )
    with pytest.raises(MutationError):
        mutations.apply_mutation(base, _mutation("bad", {"material": {"mu": -1.0}}))


def test_mut_acceptance_blocks_violation_and_bad_outcome() -> None:
    good = mutations.judge_acceptance(
        outcome="completed", invariants_ok=True, detail=None, mutation_id="m"
    )
    assert good.accepted
    planted = mutations.judge_acceptance(
        outcome="completed", invariants_ok=False, detail="planted div blowup", mutation_id="m"
    )
    assert not planted.accepted
    assert planted.reason == "invariant_violation"
    assert planted.detail == "planted div blowup"
    diverged = mutations.judge_acceptance(
        outcome="diverged", invariants_ok=True, detail=None, mutation_id="m"
    )
    assert diverged.reason == "run_not_completed"


def test_mut_geometry_parameters_declared_and_bounded() -> None:
    base = make_config()
    base["geometry"]["parameters"] = {"radius": {"value": 0.5, "min": 0.1, "max": 1.0}}
    validate_config(base)
    good = _mutation("m", {"geometry_parameters": {"radius": 0.7}})
    assert mutations.validate_mutation(good, base).accepted
    applied = mutations.apply_mutation(base, good)
    assert applied["geometry"]["parameters"]["radius"]["value"] == pytest.approx(0.7)
    assert applied["geometry"]["parameters"]["radius"]["min"] == pytest.approx(0.1)
    unknown = mutations.validate_mutation(
        _mutation("m", {"geometry_parameters": {"nope": 0.5}}), base
    )
    assert unknown.reason == "geometry_parameter_undeclared"
    oob = mutations.validate_mutation(
        _mutation("m", {"geometry_parameters": {"radius": 9.0}}), base
    )
    assert oob.reason == "geometry_parameter_out_of_bounds"
