"""SYS-CFG-01/02: config schemas, golden configs, memory gate (SPEC S7.1, S10)."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from cfd_search.serialize import config
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "configs" / "golden"
SCHEMAS = ROOT / "schemas"

G01_FILES = [
    f"g01_mms_{n}_{scheme}.json" for n in (8, 16, 32) for scheme in ("ab2-cn", "explicit-ref")
]
BASE_GOLDEN = "g01_mms_8_ab2-cn.json"

EXPECTED_TOP_FIELDS = [
    "schema_version",
    "run_id",
    "benchmark_id",
    "sensitivity_run",
    "domain",
    "materials",
    "boundary_conditions",
    "geometry",
    "initial_condition",
    "body_force",
    "time",
    "pressure",
    "checkpoint",
    "outputs",
    "features",
    "probes",
    "random",
    "characteristics",
    "limits",
    "baseline_mutation_policy",
]


def _load(name: str) -> dict[str, Any]:
    obj: dict[str, Any] = json.loads((GOLDEN / name).read_text(encoding="utf-8"))
    return obj


def _delete_path(obj: dict[str, Any], path: tuple[str, ...]) -> None:
    node = obj
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]


@pytest.mark.parametrize("name", G01_FILES)
def test_golden_g01_valid(name: str) -> None:
    validated = config.load_config_file(GOLDEN / name)
    assert validated.grid.nx == validated.grid.ny == validated.grid.nz
    assert validated.bcs == DomainBCs.periodic_box()


def test_golden_g02_valid() -> None:
    validated = config.load_config_file(GOLDEN / "g02_poiseuille_64_ab2-cn.json")
    assert validated.config["benchmark_id"] == "poiseuille"
    assert (validated.grid.nx, validated.grid.ny, validated.grid.nz) == (8, 64, 8)
    assert validated.config["time"]["run_mode"] == "steady"
    chars = validated.config["characteristics"]
    assert chars["characteristic_velocity"] == 1.0
    assert chars["forcing_velocity"] == 1.0
    assert chars["ke_bound"] is None


def test_golden_g03_valid() -> None:
    validated = config.load_config_file(GOLDEN / "g03_quasi2d_64_ab2-cn.json")
    assert validated.config["benchmark_id"] == "quasi-2D"
    assert (validated.grid.nx, validated.grid.ny, validated.grid.nz) == (64, 64, 8)
    steady = validated.config["steady"]
    assert steady["residual_tolerance"] == 1e-6
    assert steady["sustain_steps"] == 100
    assert validated.bcs.y_max.face_type == "moving_wall"
    assert validated.bcs.y_max.tangential_values[0] == 1.0


def test_schema_required_keys_agree() -> None:
    schema = json.loads((SCHEMAS / "config.schema.json").read_text(encoding="utf-8"))
    assert set(schema["required"]) == set(config.REQUIRED_TOP_FIELDS)
    assert set(schema["required"]) == set(EXPECTED_TOP_FIELDS)
    assert schema["properties"]["schema_version"]["const"] == "1.1.0"


G04_CASES = [
    ("g04_01_missing_budget.json", "memory_budget_bytes"),
    ("g04_02_supplied_dx.json", "dx"),
    ("g04_03_nu_field.json", "nu"),
    ("g04_04_mu_zero.json", "mu"),
    ("g04_05_cfl_high.json", "cfl_target"),
    ("g04_06_unknown_field.json", "unknown"),
    ("g04_07_inflow_no_outlet.json", "inflow"),
    ("g04_08_direct_with_dirichlet.json", "direct"),
    ("g04_09_bdf2.json", "bdf2"),
]


@pytest.mark.parametrize("name,reason", G04_CASES, ids=[c[0] for c in G04_CASES])
def test_g04_invalid_reject(name: str, reason: str) -> None:
    with pytest.raises(ConfigurationError) as caught:
        config.load_config_file(GOLDEN / name)
    assert reason.lower() in str(caught.value).lower()


@pytest.mark.parametrize("key", EXPECTED_TOP_FIELDS)
def test_cfg01_required_top_field(key: str) -> None:
    bad = _load(BASE_GOLDEN)
    del bad[key]
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


CFG01_NESTED = [
    ("domain", "bounds"),
    ("domain", "cells"),
    ("materials", "rho"),
    ("materials", "mu"),
    ("boundary_conditions", "x_min"),
    ("geometry", "tier"),
    ("initial_condition", "velocity"),
    ("body_force", "kind"),
    ("time", "scheme"),
    ("pressure", "method"),
    ("checkpoint", "interval_steps"),
    ("outputs", "directory"),
    ("features", "q_threshold"),
    ("random", "seed"),
    ("limits", "max_cells"),
]


@pytest.mark.parametrize("path", CFG01_NESTED, ids=[".".join(p) for p in CFG01_NESTED])
def test_cfg01_required_nested_field(path: tuple[str, ...]) -> None:
    bad = _load(BASE_GOLDEN)
    _delete_path(bad, path)
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_cfg02_fixed_dt_rules() -> None:
    base = _load(BASE_GOLDEN)
    bad = copy.deepcopy(base)
    bad["time"]["dt_mode"] = "fixed"
    bad["time"]["dt_fixed"] = None
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)
    bad["time"]["dt_fixed"] = 0.0
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)
    bad["time"]["dt_fixed"] = 0.01
    config.validate_config(bad)
    bad2 = copy.deepcopy(base)
    bad2["time"]["dt_mode"] = "computed"
    bad2["time"]["dt_fixed"] = 0.01
    with pytest.raises(ConfigurationError):
        config.validate_config(bad2)


def test_cfg02_memory_budget() -> None:
    base = _load(BASE_GOLDEN)
    base["limits"]["memory_budget_bytes"] = 0
    with pytest.raises(ConfigurationError):
        config.validate_config(base)
    tight = _load(BASE_GOLDEN)
    tight["limits"]["memory_budget_bytes"] = 122880 - 1
    with pytest.raises(ConfigurationError):
        config.validate_config(tight)
    tight2 = _load(BASE_GOLDEN)
    tight2["limits"]["max_cells"] = 512 - 1
    with pytest.raises(ConfigurationError):
        config.validate_config(tight2)


def test_memory_gate_units() -> None:
    config.check_limits(8, 8, 8, 512, 122880)
    with pytest.raises(ConfigurationError, match="memory"):
        config.check_limits(8, 8, 8, 512, 122880 - 1)
    with pytest.raises(ConfigurationError, match="max_cells"):
        config.check_limits(8, 8, 8, 512 - 1, 122880)


def test_pressure_rtol_frozen_unless_sensitivity() -> None:
    prod = _load(BASE_GOLDEN)
    prod["pressure"]["rtol"] = 1e-6
    with pytest.raises(ConfigurationError, match="frozen"):
        config.validate_config(prod)
    prod2 = _load(BASE_GOLDEN)
    prod2["pressure"]["max_iter"] = 100
    with pytest.raises(ConfigurationError, match="frozen"):
        config.validate_config(prod2)
    sens = _load(BASE_GOLDEN)
    sens["sensitivity_run"] = True
    sens["pressure"]["rtol"] = 1e-6
    sens["pressure"]["max_iter"] = 100
    validated = config.validate_config(sens)
    assert validated.config["pressure"]["rtol"] == 1e-6
    assert validated.config["sensitivity_run"] is True


def test_perf01_estimate_formula() -> None:
    assert config.MEMORY_BYTES_PER_CELL == 240
    assert 240 * 64**3 == 62914560
    config.check_limits(64, 64, 64, 64**3, 62914560)
    with pytest.raises(ConfigurationError, match="memory"):
        config.check_limits(64, 64, 64, 64**3, 62914560 - 1)


def test_restart_mutation_combined_rejected() -> None:
    base = _load(BASE_GOLDEN)
    with pytest.raises(ConfigurationError, match="restart"):
        config.validate_run_request(base, restart_from="checkpoints/step_000100", mutation={"a": 1})
    config.validate_run_request(base, restart_from="checkpoints/step_000100", mutation=None)
    config.validate_run_request(base, restart_from=None, mutation={"a": 1})


def _with_geometry(geometry: dict[str, Any]) -> dict[str, Any]:
    obj = _load(BASE_GOLDEN)
    obj["geometry"] = geometry
    return obj


def test_sdf_tree_valid() -> None:
    geometry = {
        "tier": "B",
        "sdf": {
            "node": "union",
            "children": [
                {"node": "sphere", "center": [0.0, 0.0, 0.0], "radius": {"parameter": "r"}},
                {"node": "box", "center": [1.0, 0.0, 0.0], "half_extents": [0.5, 0.5, 0.5]},
            ],
        },
        "parameters": {"r": {"value": 1.0, "min": 0.5, "max": 2.0}},
    }
    config.validate_config(_with_geometry(geometry))


def test_sdf_bad_node_kind_rejected() -> None:
    geometry = {"tier": "B", "sdf": {"node": "torus", "radius": 1.0}, "parameters": {}}
    with pytest.raises(ConfigurationError):
        config.validate_config(_with_geometry(geometry))


def test_sdf_children_counts_rejected() -> None:
    leaf = {"node": "sphere", "center": [0.0, 0.0, 0.0], "radius": 1.0}
    one_child = {"tier": "B", "sdf": {"node": "union", "children": [leaf]}, "parameters": {}}
    with pytest.raises(ConfigurationError):
        config.validate_config(_with_geometry(one_child))
    three_child = {
        "tier": "B",
        "sdf": {"node": "difference", "children": [leaf, leaf, leaf]},
        "parameters": {},
    }
    with pytest.raises(ConfigurationError):
        config.validate_config(_with_geometry(three_child))


def test_sdf_undeclared_parameter_rejected() -> None:
    geometry = {
        "tier": "B",
        "sdf": {"node": "sphere", "center": [0.0, 0.0, 0.0], "radius": {"parameter": "nope"}},
        "parameters": {},
    }
    with pytest.raises(ConfigurationError):
        config.validate_config(_with_geometry(geometry))


def test_sdf_zero_normal_rejected() -> None:
    geometry = {
        "tier": "B",
        "sdf": {"node": "plane", "point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 0.0]},
        "parameters": {},
    }
    with pytest.raises(ConfigurationError):
        config.validate_config(_with_geometry(geometry))


def test_unknown_manufactured_id_rejected() -> None:
    bad = _load(BASE_GOLDEN)
    bad["body_force"]["manufactured_id"] = "mms_b9"
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_unknown_analytic_id_rejected() -> None:
    bad = _load(BASE_GOLDEN)
    bad["initial_condition"]["velocity"]["analytic_id"] = "nope"
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_uniform_without_vector_rejected() -> None:
    bad = _load(BASE_GOLDEN)
    bad["initial_condition"]["velocity"] = {"kind": "uniform"}
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_named_without_id_rejected() -> None:
    bad = _load(BASE_GOLDEN)
    bad["initial_condition"]["velocity"] = {"kind": "named_analytic"}
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_constant_without_vector_rejected() -> None:
    bad = _load(BASE_GOLDEN)
    bad["body_force"] = {"kind": "constant"}
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)


def test_steady_conditional() -> None:
    steady_block = {"residual_tolerance": 1e-6, "sustain_steps": 100, "max_steps": 1000}
    ok = _load(BASE_GOLDEN)
    ok["time"]["run_mode"] = "steady"
    ok["steady"] = steady_block
    config.validate_config(ok)
    bad = _load(BASE_GOLDEN)
    bad["steady"] = steady_block
    with pytest.raises(ConfigurationError):
        config.validate_config(bad)
    bad2 = _load(BASE_GOLDEN)
    bad2["time"]["run_mode"] = "steady"
    with pytest.raises(ConfigurationError):
        config.validate_config(bad2)
