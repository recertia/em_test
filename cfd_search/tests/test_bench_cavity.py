"""SYS-BENCH-02 quasi-2D + BENCH-05/06 metric/registry (S15.2)."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.benchmarks import metrics, quasi2d, references
from cfd_search.serialize.config import validate_config
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.tests.helpers import make_config, wall_face

GOLDEN = Path(__file__).resolve().parents[2] / "configs" / "golden"
GHIA_ID = "GHIA1982_RE1000_CENTERLINES"


def _load_g03() -> dict[str, Any]:
    raw = (GOLDEN / "g03_quasi2d_64_ab2-cn.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


def test_bench05_metric_hand_value() -> None:
    ref_u = np.linspace(0.0, 1.0, 17)
    ref_v = np.linspace(0.0, -0.5, 17)
    err_u, err_v = metrics.ghia_profile_error(ref_u, ref_u, ref_v, ref_v)
    assert (err_u, err_v) == (0.0, 0.0)
    delta = 0.01
    err_u, err_v = metrics.ghia_profile_error(ref_u + delta, ref_u, ref_v - delta, ref_v)
    assert err_u == pytest.approx(delta)
    assert err_v == pytest.approx(delta)
    with pytest.raises(ValueError):
        metrics.ghia_profile_error(ref_u[:16], ref_u, ref_v, ref_v)


def test_bench06_registry_valid() -> None:
    reg = references.load_registry()
    assert GHIA_ID in reg.datasets
    ds = reg.datasets[GHIA_ID]
    assert ds.benchmark == "BENCH-02"
    assert ds.provenance
    assert len(ds.files) == 1


def _copy_registry_tree(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    target = root / "benchmarks" / "references"
    shutil.copytree(references.registry_dir(), target)
    return target


def test_bench06_tamper_rejected(tmp_path: Path) -> None:
    target = _copy_registry_tree(tmp_path)
    csv = target / "ghia1982_re1000_centerlines.csv"
    csv.write_bytes(csv.read_bytes().replace(b"-0.18109", b"-0.18108"))
    with pytest.raises(ConfigurationError, match="hash mismatch"):
        references.load_registry(target)


def test_bench06_missing_file_rejected(tmp_path: Path) -> None:
    target = _copy_registry_tree(tmp_path)
    (target / "ghia1982_re1000_centerlines.csv").unlink()
    with pytest.raises(ConfigurationError, match="missing"):
        references.load_registry(target)


def _approve_in_copy(tmp_path: Path, dataset_id: str) -> Path:
    target = _copy_registry_tree(tmp_path)
    reg_file = target / "registry.json"
    obj = json.loads(reg_file.read_text(encoding="utf-8"))
    for entry in obj["datasets"]:
        if entry["dataset_id"] == dataset_id:
            entry["approval_status"] = "approved"
    reg_file.write_text(json.dumps(obj), encoding="utf-8")
    return target


def test_bench06_series_shape(tmp_path: Path) -> None:
    target = _approve_in_copy(tmp_path, "TAYLOR_GREEN_RE100_REFERENCE")
    _, parsed = references.get_approved_dataset("TAYLOR_GREEN_RE100_REFERENCE", path=target)
    assert parsed["KE"][50] == pytest.approx(0.07396285375392336)
    assert parsed["KE"][100] == pytest.approx(0.026199082333210527)
    assert parsed["t"][0] == 0.0 and parsed["t"][-1] == 10.0


def test_bench06_tgv_approved_loads() -> None:
    reg = references.load_registry()
    assert reg.datasets["TAYLOR_GREEN_RE100_REFERENCE"].approval_status == "approved"
    _, parsed = references.get_approved_dataset("TAYLOR_GREEN_RE100_REFERENCE")
    assert parsed["KE"][50] == pytest.approx(0.07396285375392336)
    assert parsed["KE"][100] == pytest.approx(0.026199082333210527)


def test_bench06_approval_gate(tmp_path: Path) -> None:
    target = _copy_registry_tree(tmp_path)
    reg_file = target / "registry.json"
    obj = json.loads(reg_file.read_text(encoding="utf-8"))
    obj["datasets"][0]["approval_status"] = "proposed"
    reg_file.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(references.DatasetNotApprovedError, match="not approved"):
        references.get_approved_dataset(GHIA_ID, path=target)


def test_lid_drives_flow() -> None:
    cfg = make_config()
    faces = cfg["boundary_conditions"]
    faces["x_min"] = wall_face()
    faces["x_max"] = wall_face()
    faces["y_min"] = wall_face()
    faces["y_max"] = {
        "type": "moving_wall",
        "normal_value": 0.0,
        "tangential_values": [1.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    cfg["materials"] = {"rho": 1.0, "mu": 0.1}
    cfg["characteristics"]["ke_bound"] = 10.0
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.2
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert float(result.state.u[:, 4:, :].mean()) > 0.01


@pytest.mark.nightly
def test_bench02_gate() -> None:
    """RMS metric per ADR-008 (blocked on registry approval until approved)."""
    _, profiles = references.get_approved_dataset(GHIA_ID)
    cfg = _load_g03()
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.steady_reached
    grid = validate_config(cfg).grid
    sim_u, sim_v = quasi2d.extract_profiles(result.state, grid, profiles["u"][0], profiles["v"][0])
    err_u, err_v = metrics.ghia_profile_error(sim_u, profiles["u"][1], sim_v, profiles["v"][1])
    print(f"BENCH-02: err_u={err_u:.4f} err_v={err_v:.4f}")
    assert err_u <= 0.03
    assert err_v <= 0.03
