"""SYS-CKPT-01..05: checkpoints and restart (SPEC S7.5)."""

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
import pytest

from cfd_search.serialize import checkpoint
from cfd_search.solver.exceptions import CheckpointError, ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState
from cfd_search.tests.helpers import make_config


def _tiny_grid() -> Grid:
    return Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def _tiny_state(grid: Grid) -> SimState:
    rng = np.random.default_rng(21)
    return SimState(
        u=rng.standard_normal(grid.shape_u),
        v=rng.standard_normal(grid.shape_v),
        w=rng.standard_normal(grid.shape_w),
        phi=rng.standard_normal(grid.shape_c),
        t=0.03,
        step=3,
        dt=0.01,
        conv_prev=(
            rng.standard_normal(grid.shape_u),
            rng.standard_normal(grid.shape_v),
            rng.standard_normal(grid.shape_w),
        ),
        history_valid=True,
    )


def _relink(directory: Path) -> None:
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        data = (directory / entry["path"]).read_bytes()
        entry["sha256"] = hashlib.sha256(data).hexdigest()
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_ckpt_tierb_solid_mask_round_trip(tmp_path: Path) -> None:
    from cfd_search.geometry import mask as maskmod
    from cfd_search.geometry import sdf as sdfmod

    grid = _tiny_grid()
    cfg = make_config()
    cfg["geometry"] = {
        "tier": "B",
        "sdf": {"node": "sphere", "center": [0.5, 0.5, 0.5], "radius": 0.25},
        "parameters": {},
    }
    node = sdfmod.resolve_config_geometry(cfg["geometry"])
    assert node is not None
    mask = maskmod.tierb_from_sdf(node, grid)
    path = checkpoint.write_checkpoint(
        tmp_path, _tiny_state(grid), grid, cfg, run_id="r", mask=mask
    )
    stored = checkpoint.read_solid_mask(path / "fields.h5")
    assert stored is not None
    np.testing.assert_array_equal(stored, mask.cells)
    restored = checkpoint.load_checkpoint(path)
    assert restored.config["geometry"]["tier"] == "B"


def test_ckpt_tier_none_has_no_solid_mask(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    assert checkpoint.read_solid_mask(path / "fields.h5") is None


def test_ckpt02_missing_manifest_absent(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    (path / "manifest.json").unlink()
    assert checkpoint.find_latest_checkpoint(tmp_path) is None


def test_ckpt03_major_mismatch_errors(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    state_file = path / "state.json"
    obj = json.loads(state_file.read_text(encoding="utf-8"))
    obj["schema_version"] = "2.0.0"
    state_file.write_text(json.dumps(obj), encoding="utf-8")
    _relink(path)
    with pytest.raises(CheckpointError, match="major"):
        checkpoint.load_checkpoint(path)


def test_ckpt03_minor_migrator_applies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    state_file = path / "state.json"
    obj = json.loads(state_file.read_text(encoding="utf-8"))
    obj["schema_version"] = "1.0.0"
    del obj["mutation_lineage_ref"]
    state_file.write_text(json.dumps(obj), encoding="utf-8")
    _relink(path)

    def _migrate(old: dict[str, Any]) -> dict[str, Any]:
        assert old["schema_version"] == "1.0.0"
        old["schema_version"] = "1.1.0"
        old.setdefault("mutation_lineage_ref", None)
        return old

    monkeypatch.setitem(checkpoint.MIGRATORS, (1, 0), _migrate)
    restored = checkpoint.load_checkpoint(path)
    assert restored.state.step == 3


def test_ckpt04_tmp_crash_ignored(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    junk = tmp_path / "step_000099.tmp"
    junk.mkdir()
    (junk / "half.h5").write_bytes(b"junk")
    assert checkpoint.find_latest_checkpoint(tmp_path) == path


def test_ckpt04_scheme_mismatch_rejected() -> None:
    cfg = make_config()
    ckpt_cfg = make_config()
    ckpt_cfg["time"]["scheme"] = "explicit-ref"
    with pytest.raises(ConfigurationError, match="scheme"):
        checkpoint.check_restart_compat(cfg, ckpt_cfg, ckpt_sim_time=0.03)


def test_ckpt05_t_end_extension_rejected() -> None:
    cfg = make_config()
    cfg["time"]["t_end"] = 0.02
    ckpt_cfg = make_config()
    with pytest.raises(ConfigurationError, match="t_end"):
        checkpoint.check_restart_compat(cfg, ckpt_cfg, ckpt_sim_time=0.03)


def test_ser03_pressure_mismatch_is_s1(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    path = checkpoint.write_checkpoint(tmp_path, _tiny_state(grid), grid, cfg, run_id="r")
    with h5py.File(path / "fields.h5", "r+") as handle:
        p = handle["/fields/p"]
        p[0, 0, 0] = float(p[0, 0, 0]) + 1.0
    _relink(path)
    with pytest.raises(CheckpointError, match="S1"):
        checkpoint.load_checkpoint(path)


def _b1_short(t_end: float, interval: int, run_id: str = "ckpt") -> dict[str, Any]:
    from cfd_search.tests.helpers import set_b1_domain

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
    cfg["time"]["dt_fixed"] = 0.0625
    cfg["time"]["t_end"] = t_end
    cfg["checkpoint"]["interval_steps"] = interval
    cfg["run_id"] = run_id
    return cfg


def test_ckpt01_restart_matches_uninterrupted(tmp_path: Path) -> None:
    from cfd_search.serialize import driver

    out_a = tmp_path / "a"
    cfg_a = _b1_short(0.1875, 2, "ckpt-a")
    cfg_a["outputs"]["directory"] = str(out_a)
    cfg_a["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    full = driver.run_with_outputs(cfg_a)
    assert full.outcome == "completed"
    out_b = tmp_path / "b"
    cfg_b = _b1_short(0.125, 2, "ckpt-b")
    cfg_b["outputs"]["directory"] = str(out_b)
    cfg_b["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    part = driver.run_with_outputs(cfg_b)
    assert part.outcome == "completed"
    ckpt = checkpoint.find_latest_checkpoint(tmp_path / "ckpt")
    assert ckpt is not None
    cfg_c = _b1_short(0.1875, 2, "ckpt-c")
    cfg_c["outputs"]["directory"] = str(tmp_path / "c")
    cfg_c["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    resumed = driver.restart_with_checkpoint(cfg_c, ckpt)
    assert resumed.outcome == "completed"
    assert resumed.state.step == full.state.step
    np.testing.assert_allclose(resumed.state.u, full.state.u, rtol=0, atol=1e-12)
    np.testing.assert_allclose(resumed.state.v, full.state.v, rtol=0, atol=1e-12)
    np.testing.assert_allclose(resumed.state.w, full.state.w, rtol=0, atol=1e-12)
    assert resumed.state.phi is not None and full.state.phi is not None
    np.testing.assert_allclose(resumed.state.phi, full.state.phi, rtol=0, atol=1e-12)
    assert resumed.bootstrap_count == 0


def test_ckpt05_restart_lineage_and_hashes(tmp_path: Path) -> None:
    from cfd_search.serialize import driver

    cfg_b = _b1_short(0.125, 2, "ckpt-b5")
    cfg_b["outputs"]["directory"] = str(tmp_path / "b")
    cfg_b["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    part = driver.run_with_outputs(cfg_b)
    assert part.outcome == "completed"
    ckpt = checkpoint.find_latest_checkpoint(tmp_path / "ckpt")
    assert ckpt is not None
    cfg_c = _b1_short(0.25, 2, "ckpt-c5")
    cfg_c["outputs"]["directory"] = str(tmp_path / "c")
    cfg_c["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    resumed = driver.restart_with_checkpoint(cfg_c, ckpt)
    assert resumed.outcome == "completed"
    assert resumed.state.t == 0.25
    manifest = json.loads((tmp_path / "c" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parent_run_id"] == "ckpt-b5"
    assert manifest["parent_checkpoint_refs"] == [ckpt.name]
    fields_hash = hashlib.sha256((ckpt / "fields.h5").read_bytes()).hexdigest()
    assert manifest["benchmark_refs"] is None
    assert fields_hash == manifest["parent_fields_hash"]


def test_ckpt_rng_stream_round_trip(tmp_path: Path) -> None:
    grid = _tiny_grid()
    cfg = make_config()
    state = _tiny_state(grid)
    state.rng = np.random.default_rng(999)
    before = [float(state.rng.standard_normal()) for _ in range(3)]
    path = checkpoint.write_checkpoint(tmp_path, state, grid, cfg, run_id="r")
    fresh = _tiny_state(grid)
    fresh.rng = np.random.default_rng(999)
    assert [float(fresh.rng.standard_normal()) for _ in range(3)] == before
    restored = checkpoint.load_checkpoint(path)
    assert restored.state.rng is not None
    after = [float(restored.state.rng.standard_normal()) for _ in range(3)]
    expect = np.random.default_rng(999)
    [expect.standard_normal() for _ in range(3)]
    assert after == [float(expect.standard_normal()) for _ in range(3)]
