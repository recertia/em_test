"""SYS-SER-01..05: serialization contracts (SPEC S7)."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from cfd_search.serialize import driver, hdf5, jschema
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState
from cfd_search.tests.helpers import make_config

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"
EXAMPLES = SCHEMAS / "examples"
SCHEMA_FILES = [
    "manifest.schema.json",
    "feature_report.schema.json",
    "checkpoint_state.schema.json",
    "checkpoint_manifest.schema.json",
    "mutation.schema.json",
    "control_request.schema.json",
    "control_response.schema.json",
]
EXAMPLE_FILES = {
    "manifest.schema.json": "manifest.example.json",
    "feature_report.schema.json": "feature_report.example.json",
    "checkpoint_state.schema.json": "checkpoint_state.example.json",
    "checkpoint_manifest.schema.json": "checkpoint_manifest.example.json",
    "mutation.schema.json": "mutation.example.json",
    "control_request.schema.json": "control_request.example.json",
    "control_response.schema.json": "control_response.example.json",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SCHEMA_FILES)
def test_ser04_schema_example_valid(name: str) -> None:
    schema = _load(SCHEMAS / name)
    example = _load(EXAMPLES / EXAMPLE_FILES[name])
    jschema.validate(schema, example)


@pytest.mark.parametrize("name", SCHEMA_FILES)
def test_ser04_missing_required_rejected(name: str) -> None:
    schema = _load(SCHEMAS / name)
    example = _load(EXAMPLES / EXAMPLE_FILES[name])
    bad = copy.deepcopy(example)
    victim = next(iter(schema["required"]))
    del bad[victim]
    with pytest.raises(ConfigurationError, match="required"):
        jschema.validate(schema, bad)


@pytest.mark.parametrize("name", SCHEMA_FILES)
def test_ser04_wrong_type_rejected(name: str) -> None:
    schema = _load(SCHEMAS / name)
    example = _load(EXAMPLES / EXAMPLE_FILES[name])
    bad = copy.deepcopy(example)
    key = next(k for k, v in example.items() if isinstance(v, str))
    bad[key] = 17
    with pytest.raises(ConfigurationError):
        jschema.validate(schema, bad)


def test_ser04_unknown_field_rejected() -> None:
    schema = _load(SCHEMAS / "manifest.schema.json")
    example = _load(EXAMPLES / "manifest.example.json")
    bad = copy.deepcopy(example)
    bad["smuggled"] = True
    with pytest.raises(ConfigurationError, match="unknown field"):
        jschema.validate(schema, bad)


def test_ser02_write_failure_run_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cfd_search.serialize import checkpoint as ckptmod

    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.125
    cfg["time"]["t_end"] = 0.25
    cfg["checkpoint"]["interval_steps"] = 1
    cfg["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    cfg["outputs"]["directory"] = str(tmp_path / "out")
    calls: list[int] = []

    def _fail(*args: object, **kwargs: object) -> object:
        calls.append(1)
        raise OSError("disk on fire")

    monkeypatch.setattr(ckptmod, "write_checkpoint", _fail)
    result = driver.run_with_outputs(cfg)
    assert result.outcome == "completed"
    assert len(calls) == 2
    failed = [e for e in result.events if e["event"] == "checkpoint_write_failed"]
    assert len(failed) == 2


def test_ser04_local_ref_only() -> None:
    with pytest.raises(ConfigurationError, match="local"):
        jschema.validate({"$ref": "https://example.com/x.json"}, {})


def _extract(mask: NDArray[np.bool_]) -> tuple[NDArray[np.float64], float, int]:
    from cfd_search.serialize import stl

    return stl.extract_surface(mask, origin=(0.0, 0.0, 0.0), spacing=(0.25, 0.25, 0.25))


def test_ser05_cube_counts_area() -> None:
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    tris, area, count = _extract(mask)
    assert count == 48
    assert tris.shape == (48, 3, 3)
    assert area == pytest.approx(1.5)


def test_ser05_empty_mask() -> None:
    mask = np.zeros((4, 4, 4), dtype=bool)
    tris, area, count = _extract(mask)
    assert count == 0
    assert area == 0.0
    assert tris.shape == (0, 3, 3)


def test_ser05_normals_outward() -> None:
    from cfd_search.serialize import stl

    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    tris, _, count = stl.extract_surface(mask, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    assert count == 12
    centre = np.array([1.5, 1.5, 1.5])
    for tri in tris:
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        assert float(np.dot(normal, tri.mean(axis=0) - centre)) > 0.0


def test_ser05_no_trimesh_explicit_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from cfd_search.serialize import stl

    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    tris, _, _ = stl.extract_surface(mask, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    monkeypatch.setitem(sys.modules, "trimesh", None)
    with pytest.raises(ImportError, match="trimesh"):
        stl.write_stl(tmp_path / "out.stl", tris, source="test")


def test_solver_does_not_import_trimesh() -> None:
    import sys

    assert "trimesh" not in sys.modules
    root = Path(__file__).resolve().parents[1] / "cfd_search"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "stl.py" or "tests" in path.parts:
            continue
        if "trimesh" in path.read_text(encoding="utf-8"):
            offenders.append(str(path))
    assert offenders == []


def _tiny_state() -> tuple[Grid, SimState]:
    grid = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    rng = np.random.default_rng(11)
    state = SimState(
        u=rng.standard_normal(grid.shape_u),
        v=rng.standard_normal(grid.shape_v),
        w=rng.standard_normal(grid.shape_w),
        phi=rng.standard_normal(grid.shape_c),
        t=0.05,
        step=5,
        dt=0.01,
    )
    return grid, state


def test_ser01_hdf5_round_trip_identical(tmp_path: Path) -> None:
    grid, state = _tiny_state()
    path = tmp_path / "step_000005.h5"
    hdf5.write_snapshot(
        path, state, grid, run_id="ser01", geometry_tier="none", pressure_kind="kinematic"
    )
    back, meta = hdf5.read_snapshot(path)
    np.testing.assert_array_equal(back.u, state.u)
    np.testing.assert_array_equal(back.v, state.v)
    np.testing.assert_array_equal(back.w, state.w)
    assert back.phi is not None and state.phi is not None
    np.testing.assert_array_equal(back.phi, state.phi)
    assert meta["step"] == 5 and meta["sim_time"] == 0.05
    assert meta["run_id"] == "ser01" and meta["pressure_kind"] == "kinematic"


def test_ser02_mid_write_failure_keeps_prior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import h5py  # type: ignore[import-untyped]

    grid, state = _tiny_state()
    path = tmp_path / "step_000005.h5"
    hdf5.write_snapshot(
        path, state, grid, run_id="ser02", geometry_tier="none", pressure_kind="kinematic"
    )
    real_file = h5py.File

    def _boom(*args: object, **kwargs: object) -> object:
        raise OSError("disk on fire")

    monkeypatch.setattr(h5py, "File", _boom)
    with pytest.raises(OSError, match="disk on fire"):
        hdf5.write_snapshot(
            path, state, grid, run_id="ser02", geometry_tier="none", pressure_kind="kinematic"
        )
    monkeypatch.setattr(h5py, "File", real_file)
    back, meta = hdf5.read_snapshot(path)
    np.testing.assert_array_equal(back.u, state.u)
    assert meta["run_id"] == "ser02"
    assert list(tmp_path.iterdir()) == [path]
