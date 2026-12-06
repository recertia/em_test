"""CLI entry point: run, rejection, and M1 flag surface."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cfd_search.__main__ import main
from cfd_search.tests.helpers import make_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_config(tmp_path: Path) -> Path:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.01
    cfg["time"]["t_end"] = 0.03
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_cli_run_completes(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "cfd_search", "run", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert proc.returncode == 0
    assert "completed" in proc.stdout


def test_cli_rejects_bad_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = make_config()
    del cfg["time"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["run", str(path)]) == 2
    assert "rejected_configuration" in capsys.readouterr().err


def test_cli_failed_run_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = make_config()
    cfg["body_force"] = {"kind": "constant", "vector_acceleration": [100.0, 0.0, 0.0]}
    cfg["characteristics"]["ke_bound"] = 1000.0
    cfg["time"]["t_end"] = 0.3
    cfg["outputs"]["directory"] = str(tmp_path / "out")
    cfg["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    path = tmp_path / "blow.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["run", str(path)]) == 1
    assert "diverged" in capsys.readouterr().out


def test_cli_run_help_mentions_restart(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["run", "--help"])
    assert exited.value.code == 0
    assert "--restart" in capsys.readouterr().out


def _write_restart_pair(tmp_path: Path) -> tuple[Path, Path]:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.125
    cfg["time"]["t_end"] = 0.25
    cfg["checkpoint"]["interval_steps"] = 1
    cfg["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    cfg["outputs"]["directory"] = str(tmp_path / "out")
    cfg["run_id"] = "cli-a"
    first = tmp_path / "a.json"
    first.write_text(json.dumps(cfg), encoding="utf-8")
    cfg["time"]["t_end"] = 0.375
    cfg["outputs"]["directory"] = str(tmp_path / "out2")
    cfg["run_id"] = "cli-b"
    second = tmp_path / "b.json"
    second.write_text(json.dumps(cfg), encoding="utf-8")
    return first, second


def test_cli_restart_extends_run(tmp_path: Path) -> None:
    from cfd_search.serialize import checkpoint

    first, second = _write_restart_pair(tmp_path)
    assert main(["run", str(first)]) == 0
    ckpt = checkpoint.find_latest_checkpoint(tmp_path / "ckpt")
    assert ckpt is not None
    assert main(["run", str(second), "--restart", str(ckpt)]) == 0
    manifest = json.loads((tmp_path / "out2" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parent_run_id"] == "cli-a"


def test_cli_restart_rejects_scheme_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cfd_search.serialize import checkpoint

    first, second = _write_restart_pair(tmp_path)
    assert main(["run", str(first)]) == 0
    ckpt = checkpoint.find_latest_checkpoint(tmp_path / "ckpt")
    assert ckpt is not None
    obj = json.loads(second.read_text(encoding="utf-8"))
    obj["time"]["scheme"] = "explicit-ref"
    second.write_text(json.dumps(obj), encoding="utf-8")
    assert main(["run", str(second), "--restart", str(ckpt)]) == 2
    assert "rejected_configuration" in capsys.readouterr().err


def test_cli_rejects_existing_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = make_config()
    cfg["outputs"]["directory"] = str(tmp_path / "out")
    (tmp_path / "out").mkdir()
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["run", str(path)]) == 2
    assert "rejected_configuration" in capsys.readouterr().err


def test_cli_missing_checkpoint_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_config(tmp_path)
    assert main(["run", str(path), "--restart", str(tmp_path / "nope")]) == 2
    assert "rejected_configuration" in capsys.readouterr().err


def test_cli_export_stl_no_trimesh(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import numpy as np

    from cfd_search.serialize import hdf5
    from cfd_search.solver.grid import Grid
    from cfd_search.solver.state import SimState

    grid = Grid(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    state = SimState(
        u=np.zeros(grid.shape_u),
        v=np.zeros(grid.shape_v),
        w=np.zeros(grid.shape_w),
        phi=np.zeros(grid.shape_c),
    )
    fields = tmp_path / "fields.h5"
    hdf5.write_snapshot(
        fields, state, grid, run_id="stl", geometry_tier="none", pressure_kind="kinematic"
    )
    assert main(["export-stl", str(fields), str(tmp_path / "out.stl")]) == 2
    assert "trimesh" in capsys.readouterr().err


def test_cli_export_stl_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["export-stl", str(tmp_path / "nope.h5"), str(tmp_path / "out.stl")]) == 2
    assert "cannot read fields" in capsys.readouterr().err
