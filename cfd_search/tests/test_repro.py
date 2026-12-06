"""SYS-REPRO-01: same config + seed reproduces to solver tolerance."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cfd_search.serialize import hdf5
from cfd_search.tests.helpers import make_config, set_b1_domain

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(cfg_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "cfd_search", "run", str(cfg_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_repro01_same_config_seed_matches(tmp_path: Path) -> None:
    snapshots = []
    for index in range(2):
        root = tmp_path / f"run{index}"
        cfg = set_b1_domain(make_config(), 8)
        cfg["initial_condition"]["velocity"] = {"kind": "named_analytic", "analytic_id": "mms_b1"}
        cfg["body_force"] = {"kind": "manufactured", "manufactured_id": "mms_b1"}
        cfg["outputs"]["directory"] = str(root / "outputs" / "time-test")
        cfg["checkpoint"]["directory"] = str(root / "checkpoints")
        cfg_path = root / "config.json"
        root.mkdir(parents=True)
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _run_cli(cfg_path)
        fields = sorted((root / "outputs" / "time-test" / "fields").glob("step_*.h5"))
        assert len(fields) == 1
        snapshots.append(hdf5.read_snapshot(fields[0])[0])
    first, second = snapshots
    assert first.step == second.step and first.t == second.t
    assert first.step > 0
    assert float(np.abs(first.u).max()) > 0.1
    for a, b in (
        (first.u, second.u),
        (first.v, second.v),
        (first.w, second.w),
        (first.phi, second.phi),
    ):
        assert a is not None and b is not None
        assert float(np.abs(a - b).max()) <= 1e-12
