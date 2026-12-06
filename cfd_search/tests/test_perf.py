"""SYS-PERF-03 cost pilots + release-runner smoke (all nightly)."""

import json
import platform
import time
from pathlib import Path
from typing import Any

import pytest

from cfd_search import runner
from cfd_search.benchmarks import cavity3d, tgv
from cfd_search.serialize.config import validate_config
from cfd_search.solver.invariants import specific_ke

GOLDEN = Path(__file__).resolve().parents[2] / "configs" / "golden"


def _load(name: str) -> dict[str, Any]:
    raw = (GOLDEN / name).read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


def _pilot(label: str, cfg: dict[str, Any]) -> tuple[runner.RunResult, float]:
    start = time.perf_counter()
    result = runner.run(cfg)
    wall = time.perf_counter() - start
    assert result.outcome == "completed"
    rate = result.steps_taken / wall
    print(f"PILOT {label}: steps={result.steps_taken} wall={wall:.1f}s steps/s={rate:.2f}")
    return result, rate


def _as_unsteady(cfg: dict[str, Any], t_end: float) -> dict[str, Any]:
    cfg["time"]["run_mode"] = "unsteady"
    cfg["time"]["t_end"] = t_end
    del cfg["steady"]
    return cfg


@pytest.mark.nightly
def test_pilot_hw_record() -> None:
    print(f"HW: {platform.platform()} / {platform.processor()} / {platform.python_version()}")


@pytest.mark.nightly
def test_pilot_mms32() -> None:
    cfg = _load("g01_mms_32_ab2-cn.json")
    cfg["time"]["t_end"] = 0.4
    _, rate = _pilot("mms32", cfg)
    print(f"PROJECT mms32-full(t=1): 50 steps x {1 / rate:.2f}s = {50 / rate:.0f}s")


@pytest.mark.nightly
def test_pilot_poiseuille64() -> None:
    cfg = _as_unsteady(_load("g02_poiseuille_64_ab2-cn.json"), 0.2)
    _, rate = _pilot("poiseuille64", cfg)
    print(f"PROJECT poiseuille64-steady: ~58k steps (measured full run rules, {rate:.1f}/s)")


@pytest.mark.nightly
def test_pilot_quasi2d64() -> None:
    cfg = _as_unsteady(_load("g03_quasi2d_64_ab2-cn.json"), 0.07)
    _, rate = _pilot("quasi2d64", cfg)
    print(f"PROJECT quasi2d64-steady: per 10k steps {10000 / rate / 60:.1f} min")


@pytest.mark.nightly
def test_pilot_tgv32() -> None:
    cfg = tgv.build_config(32, t_end=1.0)
    validated = validate_config(cfg)
    ic = runner.build_initial_state(validated)
    ke0 = specific_ke(ic.u, ic.v, ic.w, validated.grid)
    result, rate = _pilot("tgv32", cfg)
    ke1 = specific_ke(result.state.u, result.state.v, result.state.w, validated.grid)
    print(f"TGV32: ke0={ke0:.4f} ke1={ke1:.4f}")
    assert ke1 < ke0
    print("PROJECT tgv32-full(t=10): lineage run only; truncated t=1 costed")


@pytest.mark.nightly
def test_pilot_tgv64() -> None:
    cfg = tgv.build_config(64, t_end=0.3)
    result, rate = _pilot("tgv64", cfg)
    dt = result.dt_history[0]
    steps = round(10.0 / dt)
    print(f"PROJECT tgv64-full(t=10): ~{steps} steps = {steps / rate / 60:.0f} min")


@pytest.mark.nightly
def test_pilot_cavity3d48() -> None:
    cfg = cavity3d.build_config(48, t_end=0.07)
    result, rate = _pilot("cavity3d48", cfg)
    assert float(result.state.u.max()) > 1e-6
    print(f"PROJECT cavity3d48-steady: per 10k steps {10000 / rate / 60:.1f} min")
