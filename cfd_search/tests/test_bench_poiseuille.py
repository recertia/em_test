"""SYS-BENCH-01 Poiseuille + GEOM-05 wall shear (S15.1/S13 per ADR-008)."""

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.benchmarks import metrics, poiseuille
from cfd_search.serialize.config import validate_config
from cfd_search.solver import divgrad
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

GOLDEN = Path(__file__).resolve().parents[2] / "configs" / "golden"


def _load_g02() -> dict[str, Any]:
    raw = (GOLDEN / "g02_poiseuille_64_ab2-cn.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


@pytest.fixture(scope="module")
def steady_all() -> dict[int, tuple[runner.RunResult, Grid]]:
    out: dict[int, tuple[runner.RunResult, Grid]] = {}
    for ny in (16, 32, 64):
        cfg = copy.deepcopy(_load_g02())
        if ny != 64:
            cfg["domain"]["cells"] = [8, ny, 8]
            cfg["limits"] = {"max_cells": 64 * ny, "memory_budget_bytes": 240 * 64 * ny}
            cfg["run_id"] = f"bench01-trend-{ny}"
        result = runner.run(cfg)
        assert result.outcome == "completed"
        assert result.steady_reached
        out[ny] = (result, validate_config(cfg).grid)
    return out


def _field_error(result: runner.RunResult, grid: Grid) -> float:
    au, av, aw = poiseuille.analytic_faces(grid)
    ana = np.stack(divgrad.to_cell_centres(au, av, aw, grid))
    num = np.stack(divgrad.to_cell_centres(result.state.u, result.state.v, result.state.w, grid))
    return metrics.rel_l2(num, ana)


def test_wall_shear_parabolic_exact() -> None:
    cfg = _load_g02()
    grid = validate_config(cfg).grid
    u, v, w = poiseuille.analytic_faces(grid)
    state = SimState(u=u, v=v, w=w, phi=np.zeros(grid.shape_c))
    tau_bot, tau_top = poiseuille.wall_shear(state, grid, mu=0.01)
    assert abs(abs(tau_bot) - 0.02) / 0.02 < 1e-9
    assert abs(abs(tau_top) - 0.02) / 0.02 < 1e-9


@pytest.mark.nightly
def test_bench01_gate(steady_all: dict[int, tuple[runner.RunResult, Grid]]) -> None:
    result, grid = steady_all[64]
    err = _field_error(result, grid)
    print(f"BENCH-01 Ny=64: relL2={err:.3e}")
    assert err < 1e-3


@pytest.mark.nightly
def test_geom05_wall_shear(steady_all: dict[int, tuple[runner.RunResult, Grid]]) -> None:
    result, grid = steady_all[32]
    tau_bot, tau_top = poiseuille.wall_shear(result.state, grid, mu=0.01)
    exact = 0.01 * 2.0 * 1.0 / 1.0
    print(f"GEOM-05: tau_bot={tau_bot:.6f} tau_top={tau_top:.6f} exact={exact}")
    assert abs(abs(tau_bot) - exact) / exact < 0.03
    assert abs(abs(tau_top) - exact) / exact < 0.03


@pytest.mark.nightly
def test_bench01_trend(steady_all: dict[int, tuple[runner.RunResult, Grid]]) -> None:
    errs = {ny: _field_error(result, grid) for ny, (result, grid) in steady_all.items()}
    p1 = math.log2(errs[16] / errs[32])
    p2 = math.log2(errs[32] / errs[64])
    print(f"BENCH-01 trend: E16={errs[16]:.3e} E32={errs[32]:.3e} E64={errs[64]:.3e}")
    print(f"BENCH-01 trend: p={p1:.2f},{p2:.2f}")
    assert 1.8 < p1 < 2.2
    assert 1.8 < p2 < 2.2
