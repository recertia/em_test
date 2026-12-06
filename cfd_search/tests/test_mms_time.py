"""SYS-MMS-01/04: time-integrated MMS order gates (S13, S14)."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from cfd_search import runner
from cfd_search.benchmarks import mms
from cfd_search.serialize.config import validate_config
from cfd_search.solver import divgrad
from cfd_search.solver.grid import Grid

GOLDEN = Path(__file__).resolve().parents[2] / "configs" / "golden"
LADDERS = {"ab2-cn": (1 / 32, 1 / 64, 1 / 128), "explicit-ref": (1 / 64, 1 / 128, 1 / 256)}
TEMPORAL_GATES = {"ab2-cn": 1.7, "explicit-ref": 0.9}


def _load(n: int, scheme: str) -> dict[str, Any]:
    raw = (GOLDEN / f"g01_mms_{n}_{scheme}.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


def _stack(fields: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    return np.stack(list(fields))


def _rel_l2(num: NDArray[np.float64], ref: NDArray[np.float64]) -> float:
    diff = float(np.linalg.norm((num - ref).ravel()))
    return diff / max(float(np.linalg.norm(ref.ravel())), 1e-30)


def _analytic_centres(grid: Grid, t: float) -> NDArray[np.float64]:
    # Like-with-like: analytic faces through the same centre averaging, so
    # the observation operator cancels instead of flooring the error.
    au, av, aw = mms.b1_velocity_faces(grid, t)
    return _stack(divgrad.to_cell_centres(au, av, aw, grid))


def _velocity_error(result: runner.RunResult, grid: Grid, t: float) -> float:
    ana = _analytic_centres(grid, t)
    num = _stack(divgrad.to_cell_centres(result.state.u, result.state.v, result.state.w, grid))
    return _rel_l2(num, ana)


@pytest.mark.parametrize("scheme", ["ab2-cn", "explicit-ref"])
def test_mms01_spatial_order(scheme: str) -> None:
    errs = []
    for n in (8, 16, 32):
        cfg = _load(n, scheme)
        result = runner.run(cfg)
        assert result.outcome == "completed"
        grid = validate_config(cfg).grid
        errs.append(_velocity_error(result, grid, 1.0))
    p816 = math.log2(errs[0] / errs[1])
    p1632 = math.log2(errs[1] / errs[2])
    print(f"MMS-01 {scheme}: E={[f'{e:.3e}' for e in errs]} p816={p816:.3f} p1632={p1632:.3f}")
    assert p1632 >= 1.8


@pytest.mark.parametrize("scheme", ["ab2-cn", "explicit-ref"])
def test_mms04_temporal(scheme: str) -> None:
    """Temporal ladder at fixed 32^3 (S14 as reconciled by ADR-008).

    Order is measured on dt-increments (self-convergence at fixed grid),
    which isolates the temporal machinery from the spatial floor. The
    analytic comparison is published as a diagnostic only.
    """
    dts = LADDERS[scheme]
    fields = []
    grid: Grid | None = None
    for dt in dts:
        cfg = _load(32, scheme)
        cfg["time"]["dt_mode"] = "fixed"
        cfg["time"]["dt_fixed"] = dt
        result = runner.run(cfg)
        assert result.outcome == "completed"
        grid = validate_config(cfg).grid
        fields.append(
            _stack(divgrad.to_cell_centres(result.state.u, result.state.v, result.state.w, grid))
        )
    assert grid is not None
    e12 = _rel_l2(fields[0], fields[1])
    e23 = _rel_l2(fields[1], fields[2])
    order = math.log2(e12 / e23)
    print(f"MMS-04 {scheme}: dE12={e12:.3e} dE23={e23:.3e} order={order:.3f}")
    assert order >= TEMPORAL_GATES[scheme]
    ana = _analytic_centres(grid, 1.0)
    print(f"MMS-04 {scheme}: analytic diagnostic={_rel_l2(fields[2], ana):.3e}")
