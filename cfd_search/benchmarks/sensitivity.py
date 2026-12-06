"""SENS-01 sensitivity suite: CFL x rtol x scheme on MMS32-B1 (M5).

Every record is labelled sensitivity/non-production; production
configs keep the frozen contract. Metric: rel-L2 velocity error vs
the analytic B1 field at t_end (like-with-like centre averaging).
Pressure method is forced to PCG: the periodic case is direct-eligible
and a direct solve would make the rtol leg meaningless.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cfd_search import runner
from cfd_search.benchmarks import mms
from cfd_search.serialize.config import validate_config
from cfd_search.solver import divgrad
from cfd_search.solver.grid import Grid

GOLDEN = Path(__file__).resolve().parent.parent.parent / "configs" / "golden"
CFL_VALUES = (0.3, 0.5, 0.7)
RTOL_VALUES = (1e-6, 1e-8, 1e-10)
SCHEMES = ("ab2-cn", "explicit-ref")


def _stack(fields: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    return np.stack(list(fields))


def _rel_l2(num: NDArray[np.float64], ref: NDArray[np.float64]) -> float:
    diff = float(np.linalg.norm((num - ref).ravel()))
    return diff / max(float(np.linalg.norm(ref.ravel())), 1e-30)


def _velocity_error(result: runner.RunResult, grid: Grid, t: float) -> float:
    au, av, aw = mms.b1_velocity_faces(grid, t)
    ana = _stack(divgrad.to_cell_centres(au, av, aw, grid))
    num = _stack(divgrad.to_cell_centres(result.state.u, result.state.v, result.state.w, grid))
    return _rel_l2(num, ana)


def run_suite(n: int = 32, t_end: float = 1.0) -> dict[str, Any]:
    """Run the 18-config sweep; returns the labelled JSON document."""
    records = []
    for scheme in SCHEMES:
        raw = (GOLDEN / f"g01_mms_{n}_{scheme}.json").read_text(encoding="utf-8")
        for cfl in CFL_VALUES:
            for rtol in RTOL_VALUES:
                cfg: dict[str, Any] = json.loads(raw)
                cfg["sensitivity_run"] = True
                cfg["time"]["dt_mode"] = "computed"
                cfg["time"]["dt_fixed"] = None
                cfg["time"]["cfl_target"] = cfl
                cfg["time"]["t_end"] = t_end
                cfg["pressure"]["method"] = "pcg"
                cfg["pressure"]["rtol"] = rtol
                grid = validate_config(cfg).grid
                start = time.perf_counter()
                result = runner.run(cfg)
                wall = time.perf_counter() - start
                assert result.outcome == "completed", (scheme, cfl, rtol, result.outcome)
                records.append(
                    {
                        "production": False,
                        "label": "sensitivity/non-production",
                        "scheme": scheme,
                        "cfl_target": cfl,
                        "pressure_method": "pcg",
                        "pressure_rtol": rtol,
                        "outcome": result.outcome,
                        "steps": result.steps_taken,
                        "rel_l2": _velocity_error(result, grid, t_end),
                        "wall_s": wall,
                    }
                )
    return {
        "suite": "SENS-01",
        "production": False,
        "label": "sensitivity/non-production",
        "base": {"case": "mms32-b1", "grid": n, "t_end": t_end},
        "records": records,
    }
