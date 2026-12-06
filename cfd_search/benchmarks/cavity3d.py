"""True-3D cavity release runner (S15.2; full gated runs later).

M1 scope: config builder + cost pilots only. The 5%-metric gate needs a
registered reference that does not exist yet.
"""

from __future__ import annotations

from typing import Any


def _wall_face() -> dict[str, Any]:
    return {
        "type": "no_slip",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }


def build_config(n: int = 48, t_end: float = 0.2, steady: bool = False) -> dict[str, Any]:
    """Lid-driven unit cube, Re=1000; unsteady pilot by default."""
    time: dict[str, Any] = {
        "scheme": "ab2-cn",
        "run_mode": "steady" if steady else "unsteady",
        "t_end": t_end,
        "dt_mode": "computed",
        "dt_fixed": None,
        "cfl_target": 0.5,
        "max_steps": 500000,
    }
    cfg: dict[str, Any] = {
        "schema_version": "1.1.0",
        "run_id": f"cavity3d-{n}",
        "benchmark_id": "cavity_3d",
        "sensitivity_run": False,
        "domain": {"bounds": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], "cells": [n, n, n]},
        "materials": {"rho": 1.0, "mu": 0.001},
        "boundary_conditions": {
            "x_min": _wall_face(),
            "x_max": _wall_face(),
            "y_min": _wall_face(),
            "y_max": {
                "type": "moving_wall",
                "normal_value": 0.0,
                "tangential_values": [1.0, 0.0],
                "pressure_type": "neumann",
                "pressure_value": 0.0,
            },
            "z_min": _wall_face(),
            "z_max": _wall_face(),
        },
        "geometry": {"tier": "none", "sdf": "none", "parameters": {}},
        "initial_condition": {
            "velocity": {"kind": "zero"},
            "pressure": {"kind": "zero"},
        },
        "body_force": {"kind": "none"},
        "time": time,
        "pressure": {"method": "auto"},
        "checkpoint": {"interval_steps": 5000, "directory": "checkpoints"},
        "outputs": {
            "directory": f"outputs/cavity3d-{n}",
            "snapshot_interval_steps": 0,
            "feature_interval_steps": 0,
            "overwrite_policy": "reject",
            "stl": {"enabled": False},
        },
        "features": {"q_threshold": 1.0, "report_wall_shear": False},
        "probes": [],
        "random": {"seed": 12345},
        "characteristics": {
            "characteristic_velocity": 1.0,
            "forcing_velocity": 1.0,
            "ke_bound": None,
        },
        "limits": {"max_cells": n**3, "memory_budget_bytes": 240 * n**3},
        "baseline_mutation_policy": {
            "inflow_velocity_range": None,
            "outlet_pressure_range_pa": None,
        },
    }
    if steady:
        cfg["steady"] = {"residual_tolerance": 1e-6, "sustain_steps": 100, "max_steps": 500000}
    return cfg
