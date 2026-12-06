"""Taylor-Green release runner (S15.1 TGV sheet; full gated runs later).

M1 scope: config builder + cost pilots only. The S13 gate (KE within 3%
of an approved reference at t=5,10 plus monotone decay) needs a
registered reference that does not exist yet.
"""

from __future__ import annotations

from typing import Any


def _periodic_face() -> dict[str, Any]:
    return {
        "type": "periodic",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "periodic",
        "pressure_value": 0.0,
    }


def build_config(n: int = 32, t_end: float = 10.0) -> dict[str, Any]:
    """Full TGV run config: periodic box, B1-field IC, unforced decay."""
    faces = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    two_pi = 6.283185307179586
    return {
        "schema_version": "1.1.0",
        "run_id": f"tgv-{n}",
        "benchmark_id": "taylor_green",
        "sensitivity_run": False,
        "domain": {"bounds": [[0.0, two_pi], [0.0, two_pi], [0.0, two_pi]], "cells": [n, n, n]},
        "materials": {"rho": 1.0, "mu": 0.01},
        "boundary_conditions": {name: _periodic_face() for name in faces},
        "geometry": {"tier": "none", "sdf": "none", "parameters": {}},
        "initial_condition": {
            "velocity": {"kind": "named_analytic", "analytic_id": "mms_b1"},
            "pressure": {"kind": "zero"},
        },
        "body_force": {"kind": "none"},
        "time": {
            "scheme": "ab2-cn",
            "run_mode": "unsteady",
            "t_end": t_end,
            "dt_mode": "computed",
            "dt_fixed": None,
            "cfl_target": 0.5,
            "max_steps": 100000,
        },
        "pressure": {"method": "auto"},
        "checkpoint": {"interval_steps": 100000, "directory": "checkpoints"},
        "outputs": {
            "directory": f"outputs/tgv-{n}",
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
            "forcing_velocity": None,
            "ke_bound": None,
        },
        "limits": {"max_cells": n**3, "memory_budget_bytes": 240 * n**3},
        "baseline_mutation_policy": {
            "inflow_velocity_range": None,
            "outlet_pressure_range_pa": None,
        },
    }
