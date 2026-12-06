"""Shared test-only config builders (mutate the returned dict per test)."""

from __future__ import annotations

from typing import Any


def periodic_face() -> dict[str, Any]:
    return {
        "type": "periodic",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "periodic",
        "pressure_value": 0.0,
    }


def wall_face() -> dict[str, Any]:
    return {
        "type": "no_slip",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }


def make_config() -> dict[str, Any]:
    """Minimal valid config: 8^3 periodic unit cube, zero IC, ab2-cn."""
    faces = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    return {
        "schema_version": "1.1.0",
        "run_id": "time-test",
        "benchmark_id": None,
        "sensitivity_run": False,
        "domain": {"bounds": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], "cells": [8, 8, 8]},
        "materials": {"rho": 1.0, "mu": 0.1},
        "boundary_conditions": {name: periodic_face() for name in faces},
        "geometry": {"tier": "none", "sdf": "none", "parameters": {}},
        "initial_condition": {
            "velocity": {"kind": "zero"},
            "pressure": {"kind": "zero"},
        },
        "body_force": {"kind": "none"},
        "time": {
            "scheme": "ab2-cn",
            "run_mode": "unsteady",
            "t_end": 0.05,
            "dt_mode": "computed",
            "dt_fixed": None,
            "cfl_target": 0.5,
            "max_steps": 100000,
        },
        "pressure": {"method": "auto"},
        "checkpoint": {"interval_steps": 100000, "directory": "checkpoints"},
        "outputs": {
            "directory": "outputs/time-test",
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
        "limits": {"max_cells": 512, "memory_budget_bytes": 122880},
        "baseline_mutation_policy": {
            "inflow_velocity_range": None,
            "outlet_pressure_range_pa": None,
        },
    }


def make_wall_box_config() -> dict[str, Any]:
    """8^3 enclosed no-slip box (pressure Neumann); otherwise default."""
    cfg = make_config()
    faces = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    cfg["boundary_conditions"] = {name: wall_face() for name in faces}
    return cfg


def set_b1_domain(cfg: dict[str, Any], n: int = 8) -> dict[str, Any]:
    """Point a config at the [0, 2pi]^3 B1 box with matching limits."""
    import math

    two_pi = 2.0 * math.pi
    cfg["domain"] = {"bounds": [[0.0, two_pi], [0.0, two_pi], [0.0, two_pi]], "cells": [n, n, n]}
    cfg["limits"] = {"max_cells": n**3, "memory_budget_bytes": 240 * n**3}
    return cfg
