"""Benchmark error metrics (BENCH-05; Ghia metric reconciled by ADR-008)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


def rel_l2(a: ArrayLike, b: ArrayLike) -> float:
    """Relative L2 ``||a-b||2/max(||b||2,1e-30)`` (S13 default)."""
    diff = float(np.linalg.norm((np.asarray(a) - np.asarray(b)).ravel()))
    return diff / max(float(np.linalg.norm(np.asarray(b).ravel())), 1e-30)


def ghia_profile_error(
    sim_u: ArrayLike,
    ref_u: ArrayLike,
    sim_v: ArrayLike,
    ref_v: ArrayLike,
    u_lid: float = 1.0,
) -> tuple[float, float]:
    """Per-profile RMS ``||sim-ref||2/(sqrt(N) U_lid)`` (S15.2 per ADR-008)."""
    if u_lid <= 0.0:
        raise ValueError("u_lid must be positive")
    su = np.asarray(sim_u, dtype=np.float64).ravel()
    ru = np.asarray(ref_u, dtype=np.float64).ravel()
    sv = np.asarray(sim_v, dtype=np.float64).ravel()
    rv = np.asarray(ref_v, dtype=np.float64).ravel()
    if su.shape != ru.shape or sv.shape != rv.shape:
        raise ValueError("sim and ref profiles must have equal length")
    if su.size == 0 or sv.size == 0:
        raise ValueError("profiles must be nonempty")
    norm_u = float(np.linalg.norm(su - ru)) / (math.sqrt(su.size) * u_lid)
    norm_v = float(np.linalg.norm(sv - rv)) / (math.sqrt(sv.size) * u_lid)
    return norm_u, norm_v
