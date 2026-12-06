"""Poiseuille benchmark analysis (S15.1, GEOM-05)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfd_search.serialize import features
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState


def analytic_faces(
    grid: Grid, umax: float = 1.0, h: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Parabolic profile at faces (u spans y-centres; v/w zero)."""
    prof = umax * (1.0 - (grid.y_centres / h) ** 2)
    u = np.broadcast_to(prof[None, :, None], grid.shape_u).copy()
    v = np.zeros(grid.shape_v, dtype=np.float64)
    w = np.zeros(grid.shape_w, dtype=np.float64)
    return u, v, w


def wall_shear(state: SimState, grid: Grid, mu: float) -> tuple[float, float]:
    """Wall shear ``(bottom, top)``, signed, via rescaled cubic fit.

    Fourth-order one-sided reconstruction from the wall value (exact 0)
    plus the first three interior centre rows, averaged over x/z.
    """
    if grid.ny < 2:
        raise ValueError("wall shear needs at least 2 cells in y")
    d_bot = features.wall_normal_shear(
        0.0, float(state.u[:, 0, :].mean()), float(state.u[:, 1, :].mean()), grid.dy
    )
    d_top = -features.wall_normal_shear(
        0.0, float(state.u[:, -1, :].mean()), float(state.u[:, -2, :].mean()), grid.dy
    )
    return mu * d_bot, mu * d_top
