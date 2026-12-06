"""Quasi-2D cavity profile extraction (S15.2)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from cfd_search.solver import divgrad
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState


def _sample(field: NDArray[np.float64], grid: Grid, x: float, y: float, z: float) -> float:
    coords = np.array(
        [
            [(z - grid.z0) / grid.dz - 0.5],
            [(y - grid.y0) / grid.dy - 0.5],
            [(x - grid.x0) / grid.dx - 0.5],
        ]
    )
    out: NDArray[np.float64] = map_coordinates(field, coords, order=1, mode="nearest")
    return float(out[0])


def _at_wall(station: float) -> bool:
    return station <= 1e-12 or station >= 1.0 - 1e-12


def extract_profiles(
    state: SimState,
    grid: Grid,
    stations_u: Sequence[float],
    stations_v: Sequence[float],
    lid: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulated centreline values at Ghia stations.

    Interior stations use trilinear interpolation of the cell-centred
    field; wall stations use the exact boundary values (both fields know
    the walls exactly, where linear interpolation is undefined).
    """
    uc, vc, _ = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    sim_u = np.array(
        [
            0.0 if s <= 1e-12 else (lid if s >= 1.0 - 1e-12 else _sample(uc, grid, 0.5, s, 0.5))
            for s in stations_u
        ]
    )
    sim_v = np.array([0.0 if _at_wall(s) else _sample(vc, grid, s, 0.5, 0.5) for s in stations_v])
    return sim_u, sim_v
