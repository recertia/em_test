"""Projection step primitives (explicit-ref form; shared by M1 schemes)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry.mask import SolidInput
from cfd_search.solver import boundary, divgrad, poisson
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid

UStar = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def correction_potential(
    u_star: NDArray[np.float64],
    v_star: NDArray[np.float64],
    w_star: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput,
    dt: float,
    method: str = "auto",
    pressure_rtol: float = poisson.PRESSURE_RTOL,
    pressure_max_iter: int = poisson.PRESSURE_MAX_ITER,
) -> tuple[NDArray[np.float64], poisson.SolveInfo]:
    """Solve ``laplacian(psi) = div(u*) / dt`` with S4.5 compatibility."""
    div = divgrad.divergence(u_star, v_star, w_star, grid, mask=mask)
    rhs = div / dt
    return poisson.solve_pressure(
        rhs,
        grid,
        bcs,
        mask=mask,
        dt=dt,
        u_star=(u_star, v_star, w_star),
        method=method,
        rtol=pressure_rtol,
        max_iter=pressure_max_iter,
    )


def apply_correction(
    u_star: NDArray[np.float64],
    v_star: NDArray[np.float64],
    w_star: NDArray[np.float64],
    psi: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput,
    dt: float,
) -> UStar:
    """Correct faces with ``-dt * grad(psi)`` and enforce boundary faces."""
    gx, gy, gz = divgrad.gradient(psi, grid, bcs, mask=mask)
    u = u_star - dt * gx
    v = v_star - dt * gy
    w = w_star - dt * gz
    boundary.enforce_face_velocities(u, v, w, grid, bcs)
    return u, v, w


def project(
    u_star: NDArray[np.float64],
    v_star: NDArray[np.float64],
    w_star: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput,
    dt: float,
    method: str = "auto",
    pressure_rtol: float = poisson.PRESSURE_RTOL,
    pressure_max_iter: int = poisson.PRESSURE_MAX_ITER,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """One non-incremental projection step; returns velocities and psi."""
    psi, _ = correction_potential(
        u_star,
        v_star,
        w_star,
        grid,
        bcs,
        mask,
        dt,
        method,
        pressure_rtol,
        pressure_max_iter,
    )
    u, v, w = apply_correction(u_star, v_star, w_star, psi, grid, bcs, mask, dt)
    return u, v, w, psi
