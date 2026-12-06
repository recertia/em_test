"""Frozen MMS definitions: sampling and analytic sources (Annex B)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfd_search.solver.grid import Grid

NU_MMS = 0.1


def _mesh(
    z: NDArray[np.float64], y: NDArray[np.float64], x: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return xx, yy, zz


def b1_velocity_faces(
    grid: Grid, t: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """B1/B4 field at faces: single Fourier mode with exp(-3 nu t) decay."""
    decay = float(np.exp(-3.0 * NU_MMS * t))
    xu, yu, zu = _mesh(grid.z_centres, grid.y_centres, grid.x_faces)
    xv, yv, zv = _mesh(grid.z_centres, grid.y_faces, grid.x_centres)
    u = decay * np.sin(xu) * np.cos(yu) * np.cos(zu)
    v = -decay * np.cos(xv) * np.sin(yv) * np.cos(zv)
    w = np.zeros(grid.shape_w, dtype=np.float64)
    return u, v, w


def b1_velocity_centres(
    grid: Grid, t: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """B1/B4 field sampled directly at cell centres."""
    decay = float(np.exp(-3.0 * NU_MMS * t))
    xc, yc, zc = _mesh(grid.z_centres, grid.y_centres, grid.x_centres)
    u = decay * np.sin(xc) * np.cos(yc) * np.cos(zc)
    v = -decay * np.cos(xc) * np.sin(yc) * np.cos(zc)
    w = np.zeros(grid.shape_c, dtype=np.float64)
    return u, v, w


def b1_scalar_mode(grid: Grid) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """B1 x-mode at centres with its analytic Laplacian (-3 eigenvalue)."""
    xc, yc, zc = _mesh(grid.z_centres, grid.y_centres, grid.x_centres)
    phi = np.sin(xc) * np.cos(yc) * np.cos(zc)
    return phi, -3.0 * phi


def b2_velocity_faces(
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """B2 steady divergence-free field at faces (Annex B, ADR-004 fix)."""
    xu, yu, _ = _mesh(grid.z_centres, grid.y_centres, grid.x_faces)
    xv, yv, _ = _mesh(grid.z_centres, grid.y_faces, grid.x_centres)
    xw, yw, _ = _mesh(grid.z_faces, grid.y_centres, grid.x_centres)
    u = np.sin(xu) * np.cos(yu)
    v = -np.cos(xv) * np.sin(yv)
    w = 0.25 * np.cos(xw) * np.sin(yw)
    return u, v, w


def b2_convection_centres(
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Analytic ``C(u_m)`` at cell centres (compared directly; no source)."""
    xc, yc, _ = _mesh(grid.z_centres, grid.y_centres, grid.x_centres)
    cx = 0.5 * np.sin(2.0 * xc)
    cy = 0.5 * np.sin(2.0 * yc)
    cz = -0.125 * np.sin(2.0 * yc)
    return cx, cy, cz


def b3_star_faces(
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """B3 predictor ``u* = u_m + grad(q)`` at faces."""
    u, v, w = b1_velocity_faces(grid, t=0.0)
    xu, yu, zu = _mesh(grid.z_centres, grid.y_centres, grid.x_faces)
    xv, yv, zv = _mesh(grid.z_centres, grid.y_faces, grid.x_centres)
    xw, yw, zw = _mesh(grid.z_faces, grid.y_centres, grid.x_centres)
    u = u + 0.1 * np.cos(xu) * np.sin(yu) * np.sin(zu)
    v = v + 0.1 * np.sin(xv) * np.cos(yv) * np.sin(zv)
    w = w + 0.1 * np.sin(xw) * np.sin(yw) * np.cos(zw)
    return u, v, w


def b3_q_centres(grid: Grid) -> NDArray[np.float64]:
    """B3 scalar ``q = 0.1 sin x sin y sin z`` at cell centres."""
    xc, yc, zc = _mesh(grid.z_centres, grid.y_centres, grid.x_centres)
    return 0.1 * np.sin(xc) * np.sin(yc) * np.sin(zc)


def b1_source_faces(
    grid: Grid, t: float, nu: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """B1 manufactured source at faces for the ``p = 0`` split (Annex B).

    With ``u = exp(-3 nu t) u0`` the decay terms cancel exactly, leaving
    ``f = C(u)`` with ``p = 0``: ``C`` is quadratic, so the source carries
    ``exp(-6 nu t)``. Components: ``fx = sin x cos x cos^2 z``,
    ``fy = sin y cos y cos^2 z``, ``fz = 0`` (sympy-verified).
    """
    decay = float(np.exp(-6.0 * nu * t))
    xu, _, zu = _mesh(grid.z_centres, grid.y_centres, grid.x_faces)
    _, yv, zv = _mesh(grid.z_centres, grid.y_faces, grid.x_centres)
    fx = decay * np.sin(xu) * np.cos(xu) * np.cos(zu) ** 2
    fy = decay * np.sin(yv) * np.cos(yv) * np.cos(zv) ** 2
    fz = np.zeros(grid.shape_w, dtype=np.float64)
    return fx, fy, fz
