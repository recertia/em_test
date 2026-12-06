"""Momentum-conserving central convection operator (SPEC S5.3)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid


def _check(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> None:
    if u.shape != grid.shape_u or v.shape != grid.shape_v or w.shape != grid.shape_w:
        raise ValueError("velocity array shapes do not match the grid")


def convection(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Discrete ``C(u)`` at faces in momentum-conserving MAC form.

    Face-to-face fluxes with linear interpolation of the transported
    velocity. Periodic axes wrap; non-periodic boundary planes are zero
    (the M1 predictor overwrites them with boundary values).
    """
    _check(u, v, w, grid)
    px = bcs.x_min.face_type == "periodic"
    py = bcs.y_min.face_type == "periodic"
    pz = bcs.z_min.face_type == "periodic"
    cu = _component_u(u, v, w, grid)
    cv = _component_v(u, v, w, grid)
    cw = _component_w(u, v, w, grid)
    if not px:
        cu[:, :, 0] = 0.0
        cu[:, :, -1] = 0.0
    if not py:
        cu[:, 0, :] = 0.0
        cu[:, -1, :] = 0.0
    if not pz:
        cu[0, :, :] = 0.0
        cu[-1, :, :] = 0.0
    if not px:
        cv[:, :, 0] = 0.0
        cv[:, :, -1] = 0.0
    if not py:
        cv[:, 0, :] = 0.0
        cv[:, -1, :] = 0.0
    if not pz:
        cv[0, :, :] = 0.0
        cv[-1, :, :] = 0.0
    if not px:
        cw[:, :, 0] = 0.0
        cw[:, :, -1] = 0.0
    if not py:
        cw[:, 0, :] = 0.0
        cw[:, -1, :] = 0.0
    if not pz:
        cw[0, :, :] = 0.0
        cw[-1, :, :] = 0.0
    return cu, cv, cw


def _component_u(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> NDArray[np.float64]:
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    centre = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
    flux = centre * centre
    jump = (flux - np.roll(flux, 1, axis=2)) / dx
    xterm = np.zeros_like(u)
    xterm[:, :, 0] = jump[:, :, 0]
    xterm[:, :, 1:-1] = jump[:, :, 1:]
    xterm[:, :, -1] = jump[:, :, 0]
    edge_v = 0.5 * (v + np.roll(v, 1, axis=2))
    vn = np.concatenate([edge_v, edge_v[:, :, :1]], axis=2)
    edge_u = 0.5 * (u + np.roll(u, 1, axis=1))
    un = np.concatenate([edge_u, edge_u[:, :1, :]], axis=1)
    g = vn * un
    yterm = (g[:, 1:, :] - g[:, :-1, :]) / dy
    edge_w = 0.5 * (w + np.roll(w, 1, axis=2))
    wn = np.concatenate([edge_w, edge_w[:, :, :1]], axis=2)
    uz = 0.5 * (u + np.roll(u, 1, axis=0))
    uz_all = np.concatenate([uz, uz[:1, :, :]], axis=0)
    h = wn * uz_all
    zterm = (h[1:, :, :] - h[:-1, :, :]) / dz
    out: NDArray[np.float64] = xterm + yterm + zterm
    return out


def _component_v(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> NDArray[np.float64]:
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    uq = 0.5 * (u + np.roll(u, 1, axis=1))
    uqa = np.concatenate([uq, uq[:, :1, :]], axis=1)
    vq = 0.5 * (v + np.roll(v, 1, axis=2))
    vqb = np.concatenate([vq, vq[:, :, :1]], axis=2)
    fx = uqa * vqb
    xterm = (fx[:, :, 1:] - fx[:, :, :-1]) / dx
    centre = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    flux = centre * centre
    jump = (flux - np.roll(flux, 1, axis=1)) / dy
    yterm = np.zeros_like(v)
    yterm[:, 0, :] = jump[:, 0, :]
    yterm[:, 1:-1, :] = jump[:, 1:, :]
    yterm[:, -1, :] = jump[:, 0, :]
    wq = 0.5 * (w + np.roll(w, 1, axis=1))
    wqa = np.concatenate([wq, wq[:, :1, :]], axis=1)
    vqz = 0.5 * (v + np.roll(v, 1, axis=0))
    vqza = np.concatenate([vqz, vqz[:1, :, :]], axis=0)
    fz = wqa * vqza
    zterm = (fz[1:, :, :] - fz[:-1, :, :]) / dz
    out: NDArray[np.float64] = xterm + yterm + zterm
    return out


def _component_w(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> NDArray[np.float64]:
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    uq = 0.5 * (u + np.roll(u, 1, axis=0))
    uqa = np.concatenate([uq, uq[:1, :, :]], axis=0)
    wq = 0.5 * (w + np.roll(w, 1, axis=2))
    wqb = np.concatenate([wq, wq[:, :, :1]], axis=2)
    fx = uqa * wqb
    xterm = (fx[:, :, 1:] - fx[:, :, :-1]) / dx
    vq = 0.5 * (v + np.roll(v, 1, axis=0))
    vqa = np.concatenate([vq, vq[:1, :, :]], axis=0)
    wqy = 0.5 * (w + np.roll(w, 1, axis=1))
    wqyb = np.concatenate([wqy, wqy[:, :1, :]], axis=1)
    fy = vqa * wqyb
    yterm = (fy[:, 1:, :] - fy[:, :-1, :]) / dy
    centre = 0.5 * (w[:-1, :, :] + w[1:, :, :])
    flux = centre * centre
    jump = (flux - np.roll(flux, 1, axis=0)) / dz
    zterm = np.zeros_like(w)
    zterm[0, :, :] = jump[0, :, :]
    zterm[1:-1, :, :] = jump[1:, :, :]
    zterm[-1, :, :] = jump[0, :, :]
    out: NDArray[np.float64] = xterm + yterm + zterm
    return out
