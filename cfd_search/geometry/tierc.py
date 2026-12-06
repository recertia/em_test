"""Tier C ghost-cell immersed boundary (SPEC S3.4).

A ghost cell is a solid cell with at least one fluid 6-neighbour. Each
ghost carries its wall point ``x_b``, image point ``x_image`` (mirrored
across the wall along the SDF gradient), and precomputed trilinear
image weights over fluid cell centres (solid-corner weights dropped and
renormalized per S3.4). Ghost values extend the fluid profile into the
solid: ``u_ghost = 2*U_wall - u_image``.

Stencil failures (image point outside the domain, or all eight corners
solid) raise explicitly at build time; there is no silent downgrade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry.sdf import Resolved
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid


@dataclass(frozen=True)
class GhostField:
    """Precomputed Tier C ghost data (one build per geometry)."""

    shape: tuple[int, int, int]
    solid: NDArray[np.bool_]
    ghosts: NDArray[np.bool_]
    flat: NDArray[np.int64]
    normals: NDArray[np.float64]
    boundary: NDArray[np.float64]
    image: NDArray[np.float64]
    corners: NDArray[np.int64]
    weights: NDArray[np.float64]
    dropped: NDArray[np.int64]

    @property
    def count(self) -> int:
        return int(self.flat.size)


def _snap(t: float) -> float:
    if abs(t) < 1e-12:
        return 0.0
    if abs(t - 1.0) < 1e-12:
        return 1.0
    return t


def _six_neighbour_fluid(cells: NDArray[np.bool_]) -> NDArray[np.bool_]:
    fluid = ~cells
    near = np.zeros(cells.shape, dtype=bool)
    near[:, :, 1:] |= fluid[:, :, :-1]
    near[:, :, :-1] |= fluid[:, :, 1:]
    near[:, 1:, :] |= fluid[:, :-1, :]
    near[:, :-1, :] |= fluid[:, 1:, :]
    near[1:, :, :] |= fluid[:-1, :, :]
    near[:-1, :, :] |= fluid[1:, :, :]
    return near


def build_ghosts(node: Resolved, grid: Grid, cells: NDArray[np.bool_]) -> GhostField:
    """Build ghost data for a Tier B cell mask (fails closed on stencils)."""
    solid = np.asarray(cells, dtype=bool)
    if solid.shape != grid.shape_c:
        raise ValueError("solid mask shape does not match the grid")
    ghosts = solid & _six_neighbour_fluid(solid)
    flat = np.flatnonzero(ghosts)
    count = int(flat.size)
    normals = np.zeros((count, 3), dtype=np.float64)
    boundary = np.zeros((count, 3), dtype=np.float64)
    image = np.zeros((count, 3), dtype=np.float64)
    corners = np.zeros((count, 8), dtype=np.int64)
    weights = np.zeros((count, 8), dtype=np.float64)
    dropped = np.zeros(count, dtype=np.int64)
    if count == 0:
        return GhostField(
            shape=grid.shape_c,
            solid=solid,
            ghosts=ghosts,
            flat=flat,
            normals=normals,
            boundary=boundary,
            image=image,
            corners=corners,
            weights=weights,
            dropped=dropped,
        )
    zc, yc, xc = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    phi_c = sdfmod.evaluate_grid(node, xc, yc, zc)
    fluid = ~solid
    nz, ny, nx = grid.shape_c
    for row, lin in enumerate(flat):
        k, j, i = int(lin // (ny * nx)), int((lin // nx) % ny), int(lin % nx)
        gx, gy, gz = float(xc[k, j, i]), float(yc[k, j, i]), float(zc[k, j, i])
        phi_g = float(phi_c[k, j, i])
        (nx_, ny_, nz_), _ = sdfmod.gradient(node, gx, gy, gz)
        normals[row] = (nx_, ny_, nz_)
        bx, by, bz = gx - phi_g * nx_, gy - phi_g * ny_, gz - phi_g * nz_
        boundary[row] = (bx, by, bz)
        ix, iy, iz = gx - 2.0 * phi_g * nx_, gy - 2.0 * phi_g * ny_, gz - 2.0 * phi_g * nz_
        image[row] = (ix, iy, iz)
        if not (grid.x0 <= ix <= grid.x1 and grid.y0 <= iy <= grid.y1 and grid.z0 <= iz <= grid.z1):
            raise ConfigurationError(f"tierc: ghost {(k, j, i)} image point outside the domain")
        fx = (ix - grid.x0) / grid.dx - 0.5
        fy = (iy - grid.y0) / grid.dy - 0.5
        fz = (iz - grid.z0) / grid.dz - 0.5
        i0, j0, k0 = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
        tx, ty, tz = _snap(fx - i0), _snap(fy - j0), _snap(fz - k0)
        kept = 0
        total = 0.0
        for corner, (dk, dj, di) in enumerate(
            ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))
        ):
            kk, jj, ii = k0 + dk, j0 + dj, i0 + di
            wx = tx if di == 1 else 1.0 - tx
            wy = ty if dj == 1 else 1.0 - ty
            wz = tz if dk == 1 else 1.0 - tz
            w = wx * wy * wz
            if not (0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz):
                if w != 0.0:
                    raise ConfigurationError(
                        f"tierc: ghost {(k, j, i)} image stencil outside the domain"
                    )
                corners[row, corner] = 0
                continue
            corners[row, corner] = (kk * ny + jj) * nx + ii
            if fluid[kk, jj, ii]:
                weights[row, corner] = w
                total += w
                kept += 1
        if total == 0.0:
            raise ConfigurationError(
                f"tierc: ghost {(k, j, i)} has no fluid image corner (insufficient stencil)"
            )
        weights[row] /= total
        dropped[row] = 8 - kept
    return GhostField(
        shape=grid.shape_c,
        solid=solid,
        ghosts=ghosts,
        flat=flat,
        normals=normals,
        boundary=boundary,
        image=image,
        corners=corners,
        weights=weights,
        dropped=dropped,
    )


def image_values(field_c: NDArray[np.float64], ghost: GhostField) -> NDArray[np.float64]:
    """Trilinear image-point values scattered to ghost cells (zero elsewhere)."""
    if field_c.shape != ghost.shape:
        raise ValueError("cell field shape does not match the ghost grid")
    out = np.zeros(ghost.shape, dtype=np.float64)
    if ghost.count == 0:
        return out
    flat_field = np.asarray(field_c, dtype=np.float64).ravel()
    out.ravel()[ghost.flat] = np.einsum("gc,gc->g", ghost.weights, flat_field[ghost.corners])
    return out


def reconstruct_scalar(field_c: NDArray[np.float64], ghost: GhostField) -> NDArray[np.float64]:
    """Zero-normal-gradient ghost values (ghost = image point, S15.3 phi)."""
    return image_values(field_c, ghost)


def reconstruct_velocity(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    ghost: GhostField,
    wall: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Ghost velocities ``u_ghost = 2*U_wall - u_image`` (S3.4)."""
    gu = 2.0 * wall[0] - image_values(uc, ghost)
    gv = 2.0 * wall[1] - image_values(vc, ghost)
    gw = 2.0 * wall[2] - image_values(wc, ghost)
    gu[~ghost.ghosts] = 0.0
    gv[~ghost.ghosts] = 0.0
    gw[~ghost.ghosts] = 0.0
    return gu, gv, gw


def ib_faces(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    ghost: GhostField,
    wall: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]],
]:
    """Closed-face IB values at fluid-ghost pairs (face = centre mean).

    Only interior faces with exactly one fluid and one ghost neighbour
    carry IB data; every other closed face (solid-solid, thin-sliver,
    domain-boundary) stays zero. Returns ``((ibu, ibv, ibw), (mu, mv, mw))``
    with full-face-size values and IB-face masks.
    """
    for field in (uc, vc, wc):
        if field.shape != ghost.shape:
            raise ValueError("cell field shape does not match the ghost grid")
    gu, gv, gw = reconstruct_velocity(uc, vc, wc, ghost, wall)
    fluid = ~ghost.solid
    nz, ny, nx = ghost.shape
    ibu = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    ibv = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    ibw = np.zeros((nz + 1, ny, nx), dtype=np.float64)
    mu = np.zeros((nz, ny, nx + 1), dtype=bool)
    mv = np.zeros((nz, ny + 1, nx), dtype=bool)
    mw = np.zeros((nz + 1, ny, nx), dtype=bool)
    _fill_pairs(ibu, mu, uc, gu, ghost.ghosts, fluid, 2)
    _fill_pairs(ibv, mv, vc, gv, ghost.ghosts, fluid, 1)
    _fill_pairs(ibw, mw, wc, gw, ghost.ghosts, fluid, 0)
    return (ibu, ibv, ibw), (mu, mv, mw)


def ib_masks(
    ghost: GhostField,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Static IB-face masks (fluid-ghost pairs) for the S6 gate."""
    fluid = ~ghost.solid
    ghosts = ghost.ghosts
    nz, ny, nx = ghost.shape
    mu = np.zeros((nz, ny, nx + 1), dtype=bool)
    mv = np.zeros((nz, ny + 1, nx), dtype=bool)
    mw = np.zeros((nz + 1, ny, nx), dtype=bool)
    mu[:, :, 1:-1] = (fluid[:, :, :-1] & ghosts[:, :, 1:]) | (ghosts[:, :, :-1] & fluid[:, :, 1:])
    mv[:, 1:-1, :] = (fluid[:, :-1, :] & ghosts[:, 1:, :]) | (ghosts[:, :-1, :] & fluid[:, 1:, :])
    mw[1:-1, :, :] = (fluid[:-1, :, :] & ghosts[1:, :, :]) | (ghosts[:-1, :, :] & fluid[1:, :, :])
    return mu, mv, mw


def _fill_pairs(
    out: NDArray[np.float64],
    mask: NDArray[np.bool_],
    fc: NDArray[np.float64],
    gc: NDArray[np.float64],
    ghosts: NDArray[np.bool_],
    fluid: NDArray[np.bool_],
    axis: int,
) -> None:
    if axis == 2:
        left_fluid = fluid[:, :, :-1]
        right_ghost = ghosts[:, :, 1:]
        left_ghost = ghosts[:, :, :-1]
        right_fluid = fluid[:, :, 1:]
        pair = (left_fluid & right_ghost) | (left_ghost & right_fluid)
        mask[:, :, 1:-1] = pair
        face = np.where(
            left_fluid & right_ghost,
            0.5 * (fc[:, :, :-1] + gc[:, :, 1:]),
            0.5 * (gc[:, :, :-1] + fc[:, :, 1:]),
        )
        out[:, :, 1:-1] = np.where(pair, face, 0.0)
    elif axis == 1:
        left_fluid = fluid[:, :-1, :]
        right_ghost = ghosts[:, 1:, :]
        left_ghost = ghosts[:, :-1, :]
        right_fluid = fluid[:, 1:, :]
        pair = (left_fluid & right_ghost) | (left_ghost & right_fluid)
        mask[:, 1:-1, :] = pair
        face = np.where(
            left_fluid & right_ghost,
            0.5 * (fc[:, :-1, :] + gc[:, 1:, :]),
            0.5 * (gc[:, :-1, :] + fc[:, 1:, :]),
        )
        out[:, 1:-1, :] = np.where(pair, face, 0.0)
    else:
        left_fluid = fluid[:-1, :, :]
        right_ghost = ghosts[1:, :, :]
        left_ghost = ghosts[:-1, :, :]
        right_fluid = fluid[1:, :, :]
        pair = (left_fluid & right_ghost) | (left_ghost & right_fluid)
        mask[1:-1, :, :] = pair
        face = np.where(
            left_fluid & right_ghost,
            0.5 * (fc[:-1, :, :] + gc[1:, :, :]),
            0.5 * (gc[:-1, :, :] + fc[1:, :, :]),
        )
        out[1:-1, :, :] = np.where(pair, face, 0.0)
