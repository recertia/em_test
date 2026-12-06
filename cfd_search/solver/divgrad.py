"""Divergence, gradient, curl, and adjoint inner products (SPEC S3.1)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.grid import Grid


def _check_velocity_shapes(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> None:
    if u.shape != grid.shape_u or v.shape != grid.shape_v or w.shape != grid.shape_w:
        raise ValueError("velocity array shapes do not match the grid")


def _check_centre_shape(phi: NDArray[np.float64], grid: Grid) -> None:
    if phi.shape != grid.shape_c:
        raise ValueError("cell-centre array shape does not match the grid")


def divergence(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    mask: SolidInput = None,
) -> NDArray[np.float64]:
    """Discrete divergence at cell centres; closed faces carry zero flux."""
    _check_velocity_shapes(u, v, w, grid)
    if maskmod.has_solid(mask, grid):
        u = u * ~maskmod.face_solid_u(mask, grid)
        v = v * ~maskmod.face_solid_v(mask, grid)
        w = w * ~maskmod.face_solid_w(mask, grid)
    return (
        (u[:, :, 1:] - u[:, :, :-1]) / grid.dx
        + (v[:, 1:, :] - v[:, :-1, :]) / grid.dy
        + (w[1:, :, :] - w[:-1, :, :]) / grid.dz
    )


def gradient(
    phi: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Discrete gradient at faces.

    Interior faces use central differences. Domain boundary faces follow
    the pressure type: periodic wraps, Neumann is zero, Dirichlet uses
    the true ghost point (M4 inhomogeneous outlet data enters as
    ``2(phi-g)/h``). Closed faces are zero so that ``div(grad)`` matches
    the assembled Laplacian.
    """
    _check_centre_shape(phi, grid)
    gx = np.zeros(grid.shape_u, dtype=np.float64)
    gy = np.zeros(grid.shape_v, dtype=np.float64)
    gz = np.zeros(grid.shape_w, dtype=np.float64)
    gx[:, :, 1:-1] = (phi[:, :, 1:] - phi[:, :, :-1]) / grid.dx
    gy[:, 1:-1, :] = (phi[:, 1:, :] - phi[:, :-1, :]) / grid.dy
    gz[1:-1, :, :] = (phi[1:, :, :] - phi[:-1, :, :]) / grid.dz
    _boundary_gradient(gx, phi, bcs.x_min, bcs.x_max, 2, grid.dx)
    _boundary_gradient(gy, phi, bcs.y_min, bcs.y_max, 1, grid.dy)
    _boundary_gradient(gz, phi, bcs.z_min, bcs.z_max, 0, grid.dz)
    if maskmod.has_solid(mask, grid):
        gx[maskmod.face_solid_u(mask, grid)] = 0.0
        gy[maskmod.face_solid_v(mask, grid)] = 0.0
        gz[maskmod.face_solid_w(mask, grid)] = 0.0
    return gx, gy, gz


def _boundary_gradient(
    g: NDArray[np.float64],
    phi: NDArray[np.float64],
    lo: FaceBC,
    hi: FaceBC,
    axis: int,
    h: float,
) -> None:
    if axis == 2:
        if lo.pressure_type == "periodic":
            g[:, :, 0] = (phi[:, :, 0] - phi[:, :, -1]) / h
        elif lo.pressure_type == "dirichlet":
            g[:, :, 0] = 2.0 * (phi[:, :, 0] - lo.pressure_value) / h
        if hi.pressure_type == "periodic":
            g[:, :, -1] = (phi[:, :, 0] - phi[:, :, -1]) / h
        elif hi.pressure_type == "dirichlet":
            g[:, :, -1] = -2.0 * (phi[:, :, -1] - hi.pressure_value) / h
    elif axis == 1:
        if lo.pressure_type == "periodic":
            g[:, 0, :] = (phi[:, 0, :] - phi[:, -1, :]) / h
        elif lo.pressure_type == "dirichlet":
            g[:, 0, :] = 2.0 * (phi[:, 0, :] - lo.pressure_value) / h
        if hi.pressure_type == "periodic":
            g[:, -1, :] = (phi[:, 0, :] - phi[:, -1, :]) / h
        elif hi.pressure_type == "dirichlet":
            g[:, -1, :] = -2.0 * (phi[:, -1, :] - hi.pressure_value) / h
    else:
        if lo.pressure_type == "periodic":
            g[0, :, :] = (phi[0, :, :] - phi[-1, :, :]) / h
        elif lo.pressure_type == "dirichlet":
            g[0, :, :] = 2.0 * (phi[0, :, :] - lo.pressure_value) / h
        if hi.pressure_type == "periodic":
            g[-1, :, :] = (phi[0, :, :] - phi[-1, :, :]) / h
        elif hi.pressure_type == "dirichlet":
            g[-1, :, :] = -2.0 * (phi[-1, :, :] - hi.pressure_value) / h


def _central_diff_axis(
    f: NDArray[np.float64], h: float, axis: int, *, periodic: bool
) -> NDArray[np.float64]:
    if periodic:
        return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * h)
    out = np.zeros_like(f)
    if axis == 0:
        out[1:-1, :, :] = (f[2:, :, :] - f[:-2, :, :]) / (2.0 * h)
    elif axis == 1:
        out[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * h)
    else:
        out[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * h)
    return out


def curl_of_gradient(
    phi: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Cell-centred curl of the discrete gradient field.

    Face gradients are averaged to centres, then differenced centrally.
    Non-periodic axes are valid on interior slices ``1:-1`` only and zero
    elsewhere; periodic axes wrap. Near solids the caller must restrict to
    cells with a full fluid stencil.
    """
    _check_centre_shape(phi, grid)
    gx, gy, gz = gradient(phi, grid, bcs, mask=mask)
    gxc = 0.5 * (gx[:, :, :-1] + gx[:, :, 1:])
    gyc = 0.5 * (gy[:, :-1, :] + gy[:, 1:, :])
    gzc = 0.5 * (gz[:-1, :, :] + gz[1:, :, :])
    px = bcs.x_min.face_type == "periodic"
    py = bcs.y_min.face_type == "periodic"
    pz = bcs.z_min.face_type == "periodic"
    cx = _central_diff_axis(gzc, grid.dy, 1, periodic=py) - _central_diff_axis(
        gyc, grid.dz, 0, periodic=pz
    )
    cy = _central_diff_axis(gxc, grid.dz, 0, periodic=pz) - _central_diff_axis(
        gzc, grid.dx, 2, periodic=px
    )
    cz = _central_diff_axis(gyc, grid.dx, 2, periodic=px) - _central_diff_axis(
        gxc, grid.dy, 1, periodic=py
    )
    return cx, cy, cz


def to_cell_centres(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Average face velocities to cell centres (SPEC S6.1)."""
    _check_velocity_shapes(u, v, w, grid)
    uc = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
    vc = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    wc = 0.5 * (w[:-1, :, :] + w[1:, :, :])
    return uc, vc, wc


def inner_product_c(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    grid: Grid,
    mask: SolidInput = None,
) -> float:
    """Cell-centred inner product over fluid cells."""
    _check_centre_shape(a, grid)
    _check_centre_shape(b, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    return float((a * b * fluid).sum() * grid.dV)


def inner_product_faces(
    u: NDArray[np.float64],
    gu: NDArray[np.float64],
    v: NDArray[np.float64],
    gv: NDArray[np.float64],
    w: NDArray[np.float64],
    gw: NDArray[np.float64],
    grid: Grid,
) -> float:
    """Face inner product with half weight on domain boundary planes."""
    _check_velocity_shapes(u, v, w, grid)
    _check_velocity_shapes(gu, gv, gw, grid)
    wu = np.full(grid.shape_u, grid.dV, dtype=np.float64)
    wu[:, :, 0] *= 0.5
    wu[:, :, -1] *= 0.5
    wv = np.full(grid.shape_v, grid.dV, dtype=np.float64)
    wv[:, 0, :] *= 0.5
    wv[:, -1, :] *= 0.5
    ww = np.full(grid.shape_w, grid.dV, dtype=np.float64)
    ww[0, :, :] *= 0.5
    ww[-1, :, :] *= 0.5
    return float((u * gu * wu).sum() + (v * gv * wv).sum() + (w * gw * ww).sum())


def _dirichlet_weight(pressure_type: str) -> float:
    # Homogeneous true-ghost Dirichlet contributes nothing (antisymmetric
    # cancellation); inhomogeneous data adds explicit outward-u*g terms.
    return 0.0 if pressure_type == "dirichlet" else 1.0


def _dirichlet_face_term(
    outward: NDArray[np.float64],
    face: FaceBC,
    adj: NDArray[np.bool_],
    area: float,
) -> float:
    if face.pressure_type != "dirichlet" or face.pressure_value == 0.0:
        return 0.0
    return float((outward * adj).sum()) * face.pressure_value * area


def boundary_adjoint_sum(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    phi: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
) -> float:
    """Explicit boundary terms for gradient/divergence adjointness (S3.1).

    Sums outward-normal velocity times adjacent cell pressure over
    non-periodic Neumann boundary faces adjacent to fluid cells.
    Homogeneous Dirichlet faces cancel antisymmetrically and contribute
    nothing; inhomogeneous Dirichlet faces add outward-u*g per face.
    Closed fluid-solid faces need no term: divergence already
    carries zero flux there and their gradient is zero.
    """
    _check_velocity_shapes(u, v, w, grid)
    _check_centre_shape(phi, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    total = 0.0
    total += _x_pair(u, phi, fluid, grid.dy * grid.dz, bcs)
    total += _y_pair(v, phi, fluid, grid.dx * grid.dz, bcs)
    total += _z_pair(w, phi, fluid, grid.dx * grid.dy, bcs)
    return total


def _x_pair(
    u: NDArray[np.float64],
    phi: NDArray[np.float64],
    fluid: NDArray[np.bool_],
    area: float,
    bcs: DomainBCs,
) -> float:
    total = 0.0
    if bcs.x_min.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.x_min.pressure_type)
        adj = fluid[:, :, 0]
        total += float(((-u[:, :, 0]) * phi[:, :, 0] * adj).sum()) * area * weight
        total += _dirichlet_face_term(-u[:, :, 0], bcs.x_min, adj, area)
    if bcs.x_max.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.x_max.pressure_type)
        adj = fluid[:, :, -1]
        total += float((u[:, :, -1] * phi[:, :, -1] * adj).sum()) * area * weight
        total += _dirichlet_face_term(u[:, :, -1], bcs.x_max, adj, area)
    return total


def _y_pair(
    v: NDArray[np.float64],
    phi: NDArray[np.float64],
    fluid: NDArray[np.bool_],
    area: float,
    bcs: DomainBCs,
) -> float:
    total = 0.0
    if bcs.y_min.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.y_min.pressure_type)
        adj = fluid[:, 0, :]
        total += float(((-v[:, 0, :]) * phi[:, 0, :] * adj).sum()) * area * weight
        total += _dirichlet_face_term(-v[:, 0, :], bcs.y_min, adj, area)
    if bcs.y_max.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.y_max.pressure_type)
        adj = fluid[:, -1, :]
        total += float((v[:, -1, :] * phi[:, -1, :] * adj).sum()) * area * weight
        total += _dirichlet_face_term(v[:, -1, :], bcs.y_max, adj, area)
    return total


def _z_pair(
    w: NDArray[np.float64],
    phi: NDArray[np.float64],
    fluid: NDArray[np.bool_],
    area: float,
    bcs: DomainBCs,
) -> float:
    total = 0.0
    if bcs.z_min.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.z_min.pressure_type)
        adj = fluid[0, :, :]
        total += float(((-w[0, :, :]) * phi[0, :, :] * adj).sum()) * area * weight
        total += _dirichlet_face_term(-w[0, :, :], bcs.z_min, adj, area)
    if bcs.z_max.pressure_type != "periodic":
        weight = _dirichlet_weight(bcs.z_max.pressure_type)
        adj = fluid[-1, :, :]
        total += float((w[-1, :, :] * phi[-1, :, :] * adj).sum()) * area * weight
        total += _dirichlet_face_term(w[-1, :, :], bcs.z_max, adj, area)
    return total
