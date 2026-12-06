"""M4 outlet machinery: S15.3 convective update and the flux shift (S5.2).

The convective update extrapolates each outflow plane from begin-of-step
values; the post-correction flux shift restores zero net boundary flux
to 1e-12 with a uniform shift on outlet normal faces (closed solid
faces keep their Tier B/C values and are excluded from the shift).
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

LOG = logging.getLogger(__name__)

FLUX_TOL = 1e-12


def convection_velocity(bcs: DomainBCs) -> float:
    """Freestream convection speed from the single uniform-inflow face."""
    normals = [face.normal_value for _, face in bcs.items() if face.face_type == "uniform_inflow"]
    if len(normals) != 1:
        raise ConfigurationError(
            "convective outflow needs exactly one uniform_inflow face for U_conv"
        )
    return float(normals[0])


def _outflow_planes(bcs: DomainBCs) -> tuple[tuple[str, int, int], ...]:
    """``(name, grid axis, plane index)`` for convective-outflow faces."""
    faces = {"x_min": 2, "x_max": 2, "y_min": 1, "y_max": 1, "z_min": 0, "z_max": 0}
    planes = []
    for name, face in bcs.items():
        if face.face_type != "convective_outflow":
            continue
        axis = faces[name]
        planes.append((name, axis, 0 if name.endswith("_min") else -1))
    return tuple(planes)


def _take(arr: NDArray[np.float64], axis: int, index: int) -> NDArray[np.float64]:
    if axis == 0:
        return arr[index, :, :]
    if axis == 1:
        return arr[:, index, :]
    return arr[:, :, index]


def outlet_update(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    u0: NDArray[np.float64],
    v0: NDArray[np.float64],
    w0: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    dt: float,
) -> None:
    """In-place S15.3 update of outflow planes from begin-of-step fields.

    ``c_out* = c_out^n - (U_conv dt/h)(c_out^n - c_in^n)`` per component,
    with the adjacent interior plane at matching indices.
    """
    planes = _outflow_planes(bcs)
    if not planes:
        return
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    conv = convection_velocity(bcs)
    spacings = {0: grid.dz, 1: grid.dy, 2: grid.dx}
    for _, axis, index in planes:
        rate = conv * dt / spacings[axis]
        inner = 1 if index == 0 else -2
        for arr, arr0 in ((u, u0), (v, v0), (w, w0)):
            if arr.shape != arr0.shape:
                raise ValueError("predictor and begin-of-step shapes differ")
            edge = _take(arr0, axis, index)
            core = _take(arr0, axis, inner)
            _take(arr, axis, index)[:] = edge - rate * (edge - core)


def net_boundary_flux(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
) -> float:
    """Net outward volume flux over non-periodic boundary faces."""
    total = 0.0
    area_yz = grid.dy * grid.dz
    area_xz = grid.dx * grid.dz
    area_xy = grid.dx * grid.dy
    if bcs.x_min.face_type != "periodic":
        total -= float(u[:, :, 0].sum()) * area_yz
    if bcs.x_max.face_type != "periodic":
        total += float(u[:, :, -1].sum()) * area_yz
    if bcs.y_min.face_type != "periodic":
        total -= float(v[:, 0, :].sum()) * area_xz
    if bcs.y_max.face_type != "periodic":
        total += float(v[:, -1, :].sum()) * area_xz
    if bcs.z_min.face_type != "periodic":
        total -= float(w[0, :, :].sum()) * area_xy
    if bcs.z_max.face_type != "periodic":
        total += float(w[-1, :, :].sum()) * area_xy
    return total


def flux_shift(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
    *,
    stage: str,
) -> float:
    """Uniform outlet shift to zero net boundary flux (S5.2 step 4).

    Returns the applied shift (0 when no outlet face exists). Closed
    faces keep Tier B/C values; the shift covers open outlet faces only.
    ``stage`` labels the call site (predictor/correction/init) in logs.
    """
    outlets = [
        (name, face)
        for name, face in bcs.items()
        if face.face_type in ("convective_outflow", "pressure_outlet")
    ]
    if not outlets:
        return 0.0
    closed_u = maskmod.face_solid_u(mask, grid)
    closed_v = maskmod.face_solid_v(mask, grid)
    closed_w = maskmod.face_solid_w(mask, grid)
    total = net_boundary_flux(u, v, w, grid, bcs)
    area = 0.0
    area_yz = grid.dy * grid.dz
    area_xz = grid.dx * grid.dz
    area_xy = grid.dx * grid.dy
    for name, _ in outlets:
        if name == "x_min":
            area += float((~closed_u[:, :, 0]).sum()) * area_yz
        elif name == "x_max":
            area += float((~closed_u[:, :, -1]).sum()) * area_yz
        elif name == "y_min":
            area += float((~closed_v[:, 0, :]).sum()) * area_xz
        elif name == "y_max":
            area += float((~closed_v[:, -1, :]).sum()) * area_xz
        elif name == "z_min":
            area += float((~closed_w[0, :, :]).sum()) * area_xy
        else:
            area += float((~closed_w[-1, :, :]).sum()) * area_xy
    if area == 0.0:
        raise ConfigurationError("outlet flux shift with no open outlet face")
    shift = total / area
    for name, _ in outlets:
        if name == "x_min":
            plane = u[:, :, 0]
            plane[~closed_u[:, :, 0]] += shift
        elif name == "x_max":
            plane = u[:, :, -1]
            plane[~closed_u[:, :, -1]] -= shift
        elif name == "y_min":
            plane = v[:, 0, :]
            plane[~closed_v[:, 0, :]] += shift
        elif name == "y_max":
            plane = v[:, -1, :]
            plane[~closed_v[:, -1, :]] -= shift
        elif name == "z_min":
            plane = w[0, :, :]
            plane[~closed_w[0, :, :]] += shift
        else:
            plane = w[-1, :, :]
            plane[~closed_w[-1, :, :]] -= shift
    residual = net_boundary_flux(u, v, w, grid, bcs)
    LOG.info("outlet_flux_shift stage=%s shift=%s residual=%s", stage, shift, residual)
    if abs(residual) > FLUX_TOL:
        LOG.warning("outlet flux residual %s exceeds %s", residual, FLUX_TOL)
    return shift
