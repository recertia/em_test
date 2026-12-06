"""Hard-gate invariant checkers (SPEC S6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver import divgrad
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

DIV_NORM_GATE = 1e-6
FACE_GATE = 1e-12
KE_FACTOR = 1.5


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    value: float


def divergence_norms(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    mask: SolidInput,
    *,
    u_ref: float,
    l_ref: float,
) -> tuple[float, float]:
    """Absolute and normalized discrete divergence over fluid cells."""
    if u_ref <= 0.0:
        raise ValueError("u_ref must be positive")
    div = divgrad.divergence(u, v, w, grid, mask=mask)
    fluid = ~maskmod.as_solid(mask, grid)
    absolute = float(np.abs(div[fluid]).max()) if bool(fluid.any()) else 0.0
    return absolute, absolute * l_ref / u_ref


def check_divergence(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    u_ref: float,
    l_ref: float,
    mask: SolidInput = None,
) -> CheckResult:
    """Normalized-divergence hard gate (div_norm < 1e-6)."""
    _, norm = divergence_norms(u, v, w, grid, mask, u_ref=u_ref, l_ref=l_ref)
    return CheckResult(norm < DIV_NORM_GATE, norm)


def specific_ke(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    mask: SolidInput = None,
) -> float:
    """Mean specific kinetic energy over fluid cells (S6.1)."""
    uc, vc, wc = divgrad.to_cell_centres(u, v, w, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    count = int(fluid.sum())
    if count == 0:
        raise ConfigurationError("no fluid cells for KE")
    ke = 0.5 * (uc * uc + vc * vc + wc * wc)
    return float(ke[fluid].sum() / count)


def resolve_u_ref(characteristic: float, rms_initial: float, nu: float, l_ref: float) -> float:
    """Frozen U_ref fallback chain (S6.1); rejects the empty branch."""
    if characteristic > 0.0:
        return characteristic
    if rms_initial > 0.0:
        return rms_initial
    if nu > 0.0:
        return nu / l_ref
    raise ConfigurationError("U_ref unavailable: no velocity scale")


def resolve_ke_bound(configured: float, u_force: float, initial_ke: float) -> float:
    """Frozen KE_bound first-applicable rule (S6.1)."""
    if configured > 0.0:
        return configured
    if u_force > 0.0:
        return 0.5 * u_force * u_force
    if initial_ke > 0.0:
        return initial_ke
    raise ConfigurationError("KE_bound unavailable: declare a forcing velocity")


def check_ke(ke: float, ke_bound: float) -> CheckResult:
    """Kinetic-energy blow-up gate (abort above 1.5 * KE_bound)."""
    return CheckResult(ke <= KE_FACTOR * ke_bound, ke)


def check_finite(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> CheckResult:
    """NaN/Inf gate: zero non-finite values permitted."""
    count = 0
    for arr in (u, v, w, phi):
        count += int(np.count_nonzero(~np.isfinite(arr)))
    return CheckResult(count == 0, float(count))


IbMasks = tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]


def check_boundary_faces(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
    ib: IbMasks | None = None,
) -> CheckResult:
    """Prescribed-face gate (< 1e-12): stored normal faces plus solids.

    Normal planes compare stored faces directly. Tangential planes
    carry no hard gate (ADR-007: SYS-INV-06 removed as unimplementable;
    Annex E reconstruction is operator machinery verified by SYS-OP-07).
    Outflow and outlet faces carry no prescribed value and are skipped.
    Closed faces follow the solid rule (zero), except Tier C IB faces,
    which carry reconstructed values by design and are skipped.
    """
    _check_shapes(u, v, w, grid)
    closed_u = maskmod.face_solid_u(mask, grid)
    closed_v = maskmod.face_solid_v(mask, grid)
    closed_w = maskmod.face_solid_w(mask, grid)
    worst = 0.0
    worst = max(worst, _component_faces(u, bcs, closed_u, "u"))
    worst = max(worst, _component_faces(v, bcs, closed_v, "v"))
    worst = max(worst, _component_faces(w, bcs, closed_w, "w"))
    skips: IbMasks = (
        (np.zeros_like(closed_u), np.zeros_like(closed_v), np.zeros_like(closed_w))
        if ib is None
        else ib
    )
    for arr, closed, skip in (
        (u, closed_u, skips[0]),
        (v, closed_v, skips[1]),
        (w, closed_w, skips[2]),
    ):
        if skip.shape != closed.shape:
            raise ValueError("IB mask shape does not match the face grid")
        check = closed & ~skip
        if bool(check.any()):
            worst = max(worst, float(np.abs(arr[check]).max()))
    return CheckResult(worst < FACE_GATE, worst)


def _check_shapes(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> None:
    if u.shape != grid.shape_u or v.shape != grid.shape_v or w.shape != grid.shape_w:
        raise ValueError("velocity array shapes do not match the grid")


def _component_faces(
    a: NDArray[np.float64],
    bcs: DomainBCs,
    closed: NDArray[np.bool_],
    component: str,
) -> float:
    seam_axis = {"u": 2, "v": 1, "w": 0}[component]
    seam_faces = {
        "u": (bcs.x_min, bcs.x_max),
        "v": (bcs.y_min, bcs.y_max),
        "w": (bcs.z_min, bcs.z_max),
    }[component]
    return _plane_diff(a, closed, seam_axis, seam_faces[0], seam_faces[1])


def _take(a: NDArray[np.float64], axis: int, index: int) -> NDArray[np.float64]:
    if axis == 0:
        return a[index, :, :]
    if axis == 1:
        return a[:, index, :]
    return a[:, :, index]


def _plane_diff(
    a: NDArray[np.float64],
    closed: NDArray[np.bool_],
    axis: int,
    lo: FaceBC,
    hi: FaceBC,
) -> float:
    worst = 0.0
    for face, index in ((lo, 0), (hi, -1)):
        if face.face_type == "periodic":
            continue
        if face.face_type in ("convective_outflow", "pressure_outlet"):
            continue
        skip = _take_bool(closed, axis, index)
        diff = _take(a, axis, index) - _expected_normal(face)
        masked = np.where(skip, 0.0, np.abs(diff))
        worst = max(worst, float(masked.max()))
    return worst


def _take_bool(a: NDArray[np.bool_], axis: int, index: int) -> NDArray[np.bool_]:
    if axis == 0:
        return a[index, :, :]
    if axis == 1:
        return a[:, index, :]
    return a[:, :, index]


def _expected_normal(face: FaceBC) -> float:
    if face.face_type in ("prescribed_velocity", "uniform_inflow"):
        return face.normal_value
    return 0.0
