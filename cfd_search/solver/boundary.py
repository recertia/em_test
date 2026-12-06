"""Per-face boundary conditions (SPEC-CFD-2.5 S3.2, Annex E)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

_FACE_TYPES = frozenset(
    {
        "periodic",
        "no_slip",
        "moving_wall",
        "prescribed_velocity",
        "slip",
        "uniform_inflow",
        "convective_outflow",
        "pressure_outlet",
    }
)
_PRESSURE_TYPES = frozenset({"periodic", "neumann", "dirichlet"})
_PRESSURE_FOR_FACE = {
    "periodic": "periodic",
    "no_slip": "neumann",
    "moving_wall": "neumann",
    "prescribed_velocity": "neumann",
    "slip": "neumann",
    "uniform_inflow": "neumann",
    "convective_outflow": "neumann",
    "pressure_outlet": "dirichlet",
}
# M4 outlet faces carry no prescribed normal value: convective outflow is set
# by the S15.3 update and pressure-outlet normals are solved, so enforcement
# (and the S6 face gate) skips them; the flux shift constrains them instead.
SKIPPED_NORMAL_FACE_TYPES = frozenset({"convective_outflow", "pressure_outlet"})
_FLUX_TOL = 1e-12


@dataclass(frozen=True)
class FaceBC:
    """One face entry: type, normal/tangential values, pressure type/value.

    ``tangential_values`` holds ``(t1, t2)`` where the components depend on
    the face axis: x-faces ``(y, z)``, y-faces ``(x, z)``, z-faces ``(x, y)``.
    ``pressure_value`` carries M4 pressure-outlet data; M0 is homogeneous.
    """

    face_type: str
    normal_value: float = 0.0
    tangential_values: tuple[float, float] = (0.0, 0.0)
    pressure_type: str = "neumann"
    pressure_value: float = 0.0

    def __post_init__(self) -> None:
        if self.face_type not in _FACE_TYPES:
            raise ConfigurationError(f"unknown face type {self.face_type!r}")
        if self.pressure_type not in _PRESSURE_TYPES:
            raise ConfigurationError(f"unknown pressure type {self.pressure_type!r}")
        values = tuple(self.tangential_values)
        if len(values) != 2:
            raise ConfigurationError("tangential_values must hold exactly two values")
        object.__setattr__(self, "tangential_values", values)


@dataclass(frozen=True)
class DomainBCs:
    """Per-face map for the six domain faces."""

    x_min: FaceBC
    x_max: FaceBC
    y_min: FaceBC
    y_max: FaceBC
    z_min: FaceBC
    z_max: FaceBC

    @classmethod
    def periodic_box(cls) -> DomainBCs:
        face = FaceBC(face_type="periodic", pressure_type="periodic")
        return cls(x_min=face, x_max=face, y_min=face, y_max=face, z_min=face, z_max=face)

    @classmethod
    def enclosed_box(cls, lid_velocity: float = 0.0) -> DomainBCs:
        wall = FaceBC(face_type="no_slip", pressure_type="neumann")
        top: FaceBC = wall
        if lid_velocity != 0.0:
            top = FaceBC(
                face_type="moving_wall",
                tangential_values=(lid_velocity, 0.0),
                pressure_type="neumann",
            )
        return cls(x_min=wall, x_max=wall, y_min=wall, y_max=top, z_min=wall, z_max=wall)

    def items(self) -> tuple[tuple[str, FaceBC], ...]:
        return (
            ("x_min", self.x_min),
            ("x_max", self.x_max),
            ("y_min", self.y_min),
            ("y_max", self.y_max),
            ("z_min", self.z_min),
            ("z_max", self.z_max),
        )

    def axis_pressure_pair(self, axis: int) -> tuple[str, str]:
        """Pressure types ``(lo, hi)`` on axis 0=x, 1=y, 2=z."""
        if axis == 0:
            return (self.x_min.pressure_type, self.x_max.pressure_type)
        if axis == 1:
            return (self.y_min.pressure_type, self.y_max.pressure_type)
        if axis == 2:
            return (self.z_min.pressure_type, self.z_max.pressure_type)
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    def prescribed_net_flux(self, grid: Grid) -> float:
        """Discrete net outward flux over prescribed-normal faces."""
        areas = {
            "x_min": grid.dy * grid.dz,
            "x_max": grid.dy * grid.dz,
            "y_min": grid.dx * grid.dz,
            "y_max": grid.dx * grid.dz,
            "z_min": grid.dx * grid.dy,
            "z_max": grid.dx * grid.dy,
        }
        total = 0.0
        for name, face in self.items():
            if face.face_type not in FIXED_NORMAL_FACE_TYPES:
                continue
            sign = -1.0 if name.endswith("_min") else 1.0
            total += sign * _normal_value(face) * areas[name]
        return total

    def validate(self, grid: Grid) -> None:
        """Reject inconsistent or unsupported combinations explicitly."""
        pairs = (
            (self.x_min, self.x_max, "x"),
            (self.y_min, self.y_max, "y"),
            (self.z_min, self.z_max, "z"),
        )
        for lo, hi, axis in pairs:
            if (lo.face_type == "periodic") != (hi.face_type == "periodic"):
                raise ConfigurationError(
                    f"periodic {axis} axis needs periodic conditions on both faces"
                )
        for name, face in self.items():
            expected = _PRESSURE_FOR_FACE[face.face_type]
            if face.pressure_type != expected:
                raise ConfigurationError(
                    f"{name}: {face.face_type} requires {expected} pressure, "
                    f"got {face.pressure_type}"
                )
            if face.pressure_value != 0.0 and face.face_type != "pressure_outlet":
                raise ConfigurationError(
                    f"{name}: nonzero pressure_value is pressure-outlet data only"
                )
            if face.face_type == "uniform_inflow" and tuple(face.tangential_values) != (
                0.0,
                0.0,
            ):
                raise ConfigurationError(f"{name}: inflow tangential values are unprescribed in M0")
        inflow = any(
            face.face_type == "uniform_inflow" and face.normal_value != 0.0
            for _, face in self.items()
        )
        if inflow:
            has_outflow = any(face.face_type == "convective_outflow" for _, face in self.items())
            has_outlet = any(face.face_type == "pressure_outlet" for _, face in self.items())
            if not (has_outflow or has_outlet):
                raise ConfigurationError("inflow without outflow")
            if not has_outflow and abs(self.prescribed_net_flux(grid)) > _FLUX_TOL:
                raise ConfigurationError("net prescribed normal flux is not zero to 1e-12")


FIXED_NORMAL_FACE_TYPES = frozenset(
    {"no_slip", "moving_wall", "prescribed_velocity", "slip", "uniform_inflow"}
)


def _normal_value(face: FaceBC) -> float:
    if face.face_type in ("prescribed_velocity", "uniform_inflow"):
        return face.normal_value
    return 0.0


_TANGENT_INDEX = {"u": (0, 0, 0), "v": (1, 0, 0), "w": (0, 1, 1)}


def tangent_index(component: str, face_axis: int) -> int:
    """Tangential slot of a velocity component on a face axis.

    Array axis 0=z, 1=y, 2=x. x-faces hold ``(y, z)``, y-faces hold
    ``(x, z)``, z-faces hold ``(x, y)``.
    """
    return _TANGENT_INDEX[component][face_axis]


def tangential_wall_value(face: FaceBC, tangent: int) -> float:
    """Prescribed tangential wall value ``U_b`` (Annex E Dirichlet)."""
    if face.face_type in ("moving_wall", "prescribed_velocity"):
        return face.tangential_values[tangent]
    return 0.0


def ghost_value(c0: float, face: FaceBC, tangent: int, h: float) -> float:
    """Annex E ghost value adjacent to stored interior value ``c0``.

    Dirichlet wall ``U_b``: ``c_g = 2U_b - c0``. Homogeneous Neumann
    (slip): ``c_g = c0``.
    """
    if tangent not in (0, 1):
        raise ValueError(f"tangent index must be 0 or 1, got {tangent}")
    if face.face_type == "no_slip":
        return -c0
    if face.face_type in ("moving_wall", "prescribed_velocity"):
        return 2.0 * face.tangential_values[tangent] - c0
    if face.face_type == "slip":
        return c0
    raise ConfigurationError(f"ghost reconstruction unavailable for {face.face_type}")


def reconstructed_wall_value(c0: float, face: FaceBC, tangent: int, h: float) -> float:
    """Annex E wall value ``(c_g + c0) / 2``."""
    return 0.5 * (ghost_value(c0, face, tangent, h) + c0)


def tangential_second_derivative(
    c0: float, c1: float, face: FaceBC, tangent: int, h: float
) -> float:
    """Annex E ``d2c/da2`` at ``c0`` using the ghost value."""
    ghost = ghost_value(c0, face, tangent, h)
    return (c1 - 2.0 * c0 + ghost) / h**2


def _check_shapes(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
) -> None:
    if u.shape != grid.shape_u or v.shape != grid.shape_v or w.shape != grid.shape_w:
        raise ValueError("velocity array shapes do not match the grid")


def enforce_face_velocities(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
) -> None:
    """Set domain boundary faces in place.

    Annex E: normal planes are stored faces, set directly; tangential
    planes hold interior values and are left untouched. Periodic seams
    are averaged. M4 outlet faces (convective outflow, pressure outlet)
    are exempt: the S15.3 update and the projection set them instead.
    """
    _check_shapes(u, v, w, grid)
    _enforce_component(u, bcs, component="u")
    _enforce_component(v, bcs, component="v")
    _enforce_component(w, bcs, component="w")


def _enforce_component(a: NDArray[np.float64], bcs: DomainBCs, *, component: str) -> None:
    seam_axis = {"u": 2, "v": 1, "w": 0}[component]
    seam_faces = {
        "u": (bcs.x_min, bcs.x_max),
        "v": (bcs.y_min, bcs.y_max),
        "w": (bcs.z_min, bcs.z_max),
    }[component]
    _apply_normal(a, seam_axis, seam_faces[0], seam_faces[1])
    if seam_faces[0].face_type == "periodic":
        _average_seam(a, seam_axis)


def _apply_normal(a: NDArray[np.float64], axis: int, lo: FaceBC, hi: FaceBC) -> None:
    for face, index in ((lo, 0), (hi, -1)):
        if face.face_type == "periodic" or face.face_type in SKIPPED_NORMAL_FACE_TYPES:
            continue
        _write_plane(a, axis, index, _normal_value(face))


def _write_plane(a: NDArray[np.float64], axis: int, index: int, value: float) -> None:
    if axis == 0:
        a[index, :, :] = value
    elif axis == 1:
        a[:, index, :] = value
    else:
        a[:, :, index] = value


def _average_seam(a: NDArray[np.float64], axis: int) -> None:
    if axis == 0:
        mean = 0.5 * (a[0, :, :] + a[-1, :, :])
        a[0, :, :] = mean
        a[-1, :, :] = mean
    elif axis == 1:
        mean = 0.5 * (a[:, 0, :] + a[:, -1, :])
        a[:, 0, :] = mean
        a[:, -1, :] = mean
    else:
        mean = 0.5 * (a[:, :, 0] + a[:, :, -1])
        a[:, :, 0] = mean
        a[:, :, -1] = mean
