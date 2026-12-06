"""Cartesian MAC grid geometry (SPEC-CFD-2.5 S3.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfd_search.solver.exceptions import ConfigurationError


@dataclass(frozen=True)
class Grid:
    """Uniform Cartesian grid with MAC staggering.

    Spacing is uniform on each axis; ``dx``, ``dy``, ``dz`` may differ from
    each other. Arrays use NumPy C-order ``(z, y, x)`` with indices
    ``(k, j, i)``. No ghost cells are stored.
    """

    nx: int
    ny: int
    nz: int
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float

    def __post_init__(self) -> None:
        for name in ("nx", "ny", "nz"):
            if getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be >= 1")
        for lo, hi, axis in (
            (self.x0, self.x1, "x"),
            (self.y0, self.y1, "y"),
            (self.z0, self.z1, "z"),
        ):
            if not hi > lo:
                raise ConfigurationError(f"{axis}1 must exceed {axis}0")

    @property
    def dx(self) -> float:
        return (self.x1 - self.x0) / self.nx

    @property
    def dy(self) -> float:
        return (self.y1 - self.y0) / self.ny

    @property
    def dz(self) -> float:
        return (self.z1 - self.z0) / self.nz

    @property
    def Lx(self) -> float:
        return self.x1 - self.x0

    @property
    def Ly(self) -> float:
        return self.y1 - self.y0

    @property
    def Lz(self) -> float:
        return self.z1 - self.z0

    @property
    def dV(self) -> float:
        return self.dx * self.dy * self.dz

    @property
    def shape_c(self) -> tuple[int, int, int]:
        return (self.nz, self.ny, self.nx)

    @property
    def shape_u(self) -> tuple[int, int, int]:
        return (self.nz, self.ny, self.nx + 1)

    @property
    def shape_v(self) -> tuple[int, int, int]:
        return (self.nz, self.ny + 1, self.nx)

    @property
    def shape_w(self) -> tuple[int, int, int]:
        return (self.nz + 1, self.ny, self.nx)

    @property
    def x_centres(self) -> NDArray[np.float64]:
        return self.x0 + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx

    @property
    def y_centres(self) -> NDArray[np.float64]:
        return self.y0 + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy

    @property
    def z_centres(self) -> NDArray[np.float64]:
        return self.z0 + (np.arange(self.nz, dtype=np.float64) + 0.5) * self.dz

    @property
    def x_faces(self) -> NDArray[np.float64]:
        return self.x0 + np.arange(self.nx + 1, dtype=np.float64) * self.dx

    @property
    def y_faces(self) -> NDArray[np.float64]:
        return self.y0 + np.arange(self.ny + 1, dtype=np.float64) * self.dy

    @property
    def z_faces(self) -> NDArray[np.float64]:
        return self.z0 + np.arange(self.nz + 1, dtype=np.float64) * self.dz
