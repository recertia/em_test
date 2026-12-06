"""Separable eigen-decompositions of the seven-point Laplacian (Annex A)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft

from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

RealOrComplex = NDArray[np.float64] | NDArray[np.complex128]


def axis_transform_key(lo: str, hi: str) -> str:
    """Direct-transform key for one axis pair (FFT/DCT only)."""
    pair = (lo, hi)
    if pair == ("periodic", "periodic"):
        return "fft"
    if pair == ("neumann", "neumann"):
        return "dct"
    if "dirichlet" in pair:
        raise ConfigurationError(f"axis pair {(lo, hi)} is PCG-only (Annex A)")
    raise ConfigurationError(f"axis pair {(lo, hi)} is not separable (Annex A)")


def axis_eigenvalues(n: int, h: float, lo: str, hi: str) -> NDArray[np.float64]:
    """Frozen per-axis eigenvalues from the Annex A table."""
    pair = (lo, hi)
    m = np.arange(n, dtype=np.float64)
    if pair == ("periodic", "periodic"):
        lam = -(2.0 - 2.0 * np.cos(2.0 * np.pi * m / n))
    elif pair == ("neumann", "neumann"):
        lam = -(2.0 - 2.0 * np.cos(np.pi * m / n))
    elif pair == ("dirichlet", "dirichlet"):
        lam = -(2.0 - 2.0 * np.cos(np.pi * (m + 1.0) / n))
    elif pair in (("neumann", "dirichlet"), ("dirichlet", "neumann")):
        lam = -(2.0 - 2.0 * np.cos(np.pi * (2.0 * m + 1.0) / (2.0 * n)))
    else:
        raise ConfigurationError(f"axis pair {(lo, hi)} is not separable (Annex A)")
    return lam / h**2


def _apply_real_key(
    a: NDArray[np.float64], key: str, axis: int, *, forward: bool
) -> NDArray[np.float64]:
    if key != "dct":
        raise ValueError(f"unknown transform key {key!r}")
    number = 2 if forward else 3
    out: NDArray[np.float64] = sp_fft.dct(a, type=number, axis=axis, norm="ortho")
    return out


def _apply_key(a: RealOrComplex, key: str, axis: int, *, forward: bool) -> RealOrComplex:
    if key in ("dst", "dst_nd", "dst_dn"):
        raise ConfigurationError("Annex A: Dirichlet axes are PCG-only, no direct transform")
    if key == "fft":
        out: NDArray[np.complex128] = (
            sp_fft.fft(a, axis=axis, norm="ortho")
            if forward
            else sp_fft.ifft(a, axis=axis, norm="ortho")
        )
        return out
    if np.iscomplexobj(a):
        re = _apply_real_key(
            np.ascontiguousarray(np.real(a), dtype=np.float64),
            key,
            axis,
            forward=forward,
        )
        im = _apply_real_key(
            np.ascontiguousarray(np.imag(a), dtype=np.float64),
            key,
            axis,
            forward=forward,
        )
        return re + 1j * im
    return _apply_real_key(np.ascontiguousarray(a, dtype=np.float64), key, axis, forward=forward)


def forward_axis(a: RealOrComplex, key: str, axis: int) -> RealOrComplex:
    """Forward transform along one array axis (Annex A pairing)."""
    return _apply_key(a, key, axis, forward=True)


def inverse_axis(a: RealOrComplex, key: str, axis: int) -> RealOrComplex:
    """Inverse transform along one array axis (Annex A pairing)."""
    return _apply_key(a, key, axis, forward=False)


def _axis_keys(bcs: DomainBCs) -> tuple[str, str, str]:
    """Transform keys in array-axis order (z, y, x)."""
    return (
        axis_transform_key(*bcs.axis_pressure_pair(2)),
        axis_transform_key(*bcs.axis_pressure_pair(1)),
        axis_transform_key(*bcs.axis_pressure_pair(0)),
    )


def forward_transform(a: NDArray[np.float64], grid: Grid, bcs: DomainBCs) -> RealOrComplex:
    """Per-axis forward transforms of a cell-centre field."""
    if a.shape != grid.shape_c:
        raise ValueError("field shape does not match the grid")
    out: RealOrComplex = np.ascontiguousarray(a, dtype=np.float64)
    for axis, key in enumerate(_axis_keys(bcs)):
        out = forward_axis(out, key, axis)
    return out


def inverse_transform(a: RealOrComplex, grid: Grid, bcs: DomainBCs) -> RealOrComplex:
    """Per-axis inverse transforms of a coefficient field."""
    if a.shape != grid.shape_c:
        raise ValueError("field shape does not match the grid")
    out: RealOrComplex = a
    for axis, key in enumerate(_axis_keys(bcs)):
        out = inverse_axis(out, key, axis)
    return out


def eigenvalues_3d(grid: Grid, bcs: DomainBCs) -> NDArray[np.float64]:
    """Summed per-axis eigenvalues on the cell-centre grid."""
    ex = axis_eigenvalues(grid.nx, grid.dx, *bcs.axis_pressure_pair(0))
    ey = axis_eigenvalues(grid.ny, grid.dy, *bcs.axis_pressure_pair(1))
    ez = axis_eigenvalues(grid.nz, grid.dz, *bcs.axis_pressure_pair(2))
    return ez[:, None, None] + ey[None, :, None] + ex[None, None, :]
