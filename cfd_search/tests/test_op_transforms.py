"""SYS-OP-02/05: Annex A transforms and eigenvalues (gate 1e-11).

Direct transforms exist for periodic (FFT) and Neumann-Neumann (DCT)
axes only. Dirichlet-involving axes are PCG-only; their frozen
eigenvalue formulas are verified against the assembled operator.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from cfd_search.solver import laplacian, transforms
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

N = 8
H = 1.0 / N
TOL = 1e-11

DIRECT_PAIRS = {
    "fft": ("periodic", "periodic"),
    "dct": ("neumann", "neumann"),
}
ALL_PAIRS = {
    **DIRECT_PAIRS,
    "dst": ("dirichlet", "dirichlet"),
    "dst_nd": ("neumann", "dirichlet"),
    "dst_dn": ("dirichlet", "neumann"),
}


def _tridiag_1d(n: int, lo: str, hi: str) -> NDArray[np.float64]:
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        mat[i, i] = -2.0
        if i > 0:
            mat[i, i - 1] = 1.0
        if i < n - 1:
            mat[i, i + 1] = 1.0
    if lo == "periodic":
        mat[0, -1] = 1.0
        mat[-1, 0] = 1.0
    else:
        # Neumann reflects (diagonal -1); true-ghost Dirichlet (face
        # value from ghost p_g=-p_i) tightens to -3.
        if lo == "neumann":
            mat[0, 0] = -1.0
        else:
            mat[0, 0] = -3.0
        if hi == "neumann":
            mat[-1, -1] = -1.0
        else:
            mat[-1, -1] = -3.0
    return mat / H**2


def test_axis_transform_keys() -> None:
    for key, (lo, hi) in DIRECT_PAIRS.items():
        assert transforms.axis_transform_key(lo, hi) == key
    for lo, hi in (
        ("dirichlet", "dirichlet"),
        ("neumann", "dirichlet"),
        ("dirichlet", "neumann"),
    ):
        with pytest.raises(ConfigurationError):
            transforms.axis_transform_key(lo, hi)
    with pytest.raises(ConfigurationError):
        transforms.axis_transform_key("periodic", "neumann")


@pytest.mark.parametrize("key", sorted(ALL_PAIRS))
def test_axis_eigenvalues_match_assembly(key: str) -> None:
    lo, hi = ALL_PAIRS[key]
    mat = _tridiag_1d(N, lo, hi)
    got = np.linalg.eigvalsh(mat)
    expected = np.sort(transforms.axis_eigenvalues(N, H, lo, hi))
    assert float(np.abs(got - expected).max()) <= TOL


@pytest.mark.parametrize("key", sorted(DIRECT_PAIRS))
def test_axis_eigenvectors_match_assembly(key: str) -> None:
    lo, hi = DIRECT_PAIRS[key]
    mat = _tridiag_1d(N, lo, hi)
    eigenvalues = transforms.axis_eigenvalues(N, H, lo, hi)
    for m in range(N):
        unit = np.zeros(N, dtype=np.float64)
        unit[m] = 1.0
        vec = transforms.inverse_axis(unit, key, 0)
        residual = mat @ vec - eigenvalues[m] * vec
        assert float(np.abs(residual).max()) <= TOL


@pytest.mark.parametrize("key", sorted(DIRECT_PAIRS))
def test_axis_round_trip(key: str) -> None:
    rng = np.random.default_rng(200)
    x = rng.standard_normal((4, 5, N))
    there = transforms.forward_axis(x, key, 2)
    back = transforms.inverse_axis(there, key, 2)
    assert float(np.abs(np.real(back) - x).max()) <= 1e-13
    assert float(np.abs(np.imag(back)).max()) <= 1e-13


def test_no_direct_transform_for_dirichlet_axes() -> None:
    rng = np.random.default_rng(201)
    x = rng.standard_normal((4, 5, N))
    for key in ("dst", "dst_nd", "dst_dn"):
        with pytest.raises(ConfigurationError):
            transforms.forward_axis(x, key, 2)
        with pytest.raises(ConfigurationError):
            transforms.inverse_axis(x, key, 2)


def _box_3d(lo: str, hi: str) -> tuple[Grid, DomainBCs]:
    grid = Grid(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    if lo == "periodic":
        return grid, DomainBCs.periodic_box()
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    face = {"neumann": wall, "dirichlet": outlet}
    bcs = DomainBCs(
        x_min=face[lo],
        x_max=face[hi],
        y_min=wall,
        y_max=wall,
        z_min=wall,
        z_max=wall,
    )
    bcs.validate(grid)
    return grid, bcs


@pytest.mark.parametrize(
    "pair",
    [
        ("periodic", "periodic"),
        ("neumann", "neumann"),
        ("dirichlet", "dirichlet"),
        ("neumann", "dirichlet"),
    ],
)
def test_3d_eigenvalues_match_transform_reference(pair: tuple[str, str]) -> None:
    grid, bcs = _box_3d(*pair)
    dense = laplacian.LaplacianOp(grid, bcs).to_csr().toarray()
    got = np.linalg.eigvalsh(dense)
    expected = np.sort(transforms.eigenvalues_3d(grid, bcs).ravel())
    assert float(np.abs(got - expected).max()) <= TOL
