"""SYS-OP-06: convection skew-symmetry (SPEC S5.3, gate 1e-11)."""

import numpy as np
import pytest

from cfd_search.solver import convection, divgrad
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid


def _div_free_field(grid: Grid, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exactly divergence-free faces from discrete curl of edge potentials."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    scale = 0.1
    ax = rng.standard_normal((nz + 1, ny + 1, nx)) * scale
    ay = rng.standard_normal((nz + 1, ny, nx + 1)) * scale
    az = rng.standard_normal((nz, ny + 1, nx + 1)) * scale
    ay[:, :, 0] = ay[:, :, -1] = 0.5 * (ay[:, :, 0] + ay[:, :, -1])
    az[:, :, 0] = az[:, :, -1] = 0.5 * (az[:, :, 0] + az[:, :, -1])
    ax[:, 0, :] = ax[:, -1, :] = 0.5 * (ax[:, 0, :] + ax[:, -1, :])
    az[:, 0, :] = az[:, -1, :] = 0.5 * (az[:, 0, :] + az[:, -1, :])
    ax[0, :, :] = ax[-1, :, :] = 0.5 * (ax[0, :, :] + ax[-1, :, :])
    ay[0, :, :] = ay[-1, :, :] = 0.5 * (ay[0, :, :] + ay[-1, :, :])
    u = (az[:, 1:, :] - az[:, :-1, :]) / grid.dy - (ay[1:, :, :] - ay[:-1, :, :]) / grid.dz
    v = (ax[1:, :, :] - ax[:-1, :, :]) / grid.dz - (az[:, :, 1:] - az[:, :, :-1]) / grid.dx
    w = (ay[:, :, 1:] - ay[:, :, :-1]) / grid.dx - (ax[:, 1:, :] - ax[:, :-1, :]) / grid.dy
    return u, v, w


@pytest.mark.parametrize("cells", [(8, 8, 8), (6, 10, 12)])
def test_skew_symmetry(cells: tuple[int, int, int]) -> None:
    # SYS-OP-06 per ADR-006: skew-symmetry in the face inner product.
    # The conservative form provably cannot satisfy it in the
    # cell-centred product (O(1) h-independent defect); energy
    # conservation lives in the face inner product.
    nx, ny, nz = cells
    grid = Grid(nx, ny, nz, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    u, v, w = _div_free_field(grid, 400)
    div = divgrad.divergence(u, v, w, grid)
    assert float(np.abs(div).max()) <= 1e-12
    cu, cv, cw = convection.convection(u, v, w, grid, bcs)
    skew = divgrad.inner_product_faces(u, cu, v, cv, w, cw, grid)
    assert abs(skew) <= 1e-11
