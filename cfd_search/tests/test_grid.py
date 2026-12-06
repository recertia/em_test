"""Grid shapes and spacing conventions (SPEC-CFD-2.5 S3.1)."""

import numpy as np
import pytest

from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid


def test_shapes_and_spacing() -> None:
    grid = Grid(nx=4, ny=6, nz=5, x0=0.0, x1=2.0, y0=-1.0, y1=1.0, z0=0.0, z1=1.0)
    assert grid.shape_c == (5, 6, 4)
    assert grid.shape_u == (5, 6, 5)
    assert grid.shape_v == (5, 7, 4)
    assert grid.shape_w == (6, 6, 4)
    assert grid.dx == pytest.approx(0.5)
    assert grid.dy == pytest.approx(2.0 / 6.0)
    assert grid.dz == pytest.approx(0.2)
    assert grid.dV == pytest.approx(0.5 * (2.0 / 6.0) * 0.2)
    np.testing.assert_allclose(grid.x_centres, 0.25 + 0.5 * np.arange(4))
    np.testing.assert_allclose(grid.x_faces, 0.5 * np.arange(5))
    assert grid.x_centres.dtype == np.float64
    assert grid.shape_c == (grid.nz, grid.ny, grid.nx)


def test_invalid_grid_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Grid(nx=0, ny=4, nz=4, x0=0.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0)
    with pytest.raises(ConfigurationError):
        Grid(nx=4, ny=4, nz=4, x0=1.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0)
