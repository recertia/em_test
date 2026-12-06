"""SYS-GEOM-06: Tier C ghost reconstruction recovers linear fields."""

import numpy as np
import pytest

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry import tierc
from cfd_search.solver import divgrad
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid


def _plane_grid(n: int = 10) -> tuple[Grid, sdfmod.Resolved]:
    grid = Grid(n, n, n, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf(
        {"node": "plane", "point": [0.35, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}, {}
    )
    return grid, node


def _centres(grid: Grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zc, yc, xc = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    return xc, yc, zc


def test_linear_field_recovered_at_full_stencil_ghosts() -> None:
    grid, node = _plane_grid()
    xc, _, _ = _centres(grid)
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    assert ghost.count > 0
    uc = xc - 0.35
    vc = np.zeros(grid.shape_c)
    wc = np.zeros(grid.shape_c)
    gu, gv, gw = tierc.reconstruct_velocity(uc, vc, wc, ghost)
    full = ghost.dropped == 0
    assert bool(full.any())
    rows = np.flatnonzero(full)
    for row in rows:
        lin = ghost.flat[row]
        k, j, i = np.unravel_index(int(lin), grid.shape_c)
        assert gu[k, j, i] == pytest.approx(float(xc[k, j, i]) - 0.35, abs=1e-12)
        assert gv[k, j, i] == pytest.approx(0.0, abs=1e-12)
        assert gw[k, j, i] == pytest.approx(0.0, abs=1e-12)


def test_linear_field_bounded_at_dropped_ghosts() -> None:
    grid, node = _plane_grid()
    xc, _, _ = _centres(grid)
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    uc = xc - 0.35
    gu, _, _ = tierc.reconstruct_velocity(uc, np.zeros_like(uc), np.zeros_like(uc), ghost)
    err = np.abs(gu[ghost.ghosts] - (xc[ghost.ghosts] - 0.35))
    assert float(err.max()) <= 2.0 * grid.dx


def test_ib_faces_match_linear_profile() -> None:
    grid, node = _plane_grid()
    xc, yc, zc = _centres(grid)
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    uc = xc - 0.35
    (ibu, _, _), (mu, _, _) = tierc.ib_faces(uc, np.zeros_like(uc), np.zeros_like(uc), ghost)
    assert bool(mu.any())
    zu, yu, xu = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_faces, indexing="ij")
    analytic = xu - 0.35
    err = np.abs(ibu[mu] - analytic[mu])
    assert float(err.max()) <= 2.0 * grid.dx


def test_wall_point_and_image_geometry() -> None:
    grid, node = _plane_grid()
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    assert np.allclose(ghost.normals[:, 0], 1.0)
    assert np.allclose(ghost.normals[:, 1:], 0.0)
    assert np.allclose(ghost.boundary[:, 0], 0.35, atol=1e-12)
    mid = 0.5 * (ghost.image + _ghost_centres(grid, ghost))
    assert np.allclose(mid[:, 0], 0.35, atol=1e-12)


def _ghost_centres(grid: Grid, ghost: tierc.GhostField) -> np.ndarray:
    xc, yc, zc = _centres(grid)
    pts = np.stack([xc.ravel(), yc.ravel(), zc.ravel()], axis=1)
    return pts[ghost.flat]


def test_curved_wall_linear_field_bounded() -> None:
    grid = Grid(12, 12, 12, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf({"node": "sphere", "center": [0.5, 0.5, 0.5], "radius": 0.25}, {})
    xc, yc, zc = _centres(grid)
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    assert ghost.count > 0
    uc = 2.0 * xc - 1.0
    gu, _, _ = tierc.reconstruct_velocity(uc, np.zeros_like(uc), np.zeros_like(uc), ghost)
    image_analytic = 2.0 * ghost.image[:, 0] - 1.0
    got = gu.ravel()[ghost.flat]
    assert np.allclose(got, -image_analytic, atol=2.0 * grid.dx * 2.0)


def test_image_outside_domain_raises() -> None:
    grid = Grid(16, 16, 16, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf(
        {
            "node": "box",
            "center": [0.05, 0.253125, 0.5],
            "half_extents": [0.05, 0.253125, 0.5],
        },
        {},
    )
    cells = maskmod.mask_from_sdf(node, grid)
    assert bool(cells.any()) and bool((~cells).any())
    with pytest.raises(ConfigurationError):
        tierc.build_ghosts(node, grid, cells)


def test_fully_solid_image_stencil_raises() -> None:
    grid = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf(
        {
            "node": "union",
            "children": [
                {
                    "node": "box",
                    "center": [0.7, 0.5, 0.6],
                    "half_extents": [0.1, 0.1, 0.2],
                },
                {
                    "node": "box",
                    "center": [0.7, 0.72, 0.6],
                    "half_extents": [0.1, 0.1, 0.2],
                },
            ],
        },
        {},
    )
    cells = maskmod.mask_from_sdf(node, grid)
    assert bool(cells.any()) and bool((~cells).any())
    with pytest.raises(ConfigurationError):
        tierc.build_ghosts(node, grid, cells)


def test_empty_ghosts_reconstruct_zeros() -> None:
    grid = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf({"node": "sphere", "center": [5.0, 5.0, 5.0], "radius": 0.25}, {})
    cells = maskmod.mask_from_sdf(node, grid)
    assert not bool(cells.any())
    ghost = tierc.build_ghosts(node, grid, cells)
    assert ghost.count == 0
    out = tierc.reconstruct_scalar(np.ones(grid.shape_c), ghost)
    assert float(np.abs(out).max()) == 0.0


def test_cell_centre_helper_feeds_reconstruction() -> None:
    grid, node = _plane_grid(8)
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc.build_ghosts(node, grid, cells)
    rng = np.random.default_rng(42)
    u = rng.standard_normal(grid.shape_u)
    v = rng.standard_normal(grid.shape_v)
    w = rng.standard_normal(grid.shape_w)
    uc, vc, wc = divgrad.to_cell_centres(u, v, w, grid)
    gu, gv, gw = tierc.reconstruct_velocity(uc, vc, wc, ghost)
    assert gu.shape == grid.shape_c
    assert gv.shape == grid.shape_c
    assert gw.shape == grid.shape_c
    assert bool(np.isfinite(gu[ghost.ghosts]).all())
