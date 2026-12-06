"""SYS-OP-01: div-grad, curl-grad, adjointness (SPEC S3.1, gate 1e-11)."""

import numpy as np
import pytest

from cfd_search.solver import divgrad, laplacian
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.grid import Grid

N = 8
TOL = 1e-11


def _periodic() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    return grid, bcs


def _walls() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.enclosed_box()
    bcs.validate(grid)
    return grid, bcs


def _mixed_lid() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    periodic = FaceBC(face_type="periodic", pressure_type="periodic")
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    lid = FaceBC(
        face_type="moving_wall",
        tangential_values=(1.0, 0.0),
        pressure_type="neumann",
    )
    bcs = DomainBCs(x_min=periodic, x_max=periodic, y_min=wall, y_max=lid, z_min=wall, z_max=wall)
    bcs.validate(grid)
    return grid, bcs


def _dirichlet_x() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=outlet, x_max=outlet, y_min=wall, y_max=wall, z_min=wall, z_max=wall)
    bcs.validate(grid)
    return grid, bcs


BOXES = {
    "periodic": _periodic,
    "walls": _walls,
    "mixed_lid": _mixed_lid,
    "dirichlet_x": _dirichlet_x,
}


@pytest.mark.parametrize("name", sorted(BOXES))
def test_div_grad_equals_laplacian(name: str) -> None:
    grid, bcs = BOXES[name]()
    rng = np.random.default_rng(100)
    phi = rng.standard_normal(grid.shape_c)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs)
    composed = divgrad.divergence(gx, gy, gz, grid)
    assembled = laplacian.LaplacianOp(grid, bcs).apply_full(phi)
    assert float(np.abs(composed - assembled).max()) <= TOL


@pytest.mark.parametrize("name", sorted(BOXES))
def test_curl_grad_zero(name: str) -> None:
    grid, bcs = BOXES[name]()
    rng = np.random.default_rng(101)
    phi = rng.standard_normal(grid.shape_c)
    cx, cy, cz = divgrad.curl_of_gradient(phi, grid, bcs)
    inner = (slice(1, -1), slice(1, -1), slice(1, -1))
    for component in (cx, cy, cz):
        assert float(np.abs(component[inner]).max()) <= TOL


def _average_periodic_seams(u: np.ndarray, v: np.ndarray, w: np.ndarray, bcs: DomainBCs) -> None:
    # Periodic axes have no boundary term, so the identity needs
    # seam-consistent data there; wall values stay arbitrary.
    if bcs.x_min.face_type == "periodic":
        mean = 0.5 * (u[:, :, 0] + u[:, :, -1])
        u[:, :, 0] = mean
        u[:, :, -1] = mean
    if bcs.y_min.face_type == "periodic":
        mean = 0.5 * (v[:, 0, :] + v[:, -1, :])
        v[:, 0, :] = mean
        v[:, -1, :] = mean
    if bcs.z_min.face_type == "periodic":
        mean = 0.5 * (w[0, :, :] + w[-1, :, :])
        w[0, :, :] = mean
        w[-1, :, :] = mean


@pytest.mark.parametrize("name", sorted(BOXES))
def test_adjointness_up_to_boundary_terms(name: str) -> None:
    grid, bcs = BOXES[name]()
    rng = np.random.default_rng(102)
    u = rng.standard_normal(grid.shape_u)
    v = rng.standard_normal(grid.shape_v)
    w = rng.standard_normal(grid.shape_w)
    phi = rng.standard_normal(grid.shape_c)
    _average_periodic_seams(u, v, w, bcs)
    div = divgrad.divergence(u, v, w, grid)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs)
    left = divgrad.inner_product_c(div, phi, grid) + divgrad.inner_product_faces(
        u, gx, v, gy, w, gz, grid
    )
    right = divgrad.boundary_adjoint_sum(u, v, w, phi, grid, bcs)
    assert abs(left - right) <= TOL


def _masked_box() -> tuple[Grid, DomainBCs, np.ndarray]:
    grid, bcs = _periodic()
    solid = np.zeros(grid.shape_c, dtype=bool)
    solid[3:5, 3:5, 3:5] = True
    return grid, bcs, solid


def _inhomogeneous_box() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    lo = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=2.0)
    hi = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=-1.0)
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=lo, x_max=hi, y_min=wall, y_max=wall, z_min=wall, z_max=wall)
    bcs.validate(grid)
    return grid, bcs


def test_inhomogeneous_div_grad_matches_shifted_laplacian() -> None:
    grid, bcs = _inhomogeneous_box()
    rng = np.random.default_rng(106)
    phi = rng.standard_normal(grid.shape_c)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs)
    composed = divgrad.divergence(gx, gy, gz, grid)
    assembled = laplacian.LaplacianOp(grid, bcs).apply_full(phi)
    shift = laplacian.dirichlet_data(grid, bcs)
    assert float(np.abs(composed - assembled - shift).max()) <= TOL


def test_inhomogeneous_adjointness() -> None:
    grid, bcs = _inhomogeneous_box()
    rng = np.random.default_rng(107)
    u = rng.standard_normal(grid.shape_u)
    v = rng.standard_normal(grid.shape_v)
    w = rng.standard_normal(grid.shape_w)
    phi = rng.standard_normal(grid.shape_c)
    div = divgrad.divergence(u, v, w, grid)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs)
    left = divgrad.inner_product_c(div, phi, grid) + divgrad.inner_product_faces(
        u, gx, v, gy, w, gz, grid
    )
    right = divgrad.boundary_adjoint_sum(u, v, w, phi, grid, bcs)
    assert abs(left - right) <= TOL


def test_masked_div_grad_on_fluid_cells() -> None:
    grid, bcs, solid = _masked_box()
    rng = np.random.default_rng(103)
    phi = rng.standard_normal(grid.shape_c)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs, mask=solid)
    composed = divgrad.divergence(gx, gy, gz, grid, mask=solid)
    assembled = laplacian.LaplacianOp(grid, bcs, mask=solid).apply_full(phi)
    fluid = ~solid
    assert float(np.abs(composed[fluid] - assembled[fluid]).max()) <= TOL


def test_masked_adjointness() -> None:
    grid, bcs, solid = _masked_box()
    rng = np.random.default_rng(104)
    u = rng.standard_normal(grid.shape_u)
    v = rng.standard_normal(grid.shape_v)
    w = rng.standard_normal(grid.shape_w)
    phi = rng.standard_normal(grid.shape_c)
    _average_periodic_seams(u, v, w, bcs)
    div = divgrad.divergence(u, v, w, grid, mask=solid)
    gx, gy, gz = divgrad.gradient(phi, grid, bcs, mask=solid)
    left = divgrad.inner_product_c(div, phi, grid, mask=solid) + divgrad.inner_product_faces(
        u, gx, v, gy, w, gz, grid
    )
    right = divgrad.boundary_adjoint_sum(u, v, w, phi, grid, bcs, mask=solid)
    assert abs(left - right) <= TOL


def test_masked_curl_on_fluid_interior() -> None:
    grid, bcs, solid = _masked_box()
    rng = np.random.default_rng(105)
    phi = rng.standard_normal(grid.shape_c)
    cx, cy, cz = divgrad.curl_of_gradient(phi, grid, bcs, mask=solid)
    fluid = ~solid
    interior = fluid.copy()
    for axis in range(3):
        interior &= np.roll(fluid, 1, axis=axis) & np.roll(fluid, -1, axis=axis)
    # The curl stencil reaches neighbours of neighbours through the
    # centre-averaged gradients, so validity needs two fluid layers.
    valid = interior.copy()
    for axis in range(3):
        valid &= np.roll(interior, 1, axis=axis) & np.roll(interior, -1, axis=axis)
    assert int(valid.sum()) > 0
    for component in (cx, cy, cz):
        assert float(np.abs(component[valid]).max()) <= TOL
