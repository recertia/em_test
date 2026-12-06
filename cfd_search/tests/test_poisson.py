"""SYS-POIS-01..05 and pressure-method selection (SPEC S4)."""

import numpy as np
import pytest

from cfd_search.geometry import mask as maskmod
from cfd_search.solver import divgrad, laplacian, poisson
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import (
    CompatibilityError,
    ConfigurationError,
    SolverNonConvergenceError,
)
from cfd_search.solver.grid import Grid

N = 8
GRID = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
WALL = FaceBC(face_type="no_slip", pressure_type="neumann")


def _enclosed() -> DomainBCs:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    return bcs


def test_enclosed_box_mean_zero_phi() -> None:
    bcs = _enclosed()
    rng = np.random.default_rng(300)
    rhs = rng.standard_normal(GRID.shape_c)
    rhs -= rhs.mean()
    phi, info = poisson.solve_pressure(rhs, GRID, bcs)
    assert info.method == "direct"
    assert info.transforms == ("dct", "dct", "dct")
    assert abs(float(phi.mean())) <= 1e-12
    op = laplacian.LaplacianOp(GRID, bcs)
    residual = rhs - op.apply_full(phi)
    norm_rhs = float(np.linalg.norm(rhs.ravel()))
    assert float(np.linalg.norm(residual.ravel())) <= 1e-11 * norm_rhs


def test_planted_incompatible_rhs_detected() -> None:
    bcs = _enclosed()
    rhs = np.ones(GRID.shape_c, dtype=np.float64)
    with pytest.raises(CompatibilityError):
        poisson.solve_pressure(rhs, GRID, bcs)


def test_rhs_failing_bc_attribution_detected() -> None:
    bcs = _enclosed()
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    rhs = np.full(GRID.shape_c, 1e-3, dtype=np.float64)
    with pytest.raises(CompatibilityError):
        poisson.solve_pressure(rhs, GRID, bcs, u_star=(u, v, w), dt=0.1)


def test_attributable_rhs_solves() -> None:
    bcs = _enclosed()
    u = np.zeros(GRID.shape_u, dtype=np.float64)
    u[:, :, -1] = 1.0
    v = np.zeros(GRID.shape_v, dtype=np.float64)
    w = np.zeros(GRID.shape_w, dtype=np.float64)
    dt = 0.1
    flux = float((u[:, :, -1] * (GRID.dy * GRID.dz)).sum())
    prediction = flux / (dt * GRID.Lx * GRID.Ly * GRID.Lz)
    rng = np.random.default_rng(301)
    rhs = rng.standard_normal(GRID.shape_c)
    rhs += prediction - rhs.mean()
    phi, _ = poisson.solve_pressure(rhs, GRID, bcs, u_star=(u, v, w), dt=dt)
    assert abs(float(phi.mean())) <= 1e-12


def test_direct_vs_pcg_agreement() -> None:
    bcs = _enclosed()
    rng = np.random.default_rng(302)
    rhs = rng.standard_normal(GRID.shape_c)
    rhs -= rhs.mean()
    norm_rhs = float(np.linalg.norm(rhs.ravel()))
    phi_d, _ = poisson.solve_pressure(rhs, GRID, bcs, method="direct")
    phi_p, info = poisson.solve_pressure(rhs, GRID, bcs, method="pcg")
    assert info.method == "pcg"
    assert info.preconditioner == "jacobi"
    op = laplacian.LaplacianOp(GRID, bcs)
    res_d = rhs - op.apply_full(phi_d)
    res_p = rhs - op.apply_full(phi_p)
    assert float(np.linalg.norm(res_d.ravel())) <= 1e-11 * norm_rhs
    assert float(np.linalg.norm(res_p.ravel())) <= 1e-10 * norm_rhs
    assert float(np.abs(phi_d - phi_p).max()) <= 1e-10


def test_forced_pcg_non_convergence_rejects_step() -> None:
    bcs = _enclosed()
    rng = np.random.default_rng(303)
    rhs = rng.standard_normal(GRID.shape_c)
    rhs -= rhs.mean()
    snapshot = rhs.copy()
    with pytest.raises(SolverNonConvergenceError) as caught:
        poisson.solve_pressure(rhs, GRID, bcs, method="pcg", max_iter=2)
    assert caught.value.iterations <= 2
    assert caught.value.residual > caught.value.tolerance
    np.testing.assert_array_equal(rhs, snapshot)


def test_two_component_gauge_and_compatibility() -> None:
    solid = np.zeros(GRID.shape_c, dtype=bool)
    solid[:, :, 3:5] = True
    labels, count = maskmod.label_components(solid, GRID)
    assert count == 2
    bcs = _enclosed()
    rng = np.random.default_rng(304)
    rhs = rng.standard_normal(GRID.shape_c)
    for label in (1, 2):
        cells = labels == label
        rhs[cells] -= rhs[cells].mean()
    rhs[solid] = 0.0
    phi, info = poisson.solve_pressure(rhs, GRID, bcs, mask=solid)
    assert info.method == "pcg"
    for label in (1, 2):
        assert abs(float(phi[labels == label].mean())) <= 1e-12
    op = laplacian.LaplacianOp(GRID, bcs, mask=solid)
    residual = rhs - op.apply_full(phi)
    fluid = ~solid
    norm_rhs = float(np.linalg.norm(rhs[fluid].ravel()))
    norm_res = float(np.linalg.norm(residual[fluid].ravel()))
    assert norm_res <= 1e-10 * norm_rhs
    bad = np.zeros(GRID.shape_c, dtype=np.float64)
    bad[labels == 1] = 1.0
    with pytest.raises(CompatibilityError):
        poisson.solve_pressure(bad, GRID, bcs, mask=solid)


def _mixed_box() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    bcs = DomainBCs(x_min=WALL, x_max=outlet, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(grid)
    return grid, bcs


def _dd_box() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    bcs = DomainBCs(x_min=outlet, x_max=outlet, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(grid)
    return grid, bcs


def test_dirichlet_axes_route_to_pcg() -> None:
    # Annex A: Dirichlet-involving axes are PCG-only.
    for grid, bcs in (_mixed_box(), _dd_box()):
        assert not poisson.is_separable(grid, bcs)
        rng = np.random.default_rng(305)
        rhs = rng.standard_normal(grid.shape_c)
        phi, info = poisson.solve_pressure(rhs, grid, bcs)
        assert info.method == "pcg"
        op = laplacian.LaplacianOp(grid, bcs)
        residual = rhs - op.apply_full(phi)
        norm_rhs = float(np.linalg.norm(rhs.ravel()))
        assert float(np.linalg.norm(residual.ravel())) <= 1e-10 * norm_rhs


def test_inhomogeneous_dirichlet_constant_solution() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=5.0)
    bcs = DomainBCs(
        x_min=outlet, x_max=outlet, y_min=outlet, y_max=outlet, z_min=outlet, z_max=outlet
    )
    bcs.validate(grid)
    rhs = np.zeros(grid.shape_c, dtype=np.float64)
    phi, info = poisson.solve_pressure(rhs, grid, bcs)
    assert info.method == "pcg"
    assert float(np.abs(phi - 5.0).max()) <= 1e-8


def test_inhomogeneous_dirichlet_manufactured_linear() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    lo = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=0.0)
    hi = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=1.0)
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=lo, x_max=hi, y_min=wall, y_max=wall, z_min=wall, z_max=wall)
    bcs.validate(grid)
    xc = grid.x_centres
    exact = np.broadcast_to(xc, grid.shape_c).copy()
    rhs = np.zeros(grid.shape_c, dtype=np.float64)
    phi, _ = poisson.solve_pressure(rhs, grid, bcs)
    assert float(np.abs(phi - exact).max()) <= 1e-8


def test_sensitivity_rtol_override_flows_to_pcg() -> None:
    bcs = _enclosed()
    rng = np.random.default_rng(310)
    rhs = rng.standard_normal(GRID.shape_c)
    rhs -= rhs.mean()
    _, info_tight = poisson.solve_pressure(rhs, GRID, bcs, method="pcg")
    assert info_tight.residual <= 1e-10 * float(np.linalg.norm(rhs.ravel()))
    _, info_loose = poisson.solve_pressure(rhs, GRID, bcs, method="pcg", rtol=1e-4)
    assert info_loose.residual <= 1e-4 * float(np.linalg.norm(rhs.ravel())) * 1.01
    assert info_loose.iterations <= info_tight.iterations
    with pytest.raises(ValueError):
        poisson.solve_pressure(rhs, GRID, bcs, method="pcg", rtol=0.0)


def test_outflow_faces_join_compatibility_prediction() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=wall, y_max=wall, z_min=wall, z_max=wall)
    bcs.validate(grid)
    u = np.zeros(grid.shape_u, dtype=np.float64)
    u[:, :, 0] = 1.0
    u[:, :, -1] = 0.75
    v = np.zeros(grid.shape_v, dtype=np.float64)
    w = np.zeros(grid.shape_w, dtype=np.float64)
    dt = 0.1
    rhs = divgrad.divergence(u, v, w, grid) / dt
    phi, info = poisson.solve_pressure(rhs, grid, bcs, dt=dt, u_star=(u, v, w))
    assert info.method == "pcg"
    assert np.isfinite(phi).all()


def test_direct_with_non_separable_problem_rejected() -> None:
    bcs = _enclosed()
    solid = np.zeros(GRID.shape_c, dtype=bool)
    solid[0, 0, 0] = True
    rhs = np.zeros(GRID.shape_c, dtype=np.float64)
    with pytest.raises(ConfigurationError):
        poisson.solve_pressure(rhs, GRID, bcs, mask=solid, method="direct")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    bcs2 = DomainBCs(x_min=inflow, x_max=outflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs2.validate(GRID)
    with pytest.raises(ConfigurationError):
        poisson.solve_pressure(rhs, GRID, bcs2, method="direct")
    for grid, bcs3 in (_mixed_box(), _dd_box()):
        with pytest.raises(ConfigurationError):
            poisson.solve_pressure(rhs, grid, bcs3, method="direct")
    with pytest.raises(ConfigurationError):
        poisson.solve_pressure(rhs, GRID, bcs, method="multigrid")
