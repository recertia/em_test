"""Helmholtz component solves: direct vs PCG (S5.4 support)."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from cfd_search.benchmarks import mms
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver import helmholtz
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError, SolverNonConvergenceError
from cfd_search.solver.grid import Grid

N = 8
DT = 0.1
NU = 0.1
SHAPES = {"u": "shape_u", "v": "shape_v", "w": "shape_w"}


def _periodic() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    return grid, bcs


def _enclosed() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.enclosed_box()
    bcs.validate(grid)
    return grid, bcs


def _seam_equal(rhs: NDArray[np.float64], axis: int) -> None:
    """Copy seam plane 0 to its periodic duplicate (real states agree)."""
    if axis == 0:
        rhs[-1, :, :] = rhs[0, :, :]
    elif axis == 1:
        rhs[:, -1, :] = rhs[:, 0, :]
    else:
        rhs[:, :, -1] = rhs[:, :, 0]


def _plane(a: NDArray[np.float64], axis: int, index: int) -> NDArray[np.float64]:
    if axis == 0:
        return a[index, :, :]
    if axis == 1:
        return a[:, index, :]
    return a[:, :, index]


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_direct_vs_pcg_periodic(component: str) -> None:
    grid, bcs = _periodic()
    rng = np.random.default_rng(600)
    rhs = rng.standard_normal(getattr(grid, SHAPES[component]))
    _seam_equal(rhs, {"u": 2, "v": 1, "w": 0}[component])
    norm_rhs = float(np.linalg.norm(rhs.ravel()))
    sol_d, _ = helmholtz.helmholtz_solve(rhs, grid, bcs, component, DT, NU, method="direct")
    sol_p, info = helmholtz.helmholtz_solve(rhs, grid, bcs, component, DT, NU, method="pcg")
    assert info.method == "pcg"
    op = helmholtz.HelmholtzOp(grid, bcs, component, DT, NU)
    res_d = rhs - op.apply_full(sol_d)
    res_p = rhs - op.apply_full(sol_p)
    assert float(np.linalg.norm(res_d.ravel())) <= 1e-11 * norm_rhs
    assert float(np.linalg.norm(res_p.ravel())) <= 1e-10 * norm_rhs
    assert float(np.abs(sol_d - sol_p).max()) <= 1e-10


def test_fft_dct_direct_vs_pcg() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    periodic = FaceBC(face_type="periodic", pressure_type="periodic")
    slip = FaceBC(face_type="slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=periodic, x_max=periodic, y_min=slip, y_max=slip, z_min=slip, z_max=slip)
    bcs.validate(grid)
    rng = np.random.default_rng(601)
    rhs = rng.standard_normal(grid.shape_u)
    _seam_equal(rhs, 2)
    norm_rhs = float(np.linalg.norm(rhs.ravel()))
    sol_d, info_d = helmholtz.helmholtz_solve(rhs, grid, bcs, "u", DT, NU, method="direct")
    assert info_d.method == "direct"
    assert info_d.transforms == ("fft", "dct", "dct")
    sol_p, _ = helmholtz.helmholtz_solve(rhs, grid, bcs, "u", DT, NU, method="pcg")
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    res_d = rhs - op.apply_full(sol_d)
    res_p = rhs - op.apply_full(sol_p)
    assert float(np.linalg.norm(res_d.ravel())) <= 1e-11 * norm_rhs
    assert float(np.linalg.norm(res_p.ravel())) <= 1e-10 * norm_rhs
    assert float(np.abs(sol_d - sol_p).max()) <= 1e-10
    rhs_v = rng.standard_normal(grid.shape_v)
    with pytest.raises(ConfigurationError):
        helmholtz.helmholtz_solve(rhs_v, grid, bcs, "v", DT, NU, method="direct")


def test_dirichlet_rows_match_annex_e() -> None:
    grid, bcs = _enclosed()
    coef = DT / 2.0 * NU
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    assert op.n_unknowns == (N - 1) * N * N
    dense = op.to_csr().toarray()
    ix2, iy2, iz2 = 1.0 / grid.dx**2, 1.0 / grid.dy**2, 1.0 / grid.dz**2
    assert dense[0, 0] == pytest.approx(1.0 + coef * (2.0 * ix2 + 3.0 * iy2 + 3.0 * iz2))
    assert dense[0, 1] == pytest.approx(-coef * ix2)


def test_rhs_zero_returns_zero() -> None:
    grid, bcs = _periodic()
    rhs = np.zeros(grid.shape_v, dtype=np.float64)
    sol, info = helmholtz.helmholtz_solve(rhs, grid, bcs, "v", DT, NU, method="pcg")
    assert info.iterations == 0
    assert info.residual == 0.0
    assert float(np.abs(sol).max()) == 0.0


def test_forced_nonconvergence_rejects() -> None:
    grid, bcs = _enclosed()
    rng = np.random.default_rng(602)
    rhs = rng.standard_normal(grid.shape_w)
    with pytest.raises(SolverNonConvergenceError) as caught:
        helmholtz.helmholtz_solve(rhs, grid, bcs, "w", DT, NU, method="pcg", max_iter=2)
    assert caught.value.iterations <= 2
    assert caught.value.residual > caught.value.tolerance


def _cylinder_like() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    slip = FaceBC(face_type="slip", pressure_type="neumann")
    per = FaceBC(face_type="periodic", pressure_type="periodic")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=slip, y_max=slip, z_min=per, z_max=per)
    bcs.validate(grid)
    return grid, bcs


def _assert_consistent(grid: Grid, bcs: DomainBCs, component: str, mask: SolidInput = None) -> None:
    rng = np.random.default_rng(610 + len(component))
    shape = getattr(grid, SHAPES[component])
    rhs = rng.standard_normal(shape)
    op = helmholtz.HelmholtzOp(grid, bcs, component, DT, NU, mask=mask)
    sol, info = helmholtz.helmholtz_solve(rhs, grid, bcs, component, DT, NU, mask=mask)
    assert info.method == "pcg"
    residual = rhs - op.apply_full(sol)
    norm = float(np.linalg.norm(residual[op.unknown]))
    assert norm <= 1e-9 * max(1.0, float(np.linalg.norm(rhs.ravel())))


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_m4_outflow_helmholtz_solves(component: str) -> None:
    grid, bcs = _cylinder_like()
    _assert_consistent(grid, bcs, component)
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    assert bool(op.unknown[:, :, -1].all())
    assert not bool(op.unknown[:, :, 0].any())


def test_m4_pressure_outlet_helmholtz_solves() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    bcs = DomainBCs(x_min=wall, x_max=outlet, y_min=wall, y_max=wall, z_min=wall, z_max=wall)
    bcs.validate(grid)
    _assert_consistent(grid, bcs, "u")
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    assert bool(op.unknown[:, :, -1].all())


def test_m4_tierb_masked_helmholtz_zeros_closed() -> None:
    grid, bcs = _periodic()
    solid = np.zeros(grid.shape_c, dtype=bool)
    solid[2:5, 2:5, 2:5] = True
    _assert_consistent(grid, bcs, "u", mask=solid)
    rng = np.random.default_rng(611)
    rhs = rng.standard_normal(grid.shape_u)
    sol, _ = helmholtz.helmholtz_solve(rhs, grid, bcs, "u", DT, NU, mask=solid)
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU, mask=solid)
    assert float(np.abs(sol[op.closed]).max()) == 0.0


def test_m4_tierc_solid_values_folded() -> None:
    grid, bcs = _periodic()
    solid = np.zeros(grid.shape_c, dtype=bool)
    solid[2:5, 2:5, 2:5] = True
    op0 = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU, mask=solid)
    values = np.zeros(grid.shape_u, dtype=np.float64)
    values[op0.closed] = 1.5
    rng = np.random.default_rng(612)
    rhs = rng.standard_normal(grid.shape_u)
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU, mask=solid, solid_values=values)
    sol, info = helmholtz.helmholtz_solve(
        rhs, grid, bcs, "u", DT, NU, mask=solid, solid_values=values
    )
    assert info.method == "pcg"
    np.testing.assert_allclose(sol[op.closed], 1.5, rtol=0.0, atol=0.0)
    residual = rhs - op.apply_full(sol)
    norm = float(np.linalg.norm(residual[op.unknown]))
    assert norm <= 1e-9 * max(1.0, float(np.linalg.norm(rhs.ravel())))


def test_m4_masked_direct_rejected() -> None:
    grid, bcs = _periodic()
    solid = np.zeros(grid.shape_c, dtype=bool)
    solid[0, 0, 0] = True
    rhs = np.zeros(grid.shape_u, dtype=np.float64)
    with pytest.raises(ConfigurationError):
        helmholtz.helmholtz_solve(rhs, grid, bcs, "u", DT, NU, mask=solid, method="direct")


def test_component_laplacian_second_order() -> None:
    errs = []
    for n in (8, 16):
        grid = Grid(n, n, n, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi)
        bcs = DomainBCs.periodic_box()
        bcs.validate(grid)
        u, _, _ = mms.b1_velocity_faces(grid)
        op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
        lap = op.apply_laplacian_full(u)
        errs.append(float(np.linalg.norm(lap + 3.0 * u) / np.linalg.norm(u)))
    assert errs[0] < 0.2
    assert math.log2(errs[0] / errs[1]) >= 1.5


def test_component_laplacian_rejects_euler() -> None:
    grid, bcs = _periodic()
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, 0.0)
    with pytest.raises(ValueError):
        op.apply_laplacian_full(np.zeros(grid.shape_u))


def test_component_laplacian_wall_data() -> None:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    wall = FaceBC(
        face_type="no_slip",
        normal_value=0.0,
        tangential_values=(0.0, 0.0),
        pressure_type="neumann",
        pressure_value=0.0,
    )
    lid = FaceBC(
        face_type="moving_wall",
        normal_value=0.0,
        tangential_values=(1.0, 0.0),
        pressure_type="neumann",
        pressure_value=0.0,
    )
    per = FaceBC(
        face_type="periodic",
        normal_value=0.0,
        tangential_values=(0.0, 0.0),
        pressure_type="periodic",
        pressure_value=0.0,
    )
    bcs = DomainBCs(x_min=wall, x_max=wall, y_min=wall, y_max=lid, z_min=per, z_max=per)
    bcs.validate(grid)
    op = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    lap = op.apply_laplacian_full(np.zeros(grid.shape_u))
    expect = 2.0 * 1.0 / grid.dy**2
    row = lap[1:-1, -1, 1:-1]
    np.testing.assert_allclose(row, expect, rtol=0, atol=1e-9)
    interior = lap[1:-1, 1:-2, 1:-1]
    np.testing.assert_allclose(interior, 0.0, rtol=0, atol=1e-9)
    assert bool(np.isnan(lap[:, :, 0]).all())
    full = op.apply_full(np.zeros(grid.shape_u))
    np.testing.assert_allclose(full[1:-1, -1, 1:-1], -DT / 2.0 * NU * expect, rtol=0, atol=1e-12)


def test_periodic_duplicate_filled() -> None:
    grid, bcs = _periodic()
    rng = np.random.default_rng(604)
    for component, axis in (("u", 2), ("v", 1), ("w", 0)):
        rhs = rng.standard_normal(getattr(grid, SHAPES[component]))
        _seam_equal(rhs, axis)
        for method in ("direct", "pcg"):
            sol, _ = helmholtz.helmholtz_solve(rhs, grid, bcs, component, DT, NU, method=method)
            np.testing.assert_array_equal(_plane(sol, axis, -1), _plane(sol, axis, 0))
