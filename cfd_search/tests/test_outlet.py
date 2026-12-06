"""M4 outlet machinery: S15.3 update, convection speed, flux shift."""

import numpy as np
import pytest

from cfd_search.solver import outlet
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

GRID = Grid(nx=6, ny=6, nz=6, x0=0.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0)
WALL = FaceBC(face_type="no_slip", pressure_type="neumann")


def _channel() -> DomainBCs:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=2.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)
    return bcs


def test_convection_velocity_single_inflow() -> None:
    assert outlet.convection_velocity(_channel()) == 2.0
    with pytest.raises(ConfigurationError):
        outlet.convection_velocity(DomainBCs.enclosed_box())
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=inflow, y_min=WALL, y_max=WALL, z_min=outflow, z_max=WALL)
    with pytest.raises(ConfigurationError):
        outlet.convection_velocity(bcs)


def test_outlet_update_matches_formula() -> None:
    bcs = _channel()
    dt = 0.01
    rate = 2.0 * dt / GRID.dx
    u = np.zeros(GRID.shape_u)
    v = np.zeros(GRID.shape_v)
    w = np.zeros(GRID.shape_w)
    u0 = np.zeros(GRID.shape_u)
    v0 = np.zeros(GRID.shape_v)
    w0 = np.zeros(GRID.shape_w)
    u0[:, :, -1] = 3.0
    u0[:, :, -2] = 1.0
    v0[:, :, -1] = 0.5
    v0[:, :, -2] = -0.5
    outlet.outlet_update(u, v, w, u0, v0, w0, GRID, bcs, dt)
    np.testing.assert_allclose(u[:, :, -1], 3.0 - rate * 2.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(v[:, :, -1], 0.5 - rate * 1.0, rtol=0.0, atol=1e-15)
    assert float(np.abs(u[:, :, :-1]).max()) == 0.0
    assert float(np.abs(w).max()) == 0.0


def test_outlet_update_lo_face() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    bcs = DomainBCs(x_min=outflow, x_max=inflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)
    dt = 0.02
    rate = 1.0 * dt / GRID.dx
    shape = GRID.shape_u
    u = np.zeros(shape)
    v = np.zeros(GRID.shape_v)
    w = np.zeros(GRID.shape_w)
    u0 = np.zeros(shape)
    u0[:, :, 0] = 1.0
    u0[:, :, 1] = 4.0
    outlet.outlet_update(u, v, w, u0, np.zeros_like(v), np.zeros_like(w), GRID, bcs, dt)
    np.testing.assert_allclose(u[:, :, 0], 1.0 - rate * (1.0 - 4.0), rtol=0.0, atol=1e-15)


def test_outlet_update_no_outflow_is_noop() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u)
    before = u.copy()
    outlet.outlet_update(
        u,
        np.zeros(GRID.shape_v),
        np.zeros(GRID.shape_w),
        before,
        np.zeros(GRID.shape_v),
        np.zeros(GRID.shape_w),
        GRID,
        bcs,
        0.1,
    )
    np.testing.assert_array_equal(u, before)


def test_flux_shift_zeroes_net_flux() -> None:
    bcs = _channel()
    rng = np.random.default_rng(21)
    u = rng.standard_normal(GRID.shape_u)
    v = rng.standard_normal(GRID.shape_v)
    w = rng.standard_normal(GRID.shape_w)
    before = outlet.net_boundary_flux(u, v, w, GRID, bcs)
    assert abs(before) > 1e-6
    shift = outlet.flux_shift(u, v, w, GRID, bcs, stage="test")
    area = GRID.ny * GRID.nz * GRID.dy * GRID.dz
    assert shift == pytest.approx(before / area)
    assert abs(outlet.net_boundary_flux(u, v, w, GRID, bcs)) <= 1e-12


def test_flux_shift_no_outlet_returns_zero() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u = np.zeros(GRID.shape_u)
    got = outlet.flux_shift(
        u, np.zeros(GRID.shape_v), np.zeros(GRID.shape_w), GRID, bcs, stage="test"
    )
    assert got == 0.0


def test_flux_shift_skips_closed_faces() -> None:
    bcs = _channel()
    solid = np.zeros(GRID.shape_c, dtype=bool)
    solid[:, 0, -1] = True
    rng = np.random.default_rng(22)
    u = rng.standard_normal(GRID.shape_u)
    v = rng.standard_normal(GRID.shape_v)
    w = rng.standard_normal(GRID.shape_w)
    before_closed = u[:, 0, -1].copy()
    outlet.flux_shift(u, v, w, GRID, bcs, solid, stage="test")
    np.testing.assert_array_equal(u[:, 0, -1], before_closed)
    assert abs(outlet.net_boundary_flux(u, v, w, GRID, bcs)) <= 1e-12
