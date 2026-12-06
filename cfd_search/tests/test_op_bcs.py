"""SYS-OP-03/04: BC matrix enforcement and configuration rejection (SPEC S3.2)."""

import numpy as np
import pytest

from cfd_search.solver import boundary
from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid

GRID = Grid(nx=6, ny=6, nz=6, x0=0.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0)
WALL = FaceBC(face_type="no_slip", pressure_type="neumann")


def _random_state(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal(GRID.shape_u),
        rng.standard_normal(GRID.shape_v),
        rng.standard_normal(GRID.shape_w),
    )


def test_periodic_enforcement_averages_seams() -> None:
    bcs = DomainBCs.periodic_box()
    bcs.validate(GRID)
    u, v, w = _random_state(1)
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    np.testing.assert_array_equal(u[:, :, 0], u[:, :, -1])
    np.testing.assert_array_equal(v[:, 0, :], v[:, -1, :])
    np.testing.assert_array_equal(w[0, :, :], w[-1, :, :])


def test_enclosed_box_normals_zero_tangentials_untouched() -> None:
    bcs = DomainBCs.enclosed_box()
    bcs.validate(GRID)
    u, v, w = _random_state(2)
    u0, v0, w0 = u.copy(), v.copy(), w.copy()
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    for face in (u[:, :, 0], u[:, :, -1]):
        assert float(np.abs(face).max()) == 0.0
    for face in (v[:, 0, :], v[:, -1, :]):
        assert float(np.abs(face).max()) == 0.0
    for face in (w[0, :, :], w[-1, :, :]):
        assert float(np.abs(face).max()) == 0.0
    for got, ref in (
        (u[1:-1, 0, 1:-1], u0[1:-1, 0, 1:-1]),
        (u[1:-1, -1, 1:-1], u0[1:-1, -1, 1:-1]),
        (u[0, 1:-1, 1:-1], u0[0, 1:-1, 1:-1]),
        (u[-1, 1:-1, 1:-1], u0[-1, 1:-1, 1:-1]),
        (v[1:-1, 1:-1, 0], v0[1:-1, 1:-1, 0]),
        (v[1:-1, 1:-1, -1], v0[1:-1, 1:-1, -1]),
        (v[0, 1:-1, 1:-1], v0[0, 1:-1, 1:-1]),
        (v[-1, 1:-1, 1:-1], v0[-1, 1:-1, 1:-1]),
        (w[1:-1, 1:-1, 0], w0[1:-1, 1:-1, 0]),
        (w[1:-1, 1:-1, -1], w0[1:-1, 1:-1, -1]),
        (w[1:-1, 0, 1:-1], w0[1:-1, 0, 1:-1]),
        (w[1:-1, -1, 1:-1], w0[1:-1, -1, 1:-1]),
    ):
        np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(u[1:-1, 1:-1, 1:-1], u0[1:-1, 1:-1, 1:-1])


def test_moving_lid() -> None:
    bcs = DomainBCs.enclosed_box(lid_velocity=2.0)
    bcs.validate(GRID)
    u, v, w = _random_state(3)
    u0 = u.copy()
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    np.testing.assert_array_equal(u[1:-1, -1, 1:-1], u0[1:-1, -1, 1:-1])
    np.testing.assert_allclose(v[:, -1, :], 0.0, atol=0.0)
    wall = boundary.reconstructed_wall_value(float(u[2, -1, 3]), bcs.y_max, 0, GRID.dy)
    assert abs(wall - 2.0) <= 1e-12


def test_prescribed_velocity_face_values() -> None:
    top = FaceBC(
        face_type="prescribed_velocity",
        normal_value=1.5,
        tangential_values=(0.5, -0.5),
        pressure_type="neumann",
    )
    side = FaceBC(
        face_type="prescribed_velocity",
        normal_value=-2.0,
        tangential_values=(0.75, -1.25),
        pressure_type="neumann",
    )
    bottom = FaceBC(
        face_type="prescribed_velocity",
        normal_value=0.25,
        tangential_values=(0.125, 1.5),
        pressure_type="neumann",
    )
    bcs = DomainBCs(x_min=side, x_max=WALL, y_min=WALL, y_max=top, z_min=bottom, z_max=WALL)
    bcs.validate(GRID)
    u, v, w = _random_state(4)
    u0, v0, w0 = u.copy(), v.copy(), w.copy()
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    np.testing.assert_allclose(v[1:-1, -1, 1:-1], 1.5, atol=1e-12)
    np.testing.assert_allclose(u[1:-1, 1:-1, 0], -2.0, atol=1e-12)
    np.testing.assert_allclose(w[0, 1:-1, 1:-1], 0.25, atol=1e-12)
    np.testing.assert_array_equal(u[1:-1, -1, 1:-1], u0[1:-1, -1, 1:-1])
    np.testing.assert_array_equal(w[1:-1, -1, 1:-1], w0[1:-1, -1, 1:-1])
    np.testing.assert_array_equal(v[1:-1, 1:-1, 0], v0[1:-1, 1:-1, 0])
    np.testing.assert_array_equal(w[1:-1, 1:-1, 0], w0[1:-1, 1:-1, 0])
    np.testing.assert_array_equal(u[0, 1:-1, 1:-1], u0[0, 1:-1, 1:-1])
    np.testing.assert_array_equal(v[0, 1:-1, 1:-1], v0[0, 1:-1, 1:-1])
    assert (
        abs(boundary.reconstructed_wall_value(float(u[2, -1, 3]), top, 0, GRID.dy) - 0.5) <= 1e-12
    )
    assert (
        abs(boundary.reconstructed_wall_value(float(w[2, -1, 3]), top, 1, GRID.dy) + 0.5) <= 1e-12
    )
    assert (
        abs(boundary.reconstructed_wall_value(float(v[2, 3, 0]), side, 0, GRID.dx) - 0.75) <= 1e-12
    )
    assert (
        abs(boundary.reconstructed_wall_value(float(w[2, 3, 0]), side, 1, GRID.dx) + 1.25) <= 1e-12
    )
    assert (
        abs(boundary.reconstructed_wall_value(float(u[0, 3, 3]), bottom, 0, GRID.dz) - 0.125)
        <= 1e-12
    )
    assert (
        abs(boundary.reconstructed_wall_value(float(v[0, 3, 3]), bottom, 1, GRID.dz) - 1.5) <= 1e-12
    )


def test_slip_wall() -> None:
    slip = FaceBC(face_type="slip", pressure_type="neumann")
    bcs = DomainBCs(x_min=WALL, x_max=WALL, y_min=slip, y_max=slip, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)
    u, v, w = _random_state(5)
    u0, w0 = u.copy(), w.copy()
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    assert float(np.abs(v[:, 0, :]).max()) == 0.0
    assert float(np.abs(v[:, -1, :]).max()) == 0.0
    np.testing.assert_array_equal(u[1:-1, 0, 1:-1], u0[1:-1, 0, 1:-1])
    np.testing.assert_array_equal(w[1:-1, -1, 1:-1], w0[1:-1, -1, 1:-1])
    assert boundary.ghost_value(float(u[2, 0, 3]), slip, 0, GRID.dy) == float(u[2, 0, 3])


def test_m4_inflow_set_outlets_exempt_in_enforcement() -> None:
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)
    u, v, w = _random_state(6)
    before = u[:, :, -1].copy()
    boundary.enforce_face_velocities(u, v, w, GRID, bcs)
    np.testing.assert_array_equal(u[:, :, 0], np.ones_like(u[:, :, 0]))
    np.testing.assert_array_equal(u[:, :, -1], before)
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    bcs2 = DomainBCs(x_min=WALL, x_max=outlet, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs2.validate(GRID)
    u2, v2, w2 = _random_state(7)
    before2 = u2[:, :, -1].copy()
    boundary.enforce_face_velocities(u2, v2, w2, GRID, bcs2)
    np.testing.assert_array_equal(u2[:, :, -1], before2)
    np.testing.assert_array_equal(u2[:, :, 0], np.zeros_like(u2[:, :, 0]))


def test_inflow_without_outflow_rejected() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=WALL, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs.validate(GRID)


def test_periodic_mismatch_rejected() -> None:
    periodic = FaceBC(face_type="periodic", pressure_type="periodic")
    bcs = DomainBCs(x_min=periodic, x_max=WALL, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs.validate(GRID)
    bad = FaceBC(face_type="periodic", pressure_type="neumann")
    bcs2 = DomainBCs(x_min=bad, x_max=bad, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs2.validate(GRID)


def test_unbalanced_inflow_with_pressure_outlet_rejected() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    bcs = DomainBCs(x_min=inflow, x_max=outlet, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs.validate(GRID)


def test_balanced_inflow_outlet_pair_accepted() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet")
    side = FaceBC(face_type="prescribed_velocity", normal_value=1.0, pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outlet, y_min=WALL, y_max=side, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)


def test_inflow_with_convective_outflow_waives_flux() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=1.0, pressure_type="neumann")
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)


def test_zero_inflow_without_outflow_accepted() -> None:
    inflow = FaceBC(face_type="uniform_inflow", normal_value=0.0, pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=WALL, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)


def test_nonzero_pressure_value_outlet_only() -> None:
    outlet = FaceBC(face_type="pressure_outlet", pressure_type="dirichlet", pressure_value=5.0)
    bcs = DomainBCs(x_min=WALL, x_max=outlet, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    bcs.validate(GRID)
    bad = FaceBC(face_type="no_slip", pressure_type="neumann", pressure_value=5.0)
    bcs2 = DomainBCs(x_min=WALL, x_max=WALL, y_min=bad, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs2.validate(GRID)


def test_inflow_tangents_rejected() -> None:
    inflow = FaceBC(
        face_type="uniform_inflow",
        normal_value=1.0,
        tangential_values=(1.0, 0.0),
        pressure_type="neumann",
    )
    outflow = FaceBC(face_type="convective_outflow", pressure_type="neumann")
    bcs = DomainBCs(x_min=inflow, x_max=outflow, y_min=WALL, y_max=WALL, z_min=WALL, z_max=WALL)
    with pytest.raises(ConfigurationError):
        bcs.validate(GRID)


def test_unknown_face_type_rejected() -> None:
    with pytest.raises(ConfigurationError):
        FaceBC(face_type="warp", pressure_type="neumann")
    with pytest.raises(ConfigurationError):
        FaceBC(face_type="no_slip", pressure_type="robin")
