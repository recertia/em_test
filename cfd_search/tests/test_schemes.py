"""Time-scheme wiring: explicit-ref/ab2-cn assembly vs hand computation (S5.2)."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from cfd_search.solver import convection, divgrad, helmholtz, laplacian, projection, schemes
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

N = 8
DT = 0.01
NU = 0.1


def _periodic() -> tuple[Grid, DomainBCs]:
    grid = Grid(N, N, N, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    return grid, bcs


def _seam_equal(a: NDArray[np.float64], axis: int) -> None:
    """Copy seam plane 0 to its periodic duplicate (real states agree)."""
    if axis == 0:
        a[-1, :, :] = a[0, :, :]
    elif axis == 1:
        a[:, -1, :] = a[:, 0, :]
    else:
        a[:, :, -1] = a[:, :, 0]


def _random_state(grid: Grid, seed: int, *, phi: bool = False) -> SimState:
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(grid.shape_u)
    v = rng.standard_normal(grid.shape_v)
    w = rng.standard_normal(grid.shape_w)
    _seam_equal(u, 2)
    _seam_equal(v, 1)
    _seam_equal(w, 0)
    return SimState(
        u=u,
        v=v,
        w=w,
        phi=rng.standard_normal(grid.shape_c) if phi else None,
        t=0.0,
        step=0,
        dt=DT,
    )


def test_sim_state_copy() -> None:
    grid, _ = _periodic()
    state = _random_state(grid, 700, phi=True)
    state.conv_prev = (
        np.ones(grid.shape_u),
        np.ones(grid.shape_v),
        np.ones(grid.shape_w),
    )
    state.history_valid = True
    clone = state.copy()
    assert clone is not state
    assert clone.u is not state.u
    assert clone.conv_prev is not None and clone.conv_prev[0] is not state.conv_prev[0]
    clone.u[:, :, :] = 0.0
    assert float(np.abs(state.u).max()) > 0.0
    assert clone.history_valid and clone.step == state.step and clone.t == state.t


def test_sim_state_shape_mismatch_rejected() -> None:
    grid, _ = _periodic()
    bad = np.zeros((4, 4, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        SimState(
            u=bad,
            v=np.zeros(grid.shape_v),
            w=np.zeros(grid.shape_w),
            phi=None,
        )


def test_explicit_ref_single_step() -> None:
    grid, bcs = _periodic()
    state = _random_state(grid, 701, phi=True)
    assert state.phi is not None
    u0, v0, w0 = state.u.copy(), state.v.copy(), state.w.copy()
    ctx = schemes.StepContext(grid=grid, bcs=bcs, mask=None, nu=NU, force=schemes.ZERO_FORCE)
    info = schemes.explicit_ref_step(state, ctx, DT)
    cu, cv, cw = convection.convection(u0, v0, w0, grid, bcs)
    op_u = helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU)
    op_v = helmholtz.HelmholtzOp(grid, bcs, "v", DT, NU)
    op_w = helmholtz.HelmholtzOp(grid, bcs, "w", DT, NU)
    expect_u = u0 + DT * (-cu + NU * op_u.apply_laplacian_full(u0))
    expect_v = v0 + DT * (-cv + NU * op_v.apply_laplacian_full(v0))
    expect_w = w0 + DT * (-cw + NU * op_w.apply_laplacian_full(w0))
    np.testing.assert_allclose(info.u_star, expect_u, rtol=0, atol=1e-12)
    np.testing.assert_allclose(info.v_star, expect_v, rtol=0, atol=1e-12)
    np.testing.assert_allclose(info.w_star, expect_w, rtol=0, atol=1e-12)
    pu, pv, pw, psi = projection.project(expect_u, expect_v, expect_w, grid, bcs, None, DT)
    np.testing.assert_allclose(state.u, pu, rtol=0, atol=1e-11)
    np.testing.assert_allclose(state.v, pv, rtol=0, atol=1e-11)
    np.testing.assert_allclose(state.w, pw, rtol=0, atol=1e-11)
    assert state.phi is not None
    np.testing.assert_allclose(state.phi, psi, rtol=0, atol=1e-11)
    assert state.t == pytest.approx(DT)
    assert state.step == 1


def test_ab2cn_single_step() -> None:
    grid, bcs = _periodic()
    state = _random_state(grid, 702, phi=True)
    assert state.phi is not None
    phi0 = state.phi.copy()
    rng = np.random.default_rng(703)
    prev = (
        rng.standard_normal(grid.shape_u),
        rng.standard_normal(grid.shape_v),
        rng.standard_normal(grid.shape_w),
    )
    _seam_equal(prev[0], 2)
    _seam_equal(prev[1], 1)
    _seam_equal(prev[2], 0)
    state.conv_prev = prev
    state.history_valid = True
    u0, v0, w0 = state.u.copy(), state.v.copy(), state.w.copy()
    ctx = schemes.StepContext(grid=grid, bcs=bcs, mask=None, nu=NU, force=schemes.ZERO_FORCE)
    info = schemes.ab2cn_step(state, ctx, DT)
    assert info.u_star.shape == grid.shape_u
    cu, cv, cw = convection.convection(u0, v0, w0, grid, bcs)
    cab = (
        1.5 * cu - 0.5 * prev[0],
        1.5 * cv - 0.5 * prev[1],
        1.5 * cw - 0.5 * prev[2],
    )
    assert state.conv_prev is not None
    np.testing.assert_allclose(state.conv_prev[0], cu, rtol=0, atol=1e-14)
    np.testing.assert_allclose(state.conv_prev[1], cv, rtol=0, atol=1e-14)
    np.testing.assert_allclose(state.conv_prev[2], cw, rtol=0, atol=1e-14)
    assert state.history_valid
    gx, _, _ = divgrad.gradient(phi0, grid, bcs)
    rhs_u = u0 + DT * (
        -cab[0]
        + (NU / 2.0) * helmholtz.HelmholtzOp(grid, bcs, "u", DT, NU).apply_laplacian_full(u0)
        - gx
    )
    expect_star, _ = helmholtz.helmholtz_solve(rhs_u, grid, bcs, "u", DT, NU)
    np.testing.assert_allclose(info.u_star, expect_star, rtol=0, atol=1e-11)
    op_lap = laplacian.LaplacianOp(grid, bcs)
    expect_phi = phi0 + info.psi - (DT * NU / 2.0) * op_lap.apply_full(info.psi)
    assert state.phi is not None
    np.testing.assert_allclose(state.phi, expect_phi, rtol=0, atol=1e-11)
    assert state.t == pytest.approx(DT)
    assert state.step == 1
    assert cab[0].shape == grid.shape_u


def test_ab2cn_requires_history() -> None:
    grid, bcs = _periodic()
    state = _random_state(grid, 704, phi=True)
    ctx = schemes.StepContext(grid=grid, bcs=bcs, mask=None, nu=NU, force=schemes.ZERO_FORCE)
    with pytest.raises(ValueError):
        schemes.ab2cn_step(state, ctx, DT)


def test_force_resolution() -> None:
    grid, _ = _periodic()
    zero = schemes.resolve_force({"kind": "none"})
    fx, _, _ = schemes.eval_force(zero, grid, 0.0, NU)
    assert float(np.abs(fx).max()) == 0.0
    const = schemes.resolve_force({"kind": "constant", "vector_acceleration": [0.02, 0.0, 0.0]})
    fx, fy, _ = schemes.eval_force(const, grid, 1.0, NU)
    assert float(np.abs(fx - 0.02).max()) == 0.0
    assert float(np.abs(fy).max()) == 0.0
    spec = schemes.resolve_force({"kind": "manufactured", "manufactured_id": "mms_b1"})
    fx, _, fz = schemes.eval_force(spec, grid, 0.5, NU)
    assert float(np.abs(fx).max()) > 0.1
    assert float(np.abs(fz).max()) == 0.0
    x1, z0 = grid.x_faces[1], grid.z_centres[0]
    expect = math.exp(-6.0 * NU * 0.5) * math.sin(x1) * math.cos(x1) * math.cos(z0) ** 2
    assert expect > 0.05
    assert float(fx[0, 0, 1]) == pytest.approx(expect)
    with pytest.raises(ConfigurationError):
        schemes.resolve_force({"kind": "manufactured", "manufactured_id": "mms_b2"})


def test_bootstrap_step_stages() -> None:
    grid, bcs = _periodic()
    state = _random_state(grid, 705)
    u0, v0, w0 = state.u.copy(), state.v.copy(), state.w.copy()
    ctx = schemes.StepContext(grid=grid, bcs=bcs, mask=None, nu=NU, force=schemes.ZERO_FORCE)
    info = schemes.bootstrap_step(state, ctx, DT)
    for arr in (info.u_half, info.v_half, info.w_half, info.phi_half, info.psi):
        assert np.all(np.isfinite(arr))
    assert state.phi is not None
    assert np.all(np.isfinite(state.phi))
    assert state.history_valid
    assert state.conv_prev is not None
    pu, pv, pw, _ = projection.project(u0, v0, w0, grid, bcs, None, 1.0)
    cu, _, _ = convection.convection(pu, pv, pw, grid, bcs)
    np.testing.assert_allclose(state.conv_prev[0], cu, rtol=0, atol=1e-14)
    assert state.t == pytest.approx(DT)
    assert state.step == 1
