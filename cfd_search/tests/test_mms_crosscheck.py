"""Annex B independent cross-check: sympy + complex-step/FD (SPEC S14).

Sympy re-derives every manufactured derivative, eigenvalue, decay rate,
and source. Residuals use complex-step differentiation for first
derivatives and eighth-order finite differences for second derivatives,
per the S14 allowance (second derivatives cannot reach 1e-10 by
complex-step in double precision).
"""

import math
from typing import Any

import numpy as np
import pytest
import sympy as sp

from cfd_search.benchmarks import mms
from cfd_search.solver.grid import Grid

N = 8
TWO_PI = 2.0 * math.pi
SYM_TOL = 1e-12
RES_TOL = 1e-10
FD_H = 0.03
FD8 = np.array([-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560])


def _grid() -> Grid:
    return Grid(N, N, N, 0.0, TWO_PI, 0.0, TWO_PI, 0.0, TWO_PI)


def _symbols() -> Any:
    return sp.symbols("x y z t nu")


def test_b1_sympy_eigenvalue_and_sampling() -> None:
    x, y, z, _, _ = _symbols()
    u = sp.sin(x) * sp.cos(y) * sp.cos(z)
    v = -sp.cos(x) * sp.sin(y) * sp.cos(z)
    for comp in (u, v):
        lap = sp.diff(comp, x, 2) + sp.diff(comp, y, 2) + sp.diff(comp, z, 2)
        assert sp.simplify(lap / comp) == -3
    grid = _grid()
    u_num = sp.lambdify((x, y, z), u, "numpy")
    v_num = sp.lambdify((x, y, z), v, "numpy")
    gu, gv, gw = mms.b1_velocity_faces(grid, t=0.0)
    assert gu.shape == grid.shape_u
    for arr, fun, xs, ys, zs in (
        (gu, u_num, grid.x_faces, grid.y_centres, grid.z_centres),
        (gv, v_num, grid.x_centres, grid.y_faces, grid.z_centres),
    ):
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        assert float(np.abs(arr - fun(xx, yy, zz)).max()) <= SYM_TOL
    assert float(np.abs(gw).max()) == 0.0


def test_b2_sympy_convection() -> None:
    x, y, z, _, _ = _symbols()
    u = sp.sin(x) * sp.cos(y)
    v = -sp.cos(x) * sp.sin(y)
    w = sp.Rational(1, 4) * sp.cos(x) * sp.sin(y)
    assert sp.simplify(sp.diff(u, x) + sp.diff(v, y) + sp.diff(w, z)) == 0
    cx = u * sp.diff(u, x) + v * sp.diff(u, y) + w * sp.diff(u, z)
    cy = u * sp.diff(v, x) + v * sp.diff(v, y) + w * sp.diff(v, z)
    cz = u * sp.diff(w, x) + v * sp.diff(w, y) + w * sp.diff(w, z)
    grid = _grid()
    zz, yy, xx = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    ref_u, ref_v, ref_w = mms.b2_convection_centres(grid)
    for ref, expr in ((ref_u, cx), (ref_v, cy), (ref_w, cz)):
        fun = sp.lambdify((x, y, z), expr, "numpy")
        assert float(np.abs(ref - fun(xx, yy, zz)).max()) <= SYM_TOL


def test_b3_sympy_gradient() -> None:
    x, y, z, _, _ = _symbols()
    q = sp.Rational(1, 10) * sp.sin(x) * sp.sin(y) * sp.sin(z)
    grid = _grid()
    us, vs, ws = mms.b3_star_faces(grid)
    u0, v0, w0 = mms.b1_velocity_faces(grid, t=0.0)
    cases = (
        (us - u0, sp.diff(q, x), grid.x_faces, grid.y_centres, grid.z_centres),
        (vs - v0, sp.diff(q, y), grid.x_centres, grid.y_faces, grid.z_centres),
        (ws - w0, sp.diff(q, z), grid.x_centres, grid.y_centres, grid.z_faces),
    )
    for arr, expr, xs, ys, zs in cases:
        fun = sp.lambdify((x, y, z), expr, "numpy")
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        assert float(np.abs(arr - fun(xx, yy, zz)).max()) <= SYM_TOL


def test_b4_rate_sympy() -> None:
    x, y, z, t, nu = _symbols()
    decay = sp.exp(-3 * nu * t)
    u = decay * sp.sin(x) * sp.cos(y) * sp.cos(z)
    v = decay * -sp.cos(x) * sp.sin(y) * sp.cos(z)
    for comp in (u, v):
        lap = sp.diff(comp, x, 2) + sp.diff(comp, y, 2) + sp.diff(comp, z, 2)
        assert sp.simplify(sp.diff(comp, t) - nu * lap) == 0


def _points() -> np.ndarray:
    rng = np.random.default_rng(12345)
    return rng.random((100, 3)) * TWO_PI


def _b2_u(x: complex, y: complex, z: complex) -> complex:
    del z
    return complex(np.sin(x) * np.cos(y))


def _b2_v(x: complex, y: complex, z: complex) -> complex:
    del z
    return complex(-np.cos(x) * np.sin(y))


def _b2_w(x: complex, y: complex, z: complex) -> complex:
    del z
    return complex(0.25 * np.cos(x) * np.sin(y))


def _b3_us(x: complex, y: complex, z: complex) -> complex:
    return complex(np.sin(x) * np.cos(y) * np.cos(z) + 0.1 * np.cos(x) * np.sin(y) * np.sin(z))


def _b3_vs(x: complex, y: complex, z: complex) -> complex:
    return complex(-np.cos(x) * np.sin(y) * np.cos(z) + 0.1 * np.sin(x) * np.cos(y) * np.sin(z))


def _b3_ws(x: complex, y: complex, z: complex) -> complex:
    return complex(0.1 * np.sin(x) * np.sin(y) * np.cos(z))


def test_b2_complex_step() -> None:
    h = 1e-20
    worst = 0.0
    for px, py, pz in _points():
        dudx = _b2_u(px + 1j * h, py, pz).imag / h
        dudy = _b2_u(px, py + 1j * h, pz).imag / h
        dvdx = _b2_v(px + 1j * h, py, pz).imag / h
        dvdy = _b2_v(px, py + 1j * h, pz).imag / h
        dwdx = _b2_w(px + 1j * h, py, pz).imag / h
        dwdy = _b2_w(px, py + 1j * h, pz).imag / h
        uv = float(_b2_u(px, py, pz).real)
        vv = float(_b2_v(px, py, pz).real)
        cx = uv * dudx + vv * dudy
        cy = uv * dvdx + vv * dvdy
        cz = uv * dwdx + vv * dwdy
        worst = max(
            worst,
            abs(cx - 0.5 * math.sin(2 * px)),
            abs(cy - 0.5 * math.sin(2 * py)),
            abs(cz + 0.125 * math.sin(2 * py)),
        )
    assert worst <= RES_TOL


def test_b3_complex_step() -> None:
    h = 1e-20
    worst = 0.0
    for px, py, pz in _points():
        div = (
            _b3_us(px + 1j * h, py, pz).imag / h
            + _b3_vs(px, py + 1j * h, pz).imag / h
            + _b3_ws(px, py, pz + 1j * h).imag / h
        )
        expected = -0.3 * math.sin(px) * math.sin(py) * math.sin(pz)
        worst = max(worst, abs(div - expected))
    assert worst <= RES_TOL


def test_b1_sympy_source() -> None:
    x, y, z, _, _ = _symbols()
    u = sp.sin(x) * sp.cos(y) * sp.cos(z)
    v = -sp.cos(x) * sp.sin(y) * sp.cos(z)
    cx = u * sp.diff(u, x) + v * sp.diff(u, y)
    cy = u * sp.diff(v, x) + v * sp.diff(v, y)
    hand_x = sp.sin(x) * sp.cos(x) * sp.cos(z) ** 2
    hand_y = sp.sin(y) * sp.cos(y) * sp.cos(z) ** 2
    assert sp.simplify(cx - hand_x) == 0
    assert sp.simplify(cy - hand_y) == 0
    grid = _grid()
    fx, fy, fz = mms.b1_source_faces(grid, 0.0, mms.NU_MMS)
    for arr, expr, xs, ys, zs in (
        (fx, hand_x, grid.x_faces, grid.y_centres, grid.z_centres),
        (fy, hand_y, grid.x_centres, grid.y_faces, grid.z_centres),
    ):
        fun = sp.lambdify((x, y, z), expr, "numpy")
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        assert float(np.abs(arr - fun(xx, yy, zz)).max()) <= SYM_TOL
    assert float(np.abs(fz).max()) == 0.0


def _b1_ut(x: float, y: float, z: float, t: float, comp: int) -> float:
    nu = mms.NU_MMS
    decay = math.exp(-3.0 * nu * t)
    if comp == 0:
        base = math.sin(x) * math.cos(y) * math.cos(z)
    else:
        base = -math.cos(x) * math.sin(y) * math.cos(z)
    return -3.0 * nu * base * decay


def _b1_mode(x: complex, y: complex, z: complex, t: float, comp: int) -> complex:
    nu = mms.NU_MMS
    decay = math.exp(-3.0 * nu * t)
    if comp == 0:
        return complex(decay * np.sin(x) * np.cos(y) * np.cos(z))
    return complex(-decay * np.cos(x) * np.sin(y) * np.cos(z))


def _b1_source_hand(x: float, y: float, z: float, t: float, comp: int) -> float:
    nu = mms.NU_MMS
    decay = math.exp(-6.0 * nu * t)
    if comp == 0:
        return decay * math.sin(x) * math.cos(x) * math.cos(z) ** 2
    return decay * math.sin(y) * math.cos(y) * math.cos(z) ** 2


def test_b1_source_residual() -> None:
    nu = mms.NU_MMS
    t = 0.35
    h = 1e-20
    worst = 0.0
    for px, py, pz in _points():
        conv = []
        for comp in (0, 1):
            u = _b1_mode(px, py, pz, t, 0)
            v = _b1_mode(px, py, pz, t, 1)
            dud = _b1_mode(px + 1j * h, py, pz, t, comp).imag / h
            dvd = _b1_mode(px, py + 1j * h, pz, t, comp).imag / h
            conv.append(float(u.real) * dud + float(v.real) * dvd)
        for comp, con in enumerate(conv):
            lap = 0.0
            for axis in range(3):
                vals = []
                for off in range(-4, 5):
                    pt = [px, py, pz]
                    pt[axis] += off * FD_H
                    vals.append(_b1_mode(pt[0], pt[1], pt[2], t, comp).real)
                lap += float(np.dot(FD8, np.array(vals))) / FD_H**2
            base = [px, py, pz]
            residual = (
                _b1_ut(base[0], base[1], base[2], t, comp)
                + con
                - nu * lap
                - _b1_source_hand(base[0], base[1], base[2], t, comp)
            )
            worst = max(worst, abs(residual))
    assert worst <= RES_TOL


@pytest.mark.parametrize("case", ["B1", "B4"])
def test_diffusion_residual_eighth_order(case: str) -> None:
    nu = mms.NU_MMS
    decay = math.exp(-3.0 * nu * 1.0)
    worst = 0.0
    for px, py, pz in _points():
        u0 = math.sin(px) * math.cos(py) * math.cos(pz)
        v0 = -math.cos(px) * math.sin(py) * math.cos(pz)
        for base, comp in ((u0, 0), (v0, 1)):
            lap = 0.0
            for axis in range(3):
                vals = []
                for off in range(-4, 5):
                    pt = [px, py, pz]
                    pt[axis] += off * FD_H
                    x, y, z = pt
                    vals.append(
                        math.sin(x) * math.cos(y) * math.cos(z)
                        if comp == 0
                        else -math.cos(x) * math.sin(y) * math.cos(z)
                    )
                lap += float(np.dot(FD8, np.array(vals))) / FD_H**2
            residual = -3.0 * nu * base * decay - nu * lap * decay
            worst = max(worst, abs(residual))
    assert worst <= RES_TOL
    assert case in ("B1", "B4")
