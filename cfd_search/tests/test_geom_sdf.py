"""SYS-GEOM-01: SDF nodes evaluate analytic values and gradients."""

import numpy as np
import pytest

from cfd_search.geometry import sdf
from cfd_search.solver.exceptions import ConfigurationError


def _sphere() -> sdf.Resolved:
    return sdf.resolve_sdf({"node": "sphere", "center": [1.0, 2.0, 3.0], "radius": 0.5}, {})


def test_sphere_values_and_gradient() -> None:
    node = _sphere()
    assert sdf.evaluate(node, 1.0, 2.0, 3.0) == pytest.approx(-0.5)
    assert sdf.evaluate(node, 1.5, 2.0, 3.0) == pytest.approx(0.0, abs=1e-15)
    assert sdf.evaluate(node, 2.0, 2.0, 3.0) == pytest.approx(0.5)
    grad, rough = sdf.gradient(node, 2.0, 2.0, 3.0)
    assert grad == pytest.approx((1.0, 0.0, 0.0))
    assert rough is False
    grad, _ = sdf.gradient(node, 1.0, 2.6, 3.0)
    assert grad == pytest.approx((0.0, 1.0, 0.0))
    with pytest.raises(ConfigurationError):
        sdf.gradient(node, 1.0, 2.0, 3.0)


def test_box_values_and_gradient() -> None:
    node = sdf.resolve_sdf(
        {"node": "box", "center": [0.0, 0.0, 0.0], "half_extents": [1.0, 2.0, 3.0]},
        {},
    )
    assert sdf.evaluate(node, 0.0, 0.0, 0.0) == pytest.approx(-1.0)
    assert sdf.evaluate(node, 1.0, 0.0, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert sdf.evaluate(node, 2.0, 0.0, 0.0) == pytest.approx(1.0)
    assert sdf.evaluate(node, 2.0, 3.0, 0.0) == pytest.approx(np.sqrt(2.0))
    grad, rough = sdf.gradient(node, 0.0, 0.0, 0.0)
    assert grad == pytest.approx((1.0, 0.0, 0.0))
    assert rough is False
    grad, rough = sdf.gradient(node, 2.0, 0.0, 0.0)
    assert grad == pytest.approx((1.0, 0.0, 0.0))
    assert rough is False
    _, rough = sdf.gradient(node, 0.0, 0.0, 2.0)
    assert rough is True


def test_plane_values_and_gradient() -> None:
    node = sdf.resolve_sdf(
        {"node": "plane", "point": [0.0, 1.0, 0.0], "normal": [0.0, 1.0, 0.0]},
        {},
    )
    assert sdf.evaluate(node, 5.0, 1.0, -3.0) == pytest.approx(0.0, abs=1e-15)
    assert sdf.evaluate(node, 0.0, 0.0, 0.0) == pytest.approx(-1.0)
    assert sdf.evaluate(node, 0.0, 3.0, 0.0) == pytest.approx(2.0)
    grad, rough = sdf.gradient(node, 9.0, 9.0, 9.0)
    assert grad == pytest.approx((0.0, 1.0, 0.0))
    assert rough is False


def _zcyl() -> sdf.Resolved:
    return sdf.resolve_sdf(
        {
            "node": "finite_cylinder",
            "axis": [0.0, 0.0, 1.0],
            "center": [0.0, 0.0, 0.0],
            "radius": 0.5,
            "half_length": 2.0,
        },
        {},
    )


def test_finite_cylinder_values() -> None:
    node = _zcyl()
    assert sdf.evaluate(node, 0.0, 0.0, 0.0) == pytest.approx(-0.5)
    assert sdf.evaluate(node, 0.5, 0.0, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert sdf.evaluate(node, 1.0, 0.0, 0.0) == pytest.approx(0.5)
    assert sdf.evaluate(node, 0.0, 0.0, 2.0) == pytest.approx(0.0, abs=1e-15)
    assert sdf.evaluate(node, 0.0, 0.0, 3.0) == pytest.approx(1.0)
    assert sdf.evaluate(node, 1.0, 0.0, 3.0) == pytest.approx(np.sqrt(1.25))


def test_finite_cylinder_gradient_matches_numeric() -> None:
    node = _zcyl()
    rng = np.random.default_rng(7)
    for _ in range(40):
        pt = rng.uniform(-2.0, 2.0, size=3)
        if abs(pt[0]) + abs(pt[1]) < 0.05:
            continue
        grad, _ = sdf.gradient(node, *pt)
        num = []
        h = 1e-6
        for axis in range(3):
            fwd = np.array(pt, dtype=float)
            bwd = np.array(pt, dtype=float)
            fwd[axis] += h
            bwd[axis] -= h
            num.append((sdf.evaluate(node, *fwd) - sdf.evaluate(node, *bwd)) / (2.0 * h))
        if np.linalg.norm(num) < 0.5:
            continue
        np.testing.assert_allclose(grad, num, rtol=1e-4, atol=1e-6)


def test_csg_values_and_active_child() -> None:
    union = sdf.resolve_sdf(
        {
            "node": "union",
            "children": [
                {"node": "sphere", "center": [-1.0, 0.0, 0.0], "radius": 0.5},
                {"node": "sphere", "center": [1.0, 0.0, 0.0], "radius": 0.5},
            ],
        },
        {},
    )
    assert sdf.evaluate(union, -1.0, 0.0, 0.0) == pytest.approx(-0.5)
    assert sdf.evaluate(union, 0.0, 0.0, 0.0) == pytest.approx(0.5)
    grad, rough = sdf.gradient(union, 1.2, 0.0, 0.0)
    assert grad == pytest.approx((1.0, 0.0, 0.0))
    assert rough is False
    _, rough = sdf.gradient(union, 0.0, 0.0, 0.0)
    assert rough is True
    inter = sdf.resolve_sdf(
        {
            "node": "intersection",
            "children": [
                {"node": "plane", "point": [0.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]},
                {"node": "plane", "point": [1.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
            ],
        },
        {},
    )
    assert sdf.evaluate(inter, 0.5, 0.0, 0.0) == pytest.approx(-0.5)
    assert sdf.evaluate(inter, 2.0, 0.0, 0.0) == pytest.approx(1.0)
    diff = sdf.resolve_sdf(
        {
            "node": "difference",
            "children": [
                {"node": "sphere", "center": [0.0, 0.0, 0.0], "radius": 1.0},
                {"node": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.5},
            ],
        },
        {},
    )
    assert sdf.evaluate(diff, 0.0, 0.0, 0.0) == pytest.approx(0.5)
    assert sdf.evaluate(diff, 0.75, 0.0, 0.0) == pytest.approx(-0.25)
    assert sdf.evaluate(diff, 2.0, 0.0, 0.0) == pytest.approx(1.0)


def test_parameters_and_rejections() -> None:
    node = sdf.resolve_sdf(
        {
            "node": "sphere",
            "center": [0.0, 0.0, 0.0],
            "radius": {"parameter": "r"},
        },
        {"r": 2.0},
    )
    assert sdf.evaluate(node, 0.0, 0.0, 0.0) == pytest.approx(-2.0)
    with pytest.raises(ConfigurationError):
        sdf.resolve_sdf(
            {
                "node": "sphere",
                "center": [0.0, 0.0, 0.0],
                "radius": {"parameter": "missing"},
            },
            {},
        )
    with pytest.raises(ConfigurationError):
        sdf.resolve_sdf({"node": "torus", "radius": 1.0}, {})
    with pytest.raises(ConfigurationError):
        sdf.resolve_sdf({"node": "union", "children": []}, {})
    assert sdf.resolve_config_geometry({"tier": "none", "sdf": "none"}) is None


def test_evaluate_grid_matches_scalar() -> None:
    node = _zcyl()
    xs = np.linspace(-1.0, 1.0, 5)
    ys = np.linspace(-1.0, 1.0, 4)
    xs2, ys2 = np.meshgrid(xs, ys, indexing="xy")
    vals = sdf.evaluate_grid(node, xs2, ys2, np.zeros_like(xs2))
    assert vals.shape == (4, 5)
    for j in range(4):
        for i in range(5):
            assert vals[j, i] == pytest.approx(
                sdf.evaluate(node, float(xs2[j, i]), float(ys2[j, i]), 0.0)
            )
    gx, gy, gz, rough = sdf.gradient_grid(node, xs2, ys2, np.zeros_like(xs2))
    assert gx.shape == (4, 5) and gy.shape == (4, 5)
    assert gz.shape == (4, 5) and rough.shape == (4, 5)
    assert rough.dtype == bool
