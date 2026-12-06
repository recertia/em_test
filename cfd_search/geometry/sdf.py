"""Analytic signed-distance fields for Tier B/C geometry (SPEC S3.3).

Sign convention: negative inside solid. Scalar leaves may be literal
numbers or ``{"parameter": name}`` references resolved against
``geometry.parameters``. Gradients are analytic per leaf and follow the
active child through CSG nodes; ties within 1e-14 resolve to the first
tied child and are marked non-smooth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cfd_search.solver.exceptions import ConfigurationError

TIE_TOL = 1e-14


@dataclass(frozen=True)
class Resolved:
    """A parameter-free SDF tree with plain float data."""

    kind: str
    floats: tuple[float, ...] = ()
    children: tuple[Resolved, ...] = field(default_factory=tuple)


def _scalar(value: Any, params: dict[str, float], path: str) -> float:
    if isinstance(value, dict):
        if set(value) != {"parameter"}:
            raise ConfigurationError(f"{path}: scalar reference must be exactly {{'parameter'}}")
        name = value["parameter"]
        if not isinstance(name, str) or name not in params:
            raise ConfigurationError(f"{path}: unknown parameter {name!r}")
        return float(params[name])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{path}: must be a number")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ConfigurationError(f"{path}: must be finite")
    return result


def _vec3(value: Any, params: dict[str, float], path: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ConfigurationError(f"{path}: must be [x, y, z]")
    parts = tuple(_scalar(v, params, f"{path}[{i}]") for i, v in enumerate(value))
    return parts[0], parts[1], parts[2]


def resolve_sdf(node: Any, params: dict[str, float]) -> Resolved:
    """Resolve ``{"parameter": name}`` leaves against declared values."""
    if not isinstance(node, dict):
        raise ConfigurationError("geometry.sdf: node must be an object")
    kind = node.get("node")
    if kind == "sphere":
        cx, cy, cz = _vec3(node.get("center"), params, "sphere.center")
        radius = _scalar(node.get("radius"), params, "sphere.radius")
        if radius <= 0.0:
            raise ConfigurationError("sphere.radius: must be > 0")
        return Resolved("sphere", (cx, cy, cz, radius))
    if kind == "box":
        cx, cy, cz = _vec3(node.get("center"), params, "box.center")
        extents = node.get("half_extents")
        if not isinstance(extents, list) or len(extents) != 3:
            raise ConfigurationError("box.half_extents: must be [hx, hy, hz]")
        hx = _scalar(extents[0], params, "box.half_extents[0]")
        hy = _scalar(extents[1], params, "box.half_extents[1]")
        hz = _scalar(extents[2], params, "box.half_extents[2]")
        if min(hx, hy, hz) <= 0.0:
            raise ConfigurationError("box.half_extents: must be > 0")
        return Resolved("box", (cx, cy, cz, hx, hy, hz))
    if kind == "plane":
        px, py, pz = _vec3(node.get("point"), params, "plane.point")
        nx, ny, nz = _vec3(node.get("normal"), params, "plane.normal")
        norm = float(np.sqrt(nx * nx + ny * ny + nz * nz))
        if abs(norm - 1.0) > 1e-12:
            raise ConfigurationError("plane.normal: must be a unit vector")
        return Resolved("plane", (px, py, pz, nx, ny, nz))
    if kind == "finite_cylinder":
        ax, ay, az = _vec3(node.get("axis"), params, "finite_cylinder.axis")
        norm = float(np.sqrt(ax * ax + ay * ay + az * az))
        if abs(norm - 1.0) > 1e-12:
            raise ConfigurationError("finite_cylinder.axis: must be a unit vector")
        cx, cy, cz = _vec3(node.get("center"), params, "finite_cylinder.center")
        radius = _scalar(node.get("radius"), params, "finite_cylinder.radius")
        half = _scalar(node.get("half_length"), params, "finite_cylinder.half_length")
        if radius <= 0.0 or half <= 0.0:
            raise ConfigurationError("finite_cylinder.radius/half_length: must be > 0")
        return Resolved("finite_cylinder", (ax, ay, az, cx, cy, cz, radius, half))
    if kind in ("union", "intersection"):
        children = node.get("children")
        if not isinstance(children, list) or len(children) < 2:
            raise ConfigurationError(f"{kind}: needs >= 2 children")
        return Resolved(str(kind), (), tuple(resolve_sdf(child, params) for child in children))
    if kind == "difference":
        children = node.get("children")
        if not isinstance(children, list) or len(children) != 2:
            raise ConfigurationError("difference: needs exactly 2 children")
        return Resolved("difference", (), tuple(resolve_sdf(child, params) for child in children))
    raise ConfigurationError(f"geometry.sdf: unknown node {kind!r}")


def resolve_config_geometry(geometry: dict[str, Any]) -> Resolved | None:
    """Resolve a validated ``geometry`` mapping, or None for ``"none"``."""
    sdf = geometry.get("sdf", "none")
    if sdf == "none":
        return None
    params_cfg = geometry.get("parameters", {})
    params = {name: float(spec["value"]) for name, spec in params_cfg.items()}
    return resolve_sdf(sdf, params)


def _eval_leaf(kind: str, f: tuple[float, ...], x: Any, y: Any, z: Any) -> Any:
    if kind == "sphere":
        cx, cy, cz, radius = f
        return np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) - radius
    if kind == "box":
        cx, cy, cz, hx, hy, hz = f
        qx = np.abs(x - cx) - hx
        qy = np.abs(y - cy) - hy
        qz = np.abs(z - cz) - hz
        outside = np.sqrt(
            np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2
        )
        return outside + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
    if kind == "plane":
        px, py, pz, nx, ny, nz = f
        return (x - px) * nx + (y - py) * ny + (z - pz) * nz
    if kind == "finite_cylinder":
        ax, ay, az, cx, cy, cz, radius, half = f
        dx, dy, dz = x - cx, y - cy, z - cz
        axial = dx * ax + dy * ay + dz * az
        rx, ry, rz = dx - axial * ax, dy - axial * ay, dz - axial * az
        radial = np.sqrt(rx * rx + ry * ry + rz * rz)
        q0 = radial - radius
        q1 = np.abs(axial) - half
        outside = np.sqrt(np.maximum(q0, 0.0) ** 2 + np.maximum(q1, 0.0) ** 2)
        return outside + np.minimum(np.maximum(q0, q1), 0.0)
    raise ConfigurationError(f"unknown leaf node {kind!r}")


def evaluate(node: Resolved, x: float, y: float, z: float) -> float:
    """Scalar SDF value (negative solid)."""
    return float(evaluate_grid(node, x, y, z))


def evaluate_grid(node: Resolved, x: Any, y: Any, z: Any) -> NDArray[np.float64]:
    """Vectorized SDF over broadcastable coordinate arrays."""
    kind = node.kind
    if kind in ("sphere", "box", "plane", "finite_cylinder"):
        return np.asarray(_eval_leaf(kind, node.floats, x, y, z), dtype=np.float64)
    if kind == "union":
        vals = [evaluate_grid(child, x, y, z) for child in node.children]
        return np.asarray(np.minimum.reduce(vals), dtype=np.float64)
    if kind == "intersection":
        vals = [evaluate_grid(child, x, y, z) for child in node.children]
        return np.asarray(np.maximum.reduce(vals), dtype=np.float64)
    if kind == "difference":
        left, right = node.children
        both = np.maximum(evaluate_grid(left, x, y, z), -evaluate_grid(right, x, y, z))
        return np.asarray(both, dtype=np.float64)
    raise ConfigurationError(f"unknown node {kind!r}")


def _leaf_gradient(
    kind: str, f: tuple[float, ...], x: float, y: float, z: float
) -> tuple[tuple[float, float, float], bool]:
    if kind == "sphere":
        cx, cy, cz, _ = f
        dx, dy, dz = x - cx, y - cy, z - cz
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if dist == 0.0:
            raise ConfigurationError("sphere gradient undefined at the centre")
        return (dx / dist, dy / dist, dz / dist), False
    if kind == "plane":
        _, _, _, nx, ny, nz = f
        return (nx, ny, nz), False
    if kind == "box":
        cx, cy, cz, hx, hy, hz = f
        dx, dy, dz = x - cx, y - cy, z - cz
        qx, qy, qz = abs(dx) - hx, abs(dy) - hy, abs(dz) - hz
        ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
        norm = float(np.sqrt(ox * ox + oy * oy + oz * oz))
        if norm > 0.0:
            sx = 1.0 if dx >= 0.0 else -1.0
            sy = 1.0 if dy >= 0.0 else -1.0
            sz = 1.0 if dz >= 0.0 else -1.0
            return (sx * ox / norm, sy * oy / norm, sz * oz / norm), False
        order = sorted(((qx, 0, dx), (qy, 1, dy), (qz, 2, dz)), key=lambda t: (-t[0], t[1]))
        best, axis, delta = order[0]
        tied = sum(1 for q, _, _ in order if abs(q - best) <= TIE_TOL)
        grad = [0.0, 0.0, 0.0]
        grad[axis] = 1.0 if delta >= 0.0 else -1.0
        return (grad[0], grad[1], grad[2]), tied > 1
    if kind == "finite_cylinder":
        ax, ay, az, cx, cy, cz, radius, half = f
        dx, dy, dz = x - cx, y - cy, z - cz
        axial = dx * ax + dy * ay + dz * az
        rx, ry, rz = dx - axial * ax, dy - axial * ay, dz - axial * az
        radial = float(np.sqrt(rx * rx + ry * ry + rz * rz))
        q0 = radial - radius
        q1 = abs(axial) - half
        o0, o1 = max(q0, 0.0), max(q1, 0.0)
        norm = float(np.sqrt(o0 * o0 + o1 * o1))
        sav = 1.0 if axial >= 0.0 else -1.0
        if norm > 0.0:
            if radial == 0.0:
                px, py, pz = _perpendicular(ax, ay, az)
                gx, gy, gz = (o0 / norm) * px, (o0 / norm) * py, (o0 / norm) * pz
            else:
                gx, gy, gz = (
                    (o0 / norm) * rx / radial,
                    (o0 / norm) * ry / radial,
                    (o0 / norm) * rz / radial,
                )
            s = o1 / norm * sav
            return (gx + s * ax, gy + s * ay, gz + s * az), False
        if abs(q0 - q1) <= TIE_TOL:
            first = 0
        else:
            first = 0 if q0 > q1 else 1
        tied = abs(q0 - q1) <= TIE_TOL
        if first == 0:
            if radial == 0.0:
                return _perpendicular(ax, ay, az), tied
            return (rx / radial, ry / radial, rz / radial), tied
        return (sav * ax, sav * ay, sav * az), tied
    raise ConfigurationError(f"unknown leaf node {kind!r}")


def _perpendicular(ax: float, ay: float, az: float) -> tuple[float, float, float]:
    """Deterministic unit vector perpendicular to a unit axis."""
    if abs(ax) <= abs(ay) and abs(ax) <= abs(az):
        inv = float(np.sqrt(ay * ay + az * az))
        return (0.0, -az / inv, ay / inv)
    if abs(ay) <= abs(az):
        inv = float(np.sqrt(ax * ax + az * az))
        return (-az / inv, 0.0, ax / inv)
    inv = float(np.sqrt(ax * ax + ay * ay))
    return (-ay / inv, ax / inv, 0.0)


def gradient(
    node: Resolved, x: float, y: float, z: float
) -> tuple[tuple[float, float, float], bool]:
    """Analytic gradient plus the non-smooth flag (SPEC S3.3 ties)."""
    kind = node.kind
    if kind in ("sphere", "box", "plane", "finite_cylinder"):
        return _leaf_gradient(kind, node.floats, x, y, z)
    if kind == "union":
        vals = [evaluate(child, x, y, z) for child in node.children]
        best = min(vals)
        first = min(i for i, v in enumerate(vals) if abs(v - best) <= TIE_TOL)
        tied = sum(1 for v in vals if abs(v - best) <= TIE_TOL) > 1
        grad, sub = gradient(node.children[first], x, y, z)
        return grad, tied or sub
    if kind == "intersection":
        vals = [evaluate(child, x, y, z) for child in node.children]
        best = max(vals)
        first = min(i for i, v in enumerate(vals) if abs(v - best) <= TIE_TOL)
        tied = sum(1 for v in vals if abs(v - best) <= TIE_TOL) > 1
        grad, sub = gradient(node.children[first], x, y, z)
        return grad, tied or sub
    if kind == "difference":
        left, right = node.children
        va = evaluate(left, x, y, z)
        vb = -evaluate(right, x, y, z)
        if abs(va - vb) <= TIE_TOL:
            grad, _ = gradient(left, x, y, z)
            return grad, True
        if va > vb:
            return gradient(left, x, y, z)
        grad, sub = gradient(right, x, y, z)
        return (-grad[0], -grad[1], -grad[2]), sub
    raise ConfigurationError(f"unknown node {kind!r}")


def gradient_grid(
    node: Resolved, x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized gradient + non-smooth mask over broadcastable arrays."""
    xa, ya, za = np.broadcast_arrays(np.asarray(x), np.asarray(y), np.asarray(z))
    gx = np.zeros(xa.shape, dtype=np.float64)
    gy = np.zeros(xa.shape, dtype=np.float64)
    gz = np.zeros(xa.shape, dtype=np.float64)
    rough = np.zeros(xa.shape, dtype=bool)
    for idx in np.ndindex(xa.shape):
        (ux, uy, uz), flag = gradient(node, float(xa[idx]), float(ya[idx]), float(za[idx]))
        gx[idx], gy[idx], gz[idx] = ux, uy, uz
        rough[idx] = flag
    return gx, gy, gz, rough
