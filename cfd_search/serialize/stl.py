"""STL surface export: numpy extraction + optional trimesh writer (S7.7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Frozen per-face triangle templates (unit cell, outward winding verified
# by hand via (b-a)x(c-a); iteration order below is [-x,+x,-y,+y,-z,+z]).
_FACE_TRIS: dict[str, list[list[tuple[float, float, float]]]] = {
    "-x": [[(0, 0, 0), (0, 0, 1), (0, 1, 1)], [(0, 0, 0), (0, 1, 1), (0, 1, 0)]],
    "+x": [[(1, 0, 0), (1, 1, 0), (1, 1, 1)], [(1, 0, 0), (1, 1, 1), (1, 0, 1)]],
    "-y": [[(0, 0, 0), (1, 0, 0), (1, 0, 1)], [(0, 0, 0), (1, 0, 1), (0, 0, 1)]],
    "+y": [[(0, 1, 0), (0, 1, 1), (1, 1, 1)], [(0, 1, 0), (1, 1, 1), (1, 1, 0)]],
    "-z": [[(0, 0, 0), (0, 1, 0), (1, 1, 0)], [(0, 0, 0), (1, 1, 0), (1, 0, 0)]],
    "+z": [[(0, 0, 1), (1, 0, 1), (1, 1, 1)], [(0, 0, 1), (1, 1, 1), (0, 1, 1)]],
}
_FACE_ORDER = ("-x", "+x", "-y", "+y", "-z", "+z")


def extract_surface(
    mask: NDArray[np.bool_],
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
) -> tuple[NDArray[np.float64], float, int]:
    """Stair-step surface of solid cells as outward triangles + area.

    ``mask`` is ``True`` = solid on the ``(z, y, x)`` cell grid; faces
    between solid and fluid (or outside the domain) emit quads as two
    triangles. Returns ``(triangles (N,3,3), area, count)``.
    """
    solid = np.asarray(mask, dtype=bool)
    padded = np.pad(solid, 1, mode="constant", constant_values=False)
    ox, oy, oz = origin
    dx, dy, dz = spacing
    tris: list[list[list[float]]] = []
    area = 0.0
    for iz in range(solid.shape[0]):
        for iy in range(solid.shape[1]):
            for ix in range(solid.shape[2]):
                if not solid[iz, iy, ix]:
                    continue
                x0, y0, z0 = ox + ix * dx, oy + iy * dy, oz + iz * dz
                exposed = {
                    "-x": not padded[iz + 1, iy + 1, ix],
                    "+x": not padded[iz + 1, iy + 1, ix + 2],
                    "-y": not padded[iz + 1, iy, ix + 1],
                    "+y": not padded[iz + 1, iy + 2, ix + 1],
                    "-z": not padded[iz, iy + 1, ix + 1],
                    "+z": not padded[iz + 2, iy + 1, ix + 1],
                }
                quad_area = {
                    "-x": dy * dz,
                    "+x": dy * dz,
                    "-y": dx * dz,
                    "+y": dx * dz,
                    "-z": dx * dy,
                    "+z": dx * dy,
                }
                for face in _FACE_ORDER:
                    if not exposed[face]:
                        continue
                    for tri in _FACE_TRIS[face]:
                        tris.append([[x0 + u * dx, y0 + v * dy, z0 + w * dz] for u, v, w in tri])
                    area += quad_area[face]
    return np.array(tris, dtype=np.float64).reshape((-1, 3, 3)), float(area), len(tris)


def write_stl(
    path: str | Path,
    triangles: NDArray[np.float64],
    source: str,
    geometry_tier: str = "none",
) -> Path:
    """Write binary STL + sidecar JSON (needs the trimesh extra)."""
    try:
        import trimesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "STL export needs trimesh (pip install cfd-search[export]); solver unaffected"
        ) from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.Trimesh(
        vertices=np.asarray(triangles, dtype=np.float64).reshape((-1, 3)),
        faces=np.arange(int(np.asarray(triangles).size // 3)).reshape((-1, 3)),
        process=False,
    )
    mesh.merge_vertices()
    mesh.export(target)
    sidecar = Path(str(target) + ".sidecar.json")
    info: dict[str, Any] = {
        "source": source,
        "triangle_count": int(len(mesh.faces)),
        "area": float(mesh.area),
        "units": "m^2",
        "geometry_tier": geometry_tier,
        "surface_representation": "stair_step",
        "trimesh_version": str(trimesh.__version__),
    }
    sidecar.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return target
