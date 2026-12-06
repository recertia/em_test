"""Array-based solid masking and fluid-component labelling (SPEC S3.3, S4.5).

Two forms travel through ``mask`` parameters: the plain array form
(``SolidMask``) and the precomputed Tier B/C container (``SolidGeometry``,
built once per run from the SDF). Both honour the same cell rule; the
container additionally carries the full face rule (either neighbour
solid OR ``SDF(face) < 0``) and cached component labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry.sdf import Resolved
from cfd_search.solver.grid import Grid

SolidMask = NDArray[np.bool_] | None


@dataclass(frozen=True)
class SolidGeometry:
    """Precomputed Tier B/C solid description (one build per run)."""

    cells: NDArray[np.bool_]
    closed_u: NDArray[np.bool_]
    closed_v: NDArray[np.bool_]
    closed_w: NDArray[np.bool_]
    labels: NDArray[np.int64]
    ncomp: int


SolidInput = SolidMask | SolidGeometry


def has_solid(mask: SolidInput, grid: Grid) -> bool:
    """True when any solid cell is present (either mask form)."""
    if mask is None:
        return False
    if isinstance(mask, SolidGeometry):
        if mask.cells.shape != grid.shape_c:
            raise ValueError("solid mask shape does not match the grid")
        return bool(mask.cells.any())
    solid = np.asarray(mask, dtype=bool)
    if solid.shape != grid.shape_c:
        raise ValueError("solid mask shape does not match the grid")
    return bool(solid.any())


def as_solid(mask: SolidInput, grid: Grid) -> NDArray[np.bool_]:
    """Normalize ``None`` to an all-fluid mask; validate shape otherwise."""
    if mask is None:
        return np.zeros(grid.shape_c, dtype=bool)
    if isinstance(mask, SolidGeometry):
        if mask.cells.shape != grid.shape_c:
            raise ValueError("solid mask shape does not match the grid")
        return mask.cells
    solid = np.asarray(mask, dtype=bool)
    if solid.shape != grid.shape_c:
        raise ValueError("solid mask shape does not match the grid")
    return solid


def count_fluid(mask: SolidInput, grid: Grid) -> int:
    """Number of fluid-active (non-solid) cells."""
    solid = as_solid(mask, grid)
    return int(solid.size - np.count_nonzero(solid))


def label_components(mask: SolidInput, grid: Grid) -> tuple[NDArray[np.int64], int]:
    """Label 6-connected fluid components; solids stay 0 (SPEC S4.5)."""
    if isinstance(mask, SolidGeometry):
        if mask.cells.shape != grid.shape_c:
            raise ValueError("solid mask shape does not match the grid")
        return mask.labels, mask.ncomp
    solid = as_solid(mask, grid)
    structure = ndimage.generate_binary_structure(3, 1)
    labels: NDArray[np.int64]
    count: int
    labels, count = ndimage.label(~solid, structure=structure)
    return labels.astype(np.int64), int(count)


def face_solid_u(mask: SolidInput, grid: Grid) -> NDArray[np.bool_]:
    """Closed u-faces: either adjacent cell solid (Tier B array rule)."""
    if isinstance(mask, SolidGeometry):
        return mask.closed_u
    solid = as_solid(mask, grid)
    closed = np.zeros(grid.shape_u, dtype=bool)
    closed[:, :, 0] = solid[:, :, 0]
    closed[:, :, -1] = solid[:, :, -1]
    closed[:, :, 1:-1] = solid[:, :, :-1] | solid[:, :, 1:]
    return closed


def face_solid_v(mask: SolidInput, grid: Grid) -> NDArray[np.bool_]:
    """Closed v-faces: either adjacent cell solid (Tier B array rule)."""
    if isinstance(mask, SolidGeometry):
        return mask.closed_v
    solid = as_solid(mask, grid)
    closed = np.zeros(grid.shape_v, dtype=bool)
    closed[:, 0, :] = solid[:, 0, :]
    closed[:, -1, :] = solid[:, -1, :]
    closed[:, 1:-1, :] = solid[:, :-1, :] | solid[:, 1:, :]
    return closed


def face_solid_w(mask: SolidInput, grid: Grid) -> NDArray[np.bool_]:
    """Closed w-faces: either adjacent cell solid (Tier B array rule)."""
    if isinstance(mask, SolidGeometry):
        return mask.closed_w
    solid = as_solid(mask, grid)
    closed = np.zeros(grid.shape_w, dtype=bool)
    closed[0, :, :] = solid[0, :, :]
    closed[-1, :, :] = solid[-1, :, :]
    closed[1:-1, :, :] = solid[:-1, :, :] | solid[1:, :, :]
    return closed


def mask_from_sdf(node: Resolved, grid: Grid) -> NDArray[np.bool_]:
    """Tier B stair-step cells: solid iff ``SDF(centre) < 0`` (S3.3B)."""
    zc, yc, xc = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    values = sdfmod.evaluate_grid(node, xc, yc, zc)
    return np.asarray(values < 0.0, dtype=bool)


def tierb_from_sdf(node: Resolved, grid: Grid) -> SolidGeometry:
    """Full Tier B build: cells, SDF-aware faces, cached components.

    Faces close when either neighbour cell is solid OR ``SDF(face) < 0``
    (SPEC S3.3B); components use 6-connectivity over fluid cells.
    """
    cells = mask_from_sdf(node, grid)
    closed_u = face_solid_u(cells, grid)
    zu, yu, xu = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_faces, indexing="ij")
    closed_u |= sdfmod.evaluate_grid(node, xu, yu, zu) < 0.0
    closed_v = face_solid_v(cells, grid)
    zv, yv, xv = np.meshgrid(grid.z_centres, grid.y_faces, grid.x_centres, indexing="ij")
    closed_v |= sdfmod.evaluate_grid(node, xv, yv, zv) < 0.0
    closed_w = face_solid_w(cells, grid)
    zw, yw, xw = np.meshgrid(grid.z_faces, grid.y_centres, grid.x_centres, indexing="ij")
    closed_w |= sdfmod.evaluate_grid(node, xw, yw, zw) < 0.0
    structure = ndimage.generate_binary_structure(3, 1)
    labels: NDArray[np.int64]
    count: int
    labels, count = ndimage.label(~cells, structure=structure)
    labels = labels.astype(np.int64)
    return SolidGeometry(
        cells=cells,
        closed_u=np.ascontiguousarray(closed_u),
        closed_v=np.ascontiguousarray(closed_v),
        closed_w=np.ascontiguousarray(closed_w),
        labels=np.ascontiguousarray(labels),
        ncomp=int(count),
    )
