"""Assembled seven-point pressure Laplacian (SPEC S3.1, S4.4, Annex A)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid


class LaplacianOp:
    """Seven-point Laplacian assembled on fluid-active cells only.

    Boundary rows match the Annex A eigen-decomposition: periodic wraps,
    Neumann reflects (diagonal ``-1/h^2``), Dirichlet uses the true
    ghost point (diagonal ``-3/h^2`` homogeneous; inhomogeneous data
    enters through :func:`dirichlet_data`). Faces closed by solids use the
    Neumann treatment so fluid components keep their nullspace for the
    S4.5 gauge. Solid cells never receive an identity equation: the
    unknown vector holds fluid cells only.
    """

    def __init__(self, grid: Grid, bcs: DomainBCs, mask: SolidInput = None) -> None:
        bcs.validate(grid)
        self._grid = grid
        self._bcs = bcs
        solid = maskmod.as_solid(mask, grid)
        fluid = ~solid
        self._fluid = fluid
        index = np.full(grid.shape_c, -1, dtype=np.int64)
        index[fluid] = np.arange(int(fluid.sum()), dtype=np.int64)
        self._index = index
        self._n = int(fluid.sum())
        if self._n == 0:
            raise ConfigurationError("no fluid-active cells")
        self._diag_full = self._assemble_diagonal(grid, bcs, solid)
        self._neighbours, self._inv_h2 = self._assemble_neighbours(grid, bcs, index)
        self._diag = self._diag_full[fluid].copy()

    @property
    def n_fluid(self) -> int:
        return self._n

    @property
    def fluid(self) -> NDArray[np.bool_]:
        """Fluid-active cell mask."""
        return self._fluid.copy()

    @property
    def diag(self) -> NDArray[np.float64]:
        """Diagonal over fluid cells (Jacobi preconditioner source)."""
        return self._diag.copy()

    def matvec(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the Laplacian to a fluid-cell vector."""
        if x.shape != (self._n,):
            raise ValueError("vector length does not match fluid cell count")
        padded = np.zeros(self._n + 1, dtype=np.float64)
        padded[: self._n] = x
        y = self._diag * x
        for neighbours, inv_h2 in zip(self._neighbours, self._inv_h2):
            # Invalid entries hold -1, which reads the padded zero.
            y += padded[neighbours[self._fluid]] * inv_h2
        return y

    def apply_full(self, phi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply to a full-size field; solid entries read and write zero."""
        if phi.shape != self._grid.shape_c:
            raise ValueError("field shape does not match the grid")
        out = np.zeros(self._grid.shape_c, dtype=np.float64)
        out[self._fluid] = self.matvec(phi[self._fluid])
        return out

    def to_csr(self) -> sparse.csr_matrix:
        """Assembled sparse form of the identical operator."""
        rows: list[NDArray[np.int64]] = [np.arange(self._n, dtype=np.int64)]
        cols: list[NDArray[np.int64]] = [np.arange(self._n, dtype=np.int64)]
        data: list[NDArray[np.float64]] = [self._diag.copy()]
        base = np.arange(self._n, dtype=np.int64)
        for neighbours, inv_h2 in zip(self._neighbours, self._inv_h2):
            flat = neighbours[self._fluid]
            valid = flat >= 0
            rows.append(base[valid])
            cols.append(flat[valid])
            data.append(np.full(int(valid.sum()), inv_h2, dtype=np.float64))
        coo = sparse.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self._n, self._n),
        )
        return coo.tocsr()

    @staticmethod
    def _assemble_diagonal(
        grid: Grid, bcs: DomainBCs, solid: NDArray[np.bool_]
    ) -> NDArray[np.float64]:
        ix2 = 1.0 / grid.dx**2
        iy2 = 1.0 / grid.dy**2
        iz2 = 1.0 / grid.dz**2
        diag = np.full(grid.shape_c, -2.0 * (ix2 + iy2 + iz2), dtype=np.float64)
        px = bcs.x_min.face_type == "periodic"
        py = bcs.y_min.face_type == "periodic"
        pz = bcs.z_min.face_type == "periodic"
        # Neighbouring solid cells close the face (Neumann treatment).
        diag[:, :, 1:] += np.where(solid[:, :, :-1], ix2, 0.0)
        diag[:, :, :-1] += np.where(solid[:, :, 1:], ix2, 0.0)
        diag[:, 1:, :] += np.where(solid[:, :-1, :], iy2, 0.0)
        diag[:, :-1, :] += np.where(solid[:, 1:, :], iy2, 0.0)
        diag[1:, :, :] += np.where(solid[:-1, :, :], iz2, 0.0)
        diag[:-1, :, :] += np.where(solid[1:, :, :], iz2, 0.0)
        # Domain boundaries: periodic wraps (mask-aware below), Neumann
        # reflects (+1/h^2), true-ghost Dirichlet tightens (-1/h^2).
        LaplacianOp._edge_diagonal(
            diag, solid, bcs.x_min.pressure_type, bcs.x_max.pressure_type, 2, ix2, px
        )
        LaplacianOp._edge_diagonal(
            diag, solid, bcs.y_min.pressure_type, bcs.y_max.pressure_type, 1, iy2, py
        )
        LaplacianOp._edge_diagonal(
            diag, solid, bcs.z_min.pressure_type, bcs.z_max.pressure_type, 0, iz2, pz
        )
        diag[solid] = 0.0
        return diag

    @staticmethod
    def _edge_diagonal(
        diag: NDArray[np.float64],
        solid: NDArray[np.bool_],
        lo_type: str,
        hi_type: str,
        axis: int,
        inv_h2: float,
        periodic: bool,
    ) -> None:
        if periodic:
            # A wrapped solid neighbour closes the face.
            if axis == 2:
                diag[:, :, 0] += np.where(solid[:, :, -1], inv_h2, 0.0)
                diag[:, :, -1] += np.where(solid[:, :, 0], inv_h2, 0.0)
            elif axis == 1:
                diag[:, 0, :] += np.where(solid[:, -1, :], inv_h2, 0.0)
                diag[:, -1, :] += np.where(solid[:, 0, :], inv_h2, 0.0)
            else:
                diag[0, :, :] += np.where(solid[-1, :, :], inv_h2, 0.0)
                diag[-1, :, :] += np.where(solid[0, :, :], inv_h2, 0.0)
            return
        if lo_type == "neumann":
            _add_plane(diag, axis, 0, inv_h2)
        elif lo_type == "dirichlet":
            _add_plane(diag, axis, 0, -inv_h2)
        if hi_type == "neumann":
            _add_plane(diag, axis, -1, inv_h2)
        elif hi_type == "dirichlet":
            _add_plane(diag, axis, -1, -inv_h2)

    @staticmethod
    def _assemble_neighbours(
        grid: Grid, bcs: DomainBCs, index: NDArray[np.int64]
    ) -> tuple[tuple[NDArray[np.int64], ...], tuple[float, ...]]:
        px = bcs.x_min.face_type == "periodic"
        py = bcs.y_min.face_type == "periodic"
        pz = bcs.z_min.face_type == "periodic"
        west = np.full(grid.shape_c, -1, dtype=np.int64)
        west[:, :, 1:] = index[:, :, :-1]
        east = np.full(grid.shape_c, -1, dtype=np.int64)
        east[:, :, :-1] = index[:, :, 1:]
        if px:
            west[:, :, 0] = index[:, :, -1]
            east[:, :, -1] = index[:, :, 0]
        south = np.full(grid.shape_c, -1, dtype=np.int64)
        south[:, 1:, :] = index[:, :-1, :]
        north = np.full(grid.shape_c, -1, dtype=np.int64)
        north[:, :-1, :] = index[:, 1:, :]
        if py:
            south[:, 0, :] = index[:, -1, :]
            north[:, -1, :] = index[:, 0, :]
        bottom = np.full(grid.shape_c, -1, dtype=np.int64)
        bottom[1:, :, :] = index[:-1, :, :]
        top = np.full(grid.shape_c, -1, dtype=np.int64)
        top[:-1, :, :] = index[1:, :, :]
        if pz:
            bottom[0, :, :] = index[-1, :, :]
            top[-1, :, :] = index[0, :, :]
        ix2 = 1.0 / grid.dx**2
        iy2 = 1.0 / grid.dy**2
        iz2 = 1.0 / grid.dz**2
        return (west, east, south, north, bottom, top), (ix2, ix2, iy2, iy2, iz2, iz2)


def dirichlet_data(grid: Grid, bcs: DomainBCs) -> NDArray[np.float64]:
    """Inhomogeneous Dirichlet face data as a right-hand-side shift (M4).

    Assembled rows are homogeneous; a face value ``g`` contributes
    ``+2g/h^2`` to its row, so the homogeneous system solves
    ``rhs - dirichlet_data(grid, bcs)``.
    """
    out = np.zeros(grid.shape_c, dtype=np.float64)
    pairs = (
        (bcs.x_min, bcs.x_max, 2, grid.dx),
        (bcs.y_min, bcs.y_max, 1, grid.dy),
        (bcs.z_min, bcs.z_max, 0, grid.dz),
    )
    for lo, hi, axis, h in pairs:
        inv = 1.0 / h**2
        if lo.pressure_type == "dirichlet" and lo.pressure_value != 0.0:
            _add_plane(out, axis, 0, 2.0 * lo.pressure_value * inv)
        if hi.pressure_type == "dirichlet" and hi.pressure_value != 0.0:
            _add_plane(out, axis, -1, 2.0 * hi.pressure_value * inv)
    return out


def _add_plane(diag: NDArray[np.float64], axis: int, index: int, value: float) -> None:
    if axis == 0:
        diag[index, :, :] += value
    elif axis == 1:
        diag[:, index, :] += value
    else:
        diag[:, :, index] += value
