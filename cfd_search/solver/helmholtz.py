"""Per-component Helmholtz solves for the ab2-cn predictor (SPEC S5.4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver import transforms
from cfd_search.solver.boundary import (
    DomainBCs,
    FaceBC,
    tangent_index,
    tangential_wall_value,
)
from cfd_search.solver.exceptions import (
    ConfigurationError,
    SolverNonConvergenceError,
)
from cfd_search.solver.grid import Grid

LOG = logging.getLogger(__name__)

HELMHOLTZ_RTOL = 1e-12
HELMHOLTZ_MAX_ITER = 2000
_IMAG_TOL = 1e-9

_NORMAL_AXIS = {"u": 2, "v": 1, "w": 0}
# M4 outlet faces: solved (unknown) with homogeneous Neumann rows.
_OUTLET_FACE_TYPES = frozenset({"convective_outflow", "pressure_outlet"})


@dataclass(frozen=True)
class HelmholtzInfo:
    """Record of the Helmholtz solve actually performed."""

    method: str
    transforms: tuple[str, str, str] | None
    preconditioner: str | None
    iterations: int
    residual: float


class HelmholtzOp:
    """Discrete ``(I - c L_c)`` with ``c = dt*nu/2`` on one staggered grid.

    Unknowns are all faces except prescribed normal planes and closed
    solid faces, whose values fold into the right-hand side. Tangential
    planes stay unknown with Annex E ghost rows (Dirichlet ``[-3,1]``
    plus ``2U_b`` source, homogeneous Neumann ``[-1,1]``). M4 outlet
    faces (convective outflow, pressure outlet) are solved unknowns
    with homogeneous Neumann rows; Tier B closed faces are known zeros
    and Tier C closed faces carry ``solid_values``.
    """

    def __init__(
        self,
        grid: Grid,
        bcs: DomainBCs,
        component: str,
        dt: float,
        nu: float,
        mask: SolidInput = None,
        solid_values: NDArray[np.float64] | None = None,
    ) -> None:
        if component not in ("u", "v", "w"):
            raise ValueError(f"component must be u, v, or w, got {component}")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if nu < 0.0:
            raise ValueError("nu must be nonnegative")
        bcs.validate(grid)
        self._grid = grid
        self._bcs = bcs
        self._component = component
        self._coef = dt / 2.0 * nu
        self._shape = {"u": grid.shape_u, "v": grid.shape_v, "w": grid.shape_w}[component]
        self._normal_axis = _NORMAL_AXIS[component]
        self._closed = self._closed_faces(mask)
        if solid_values is None:
            self._solid_values = np.zeros(self._shape, dtype=np.float64)
        else:
            values = np.asarray(solid_values, dtype=np.float64)
            if values.shape != self._shape:
                raise ValueError("solid_values shape does not match the component grid")
            self._solid_values = values.copy()
            self._solid_values[~self._closed] = 0.0
            normal_faces = self._faces(self._normal_axis)
            if normal_faces[0].face_type == "periodic":
                _plane_view(self._solid_values, self._normal_axis, -1)[:] = _plane_view(
                    self._solid_values, self._normal_axis, 0
                )
        self._unknown = self._unknown_mask()
        normal_faces = self._faces(self._normal_axis)
        self._periodic_normal = normal_faces[0].face_type == "periodic"
        self._duplicate = np.zeros(self._shape, dtype=bool)
        if self._periodic_normal:
            _plane_view(self._duplicate, self._normal_axis, -1)[:] = True
        self._n = int(self._unknown.sum())
        if self._n == 0:
            raise ConfigurationError("no unknown faces")
        index = np.full(self._shape, -1, dtype=np.int64)
        index[self._unknown] = np.arange(self._n, dtype=np.int64)
        self._index = index
        self._diag, self._neighbours, self._weights, self._bc = self._assemble(index)

    @property
    def n_unknowns(self) -> int:
        return self._n

    @property
    def unknown(self) -> NDArray[np.bool_]:
        """Unknown-face mask (excludes prescribed normal planes and solids)."""
        return self._unknown.copy()

    @property
    def closed(self) -> NDArray[np.bool_]:
        """Closed-face mask (Tier B/C solid faces on this component)."""
        return self._closed.copy()

    @property
    def solid_values(self) -> NDArray[np.float64]:
        """Known values on closed faces (Tier B zeros, Tier C IB data)."""
        return self._solid_values.copy()

    @property
    def diag(self) -> NDArray[np.float64]:
        """Diagonal over unknowns (Jacobi preconditioner source)."""
        return self._diag.copy()

    @property
    def bc_rhs(self) -> NDArray[np.float64]:
        """Folded boundary-data contribution over unknowns."""
        return self._bc.copy()

    def _faces(self, axis: int) -> tuple[FaceBC, FaceBC]:
        pairs = {
            2: (self._bcs.x_min, self._bcs.x_max),
            1: (self._bcs.y_min, self._bcs.y_max),
            0: (self._bcs.z_min, self._bcs.z_max),
        }
        return pairs[axis]

    def _closed_faces(self, mask: SolidInput) -> NDArray[np.bool_]:
        """Per-component closed faces; periodic seams OR-ed either side."""
        if self._component == "u":
            closed = maskmod.face_solid_u(mask, self._grid).copy()
        elif self._component == "v":
            closed = maskmod.face_solid_v(mask, self._grid).copy()
        else:
            closed = maskmod.face_solid_w(mask, self._grid).copy()
        faces = self._faces(self._normal_axis)
        if faces[0].face_type == "periodic":
            seam = _plane_view(closed, self._normal_axis, 0) | _plane_view(
                closed, self._normal_axis, -1
            )
            _plane_view(closed, self._normal_axis, 0)[:] = seam
            _plane_view(closed, self._normal_axis, -1)[:] = seam
        return closed

    def _unknown_mask(self) -> NDArray[np.bool_]:
        known = np.ones(self._shape, dtype=bool)
        faces = self._faces(self._normal_axis)
        if faces[0].face_type == "periodic":
            # Duplicate seam face: identified with plane 0 (the same face).
            # Keeping both as unknowns wraps a 9-node ring over 8 cells,
            # whose O(1/h) seam truncation diverges under refinement.
            _plane_view(known, self._normal_axis, -1)[:] = False
        else:
            for face, index in ((faces[0], 0), (faces[1], -1)):
                if face.face_type in _OUTLET_FACE_TYPES:
                    continue
                _plane_view(known, self._normal_axis, index)[:] = False
        known[self._closed] = False
        return known

    def _assemble(
        self, index: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.float64],
        tuple[NDArray[np.int64], ...],
        tuple[float, ...],
        NDArray[np.float64],
    ]:
        spacings = {0: self._grid.dz, 1: self._grid.dy, 2: self._grid.dx}
        lap = np.zeros(self._shape, dtype=np.float64)
        data = np.zeros(self._shape, dtype=np.float64)
        neighbours: list[NDArray[np.int64]] = []
        weights: list[float] = []
        for axis in (0, 1, 2):
            inv = 1.0 / spacings[axis] ** 2
            lo, hi = self._faces(axis)
            periodic = lo.face_type == "periodic"
            lap -= 2.0 * inv
            if axis == self._normal_axis:
                if not periodic:
                    self._normal_edge(lap, data, axis, 0, lo, inv)
                    self._normal_edge(lap, data, axis, -1, hi, inv)
            elif not periodic:
                self._tangential_edge(lap, data, axis, 0, lo, inv)
                self._tangential_edge(lap, data, axis, -1, hi, inv)
            self._fold_closed(data, axis, inv, periodic, axis == self._normal_axis)
            backward = np.roll(index, 1, axis=axis)
            forward = np.roll(index, -1, axis=axis)
            if not periodic:
                _plane_view(backward, axis, 0)[:] = -1
                _plane_view(forward, axis, -1)[:] = -1
            elif axis == self._normal_axis:
                # Identified seam: plane 0 wraps to plane N-1, closing the
                # correct N-node periodic ring (plane N excluded).
                _plane_view(backward, axis, 0)[:] = _plane_view(index, axis, -2)
                _plane_view(forward, axis, -2)[:] = _plane_view(index, axis, 0)
            neighbours.extend([backward, forward])
            weights.extend([-self._coef * inv, -self._coef * inv])
        diag = 1.0 - self._coef * lap[self._unknown]
        bc = self._coef * data[self._unknown]
        return diag.copy(), tuple(neighbours), tuple(weights), bc.copy()

    def _normal_edge(
        self,
        lap: NDArray[np.float64],
        data: NDArray[np.float64],
        axis: int,
        index: int,
        face: FaceBC,
        inv: float,
    ) -> None:
        if face.face_type in _OUTLET_FACE_TYPES:
            _plane_view(lap, axis, index)[:] += inv
            return
        adjacent = 1 if index == 0 else -2
        plane_closed = _plane_view(self._closed, axis, index)
        known = np.where(plane_closed, 0.0, _normal_value(face))
        _plane_view(data, axis, adjacent)[:] += known * inv

    def _fold_closed(
        self, data: NDArray[np.float64], axis: int, inv: float, periodic: bool, is_normal: bool
    ) -> None:
        vals = np.where(self._closed, self._solid_values, 0.0)
        if axis == 0:
            data[1:, :, :] += vals[:-1, :, :] * inv
            data[:-1, :, :] += vals[1:, :, :] * inv
            if periodic:
                if is_normal:
                    data[0, :, :] += vals[-2, :, :] * inv
                else:
                    data[0, :, :] += vals[-1, :, :] * inv
                    data[-1, :, :] += vals[0, :, :] * inv
        elif axis == 1:
            data[:, 1:, :] += vals[:, :-1, :] * inv
            data[:, :-1, :] += vals[:, 1:, :] * inv
            if periodic:
                if is_normal:
                    data[:, 0, :] += vals[:, -2, :] * inv
                else:
                    data[:, 0, :] += vals[:, -1, :] * inv
                    data[:, -1, :] += vals[:, 0, :] * inv
        else:
            data[:, :, 1:] += vals[:, :, :-1] * inv
            data[:, :, :-1] += vals[:, :, 1:] * inv
            if periodic:
                if is_normal:
                    data[:, :, 0] += vals[:, :, -2] * inv
                else:
                    data[:, :, 0] += vals[:, :, -1] * inv
                    data[:, :, -1] += vals[:, :, 0] * inv

    def _tangential_edge(
        self,
        lap: NDArray[np.float64],
        data: NDArray[np.float64],
        axis: int,
        index: int,
        face: FaceBC,
        inv: float,
    ) -> None:
        if face.face_type == "slip" or face.face_type in _OUTLET_FACE_TYPES:
            _plane_view(lap, axis, index)[:] += inv
            return
        ub = tangential_wall_value(face, tangent_index(self._component, axis))
        _plane_view(lap, axis, index)[:] -= inv
        _plane_view(data, axis, index)[:] += 2.0 * ub * inv

    def matvec(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the Helmholtz matrix to an unknown-face vector."""
        if x.shape != (self._n,):
            raise ValueError("vector length does not match unknown count")
        padded = np.zeros(self._n + 1, dtype=np.float64)
        padded[: self._n] = x
        y = self._diag * x
        for neighbours, weight in zip(self._neighbours, self._weights):
            # Invalid entries hold -1, which reads the padded zero.
            y += padded[neighbours[self._unknown]] * weight
        return y

    def to_csr(self) -> sparse.csr_matrix:
        """Assembled sparse form of the identical operator."""
        rows: list[NDArray[np.int64]] = [np.arange(self._n, dtype=np.int64)]
        cols: list[NDArray[np.int64]] = [np.arange(self._n, dtype=np.int64)]
        data: list[NDArray[np.float64]] = [self._diag.copy()]
        base = np.arange(self._n, dtype=np.int64)
        for neighbours, weight in zip(self._neighbours, self._weights):
            flat = neighbours[self._unknown]
            valid = flat >= 0
            rows.append(base[valid])
            cols.append(flat[valid])
            data.append(np.full(int(valid.sum()), weight, dtype=np.float64))
        coo = sparse.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self._n, self._n),
        )
        return coo.tocsr()

    def apply_full(self, phi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply to a full-size field.

        NaN on wall-excluded faces; periodic duplicate faces are filled
        from plane 0 (the same face, hence the same value).
        """
        if phi.shape != self._shape:
            raise ValueError("field shape does not match the component grid")
        out = np.full(self._shape, np.nan, dtype=np.float64)
        out[self._unknown] = self.matvec(phi[self._unknown]) - self._bc
        if self._periodic_normal:
            _plane_view(out, self._normal_axis, -1)[:] = _plane_view(out, self._normal_axis, 0)
        return out

    def apply_laplacian_full(self, phi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Component Laplacian recovered from the Helmholtz splitting.

        With ``H = I - cL`` assembled as ``matvec - bc`` (the folded
        data moves to the right-hand side at solve time), the full
        Laplacian (matrix plus boundary data) is ``(x - H(x))/c``. NaN on
        wall-excluded faces; periodic duplicate faces are filled from
        plane 0. The Helmholtz operator carries no Laplacian content when
        ``nu`` is zero; callers scale the viscous term by ``nu`` and must
        skip the evaluation in that case.
        """
        if phi.shape != self._shape:
            raise ValueError("field shape does not match the component grid")
        if self._coef == 0.0:
            raise ValueError("component Laplacian is undefined for nu = 0")
        out = np.full(self._shape, np.nan, dtype=np.float64)
        x = phi[self._unknown]
        out[self._unknown] = (x - self.matvec(x) + self._bc) / self._coef
        if self._periodic_normal:
            _plane_view(out, self._normal_axis, -1)[:] = _plane_view(out, self._normal_axis, 0)
        return out


@overload
def _plane_view(a: NDArray[np.float64], axis: int, index: int) -> NDArray[np.float64]: ...


@overload
def _plane_view(a: NDArray[np.int64], axis: int, index: int) -> NDArray[np.int64]: ...


@overload
def _plane_view(a: NDArray[np.bool_], axis: int, index: int) -> NDArray[np.bool_]: ...


def _plane_view(a: NDArray[Any], axis: int, index: int) -> NDArray[Any]:
    if axis == 0:
        return a[index, :, :]
    if axis == 1:
        return a[:, index, :]
    return a[:, :, index]


def _normal_value(face: FaceBC) -> float:
    if face.face_type in ("prescribed_velocity", "uniform_inflow"):
        return face.normal_value
    return 0.0


def _direct_keys(
    bcs: DomainBCs, component: str, mask: SolidInput, grid: Grid
) -> tuple[str, str, str] | None:
    """Per-axis direct keys in (x, y, z) order, or None for PCG."""
    if maskmod.has_solid(mask, grid):
        return None
    normal = _NORMAL_AXIS[component]
    pairs = {
        2: (bcs.x_min, bcs.x_max),
        1: (bcs.y_min, bcs.y_max),
        0: (bcs.z_min, bcs.z_max),
    }
    keys: dict[int, str] = {}
    for axis in (0, 1, 2):
        lo, hi = pairs[axis]
        if lo.face_type == "periodic":
            keys[axis] = "fft"
        elif axis != normal and lo.face_type == "slip" and hi.face_type == "slip":
            keys[axis] = "dct"
        else:
            return None
    return (keys[2], keys[1], keys[0])


def _direct_solve(
    rhs: NDArray[np.float64],
    grid: Grid,
    component: str,
    coef: float,
    keys: tuple[str, str, str],
) -> NDArray[np.float64]:
    shape = {"u": grid.shape_u, "v": grid.shape_v, "w": grid.shape_w}[component]
    normal = _NORMAL_AXIS[component]
    key_of = {2: keys[0], 1: keys[1], 0: keys[2]}
    cut = normal if key_of[normal] == "fft" else None
    kept = [slice(None), slice(None), slice(None)]
    if cut is not None:
        kept[cut] = slice(0, -1)
    spacings = (grid.dz, grid.dy, grid.dx)
    pairs = {"fft": ("periodic", "periodic"), "dct": ("neumann", "neumann")}
    ordered = ((2, keys[0]), (1, keys[1]), (0, keys[2]))
    work: transforms.RealOrComplex = np.ascontiguousarray(rhs[tuple(kept)], dtype=np.float64)
    for array_axis, key in ordered:
        work = transforms.forward_axis(work, key, array_axis)
    total = np.zeros(work.shape, dtype=np.float64)
    for array_axis, key in ordered:
        lo, hi = pairs[key]
        eigen = transforms.axis_eigenvalues(work.shape[array_axis], spacings[array_axis], lo, hi)
        broadcast = [1, 1, 1]
        broadcast[array_axis] = -1
        total = total + eigen.reshape(broadcast)
    hat = work / (1.0 - coef * total)
    back: transforms.RealOrComplex = hat
    for array_axis, key in ordered:
        back = transforms.inverse_axis(back, key, array_axis)
    if np.iscomplexobj(back):
        scale = float(np.abs(np.real(back)).max())
        imag = float(np.abs(np.imag(back)).max())
        if imag > _IMAG_TOL * max(1.0, scale):
            raise RuntimeError("direct solver left a non-trivial imaginary part")
        back = np.ascontiguousarray(np.real(back), dtype=np.float64)
    else:
        back = np.ascontiguousarray(back, dtype=np.float64)
    out = np.zeros(shape, dtype=np.float64)
    out[tuple(kept)] = back
    if cut is not None:
        _plane_view(out, cut, -1)[:] = _plane_view(out, cut, 0)
    return np.ascontiguousarray(out, dtype=np.float64)


def _fill_excluded(
    sol: NDArray[np.float64],
    bcs: DomainBCs,
    component: str,
    closed: NDArray[np.bool_],
    solid_values: NDArray[np.float64],
) -> NDArray[np.float64]:
    normal = _NORMAL_AXIS[component]
    pairs = {
        2: (bcs.x_min, bcs.x_max),
        1: (bcs.y_min, bcs.y_max),
        0: (bcs.z_min, bcs.z_max),
    }
    lo, hi = pairs[normal]
    if lo.face_type == "periodic":
        _plane_view(sol, normal, -1)[:] = _plane_view(sol, normal, 0)
    else:
        for face, index in ((lo, 0), (hi, -1)):
            if face.face_type in _OUTLET_FACE_TYPES:
                continue
            _plane_view(sol, normal, index)[:] = _normal_value(face)
    sol[closed] = solid_values[closed]
    return sol


def helmholtz_solve(
    rhs: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    component: str,
    dt: float,
    nu: float,
    mask: SolidInput = None,
    *,
    method: str = "auto",
    max_iter: int = HELMHOLTZ_MAX_ITER,
    solid_values: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], HelmholtzInfo]:
    """Solve ``(I - dt*nu/2 L_c) x = rhs`` on one staggered grid.

    ``max_iter`` defaults to the frozen contract (2000); overriding it is
    test-only for failure-mode tests and never production use.
    ``solid_values`` carries Tier C known values on closed faces.
    """
    shape = {"u": grid.shape_u, "v": grid.shape_v, "w": grid.shape_w}.get(component)
    if shape is None or rhs.shape != shape:
        raise ValueError("right-hand side shape does not match the component grid")
    if method not in ("auto", "direct", "pcg"):
        raise ConfigurationError(f"unknown Helmholtz method {method!r}")
    op = HelmholtzOp(grid, bcs, component, dt, nu, mask=mask, solid_values=solid_values)
    keys = _direct_keys(bcs, component, mask, grid)
    if method == "direct":
        if keys is None:
            raise ConfigurationError("method=direct with non-direct-eligible Helmholtz problem")
        use_direct = True
    elif method == "pcg":
        use_direct = False
    else:
        use_direct = keys is not None
    target = rhs[op.unknown] + op.bc_rhs
    norm_target = float(np.linalg.norm(target))
    if norm_target == 0.0:
        sol = _fill_excluded(
            np.zeros(shape, dtype=np.float64), bcs, component, op.closed, op.solid_values
        )
        info = HelmholtzInfo(
            method="direct" if use_direct else "pcg",
            transforms=keys if use_direct else None,
            preconditioner=None if use_direct else "jacobi",
            iterations=0,
            residual=0.0,
        )
        return sol, info
    if use_direct:
        assert keys is not None
        sol = _direct_solve(rhs, grid, component, dt / 2.0 * nu, keys)
        sol = _fill_excluded(sol, bcs, component, op.closed, op.solid_values)
        residual = rhs - op.apply_full(sol)
        norm_res = float(np.linalg.norm(residual[op.unknown]))
        info = HelmholtzInfo(
            method="direct", transforms=keys, preconditioner=None, iterations=0, residual=norm_res
        )
        return sol, info
    n = op.n_unknowns
    a_op = LinearOperator((n, n), matvec=op.matvec, dtype=np.float64)
    jacobi = 1.0 / op.diag
    m_op = LinearOperator((n, n), matvec=lambda x: jacobi * x, dtype=np.float64)
    count = [0]

    def _callback(_x: NDArray[np.float64]) -> None:
        count[0] += 1

    x, _flag = cg(
        a_op,
        target,
        x0=np.zeros(n, dtype=np.float64),
        rtol=HELMHOLTZ_RTOL,
        atol=0.0,
        maxiter=max_iter,
        M=m_op,
        callback=_callback,
    )
    true_res = float(np.linalg.norm(target - op.matvec(x)))
    tolerance = HELMHOLTZ_RTOL * norm_target
    if true_res > tolerance:
        raise SolverNonConvergenceError(
            f"PCG did not converge: residual {true_res} exceeds {tolerance}",
            residual=true_res,
            tolerance=tolerance,
            iterations=count[0],
        )
    sol = np.zeros(shape, dtype=np.float64)
    sol[op.unknown] = x
    sol = _fill_excluded(sol, bcs, component, op.closed, op.solid_values)
    info = HelmholtzInfo(
        method="pcg",
        transforms=None,
        preconditioner="jacobi",
        iterations=count[0],
        residual=true_res,
    )
    return sol, info
