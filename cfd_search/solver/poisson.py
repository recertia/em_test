"""Pressure solvers: separable direct and matrix-free PCG (SPEC S4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, cg

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.solver import laplacian, transforms
from cfd_search.solver.boundary import FIXED_NORMAL_FACE_TYPES, DomainBCs, FaceBC
from cfd_search.solver.exceptions import (
    CompatibilityError,
    ConfigurationError,
    SolverNonConvergenceError,
)
from cfd_search.solver.grid import Grid

LOG = logging.getLogger(__name__)

PRESSURE_RTOL = 1e-10
PRESSURE_MAX_ITER = 2000
_COMPAT_FACTOR = 1e-10
_IMAG_TOL = 1e-9

UStar = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class SolveInfo:
    """Record of the pressure solve actually performed."""

    method: str
    transforms: tuple[str, str, str] | None
    preconditioner: str | None
    iterations: int
    residual: float


def is_separable(grid: Grid, bcs: DomainBCs, mask: SolidInput = None) -> bool:
    """Direct eligibility: empty mask, periodic/Neumann-only axes, no outflow.

    Any Dirichlet pressure axis routes to PCG (Annex A: PCG only).
    """
    if maskmod.has_solid(mask, grid):
        return False
    for _, face in bcs.items():
        if face.face_type == "convective_outflow":
            return False
    for axis in (0, 1, 2):
        try:
            transforms.axis_transform_key(*bcs.axis_pressure_pair(axis))
        except ConfigurationError:
            return False
    return True


def solve_pressure(
    rhs: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput = None,
    *,
    method: str = "auto",
    dt: float | None = None,
    u_star: UStar | None = None,
    max_iter: int = PRESSURE_MAX_ITER,
    rtol: float = PRESSURE_RTOL,
) -> tuple[NDArray[np.float64], SolveInfo]:
    """Solve the pressure Poisson system with S4.5 gauge and compatibility.

    ``max_iter``/``rtol`` default to the frozen contract (2000/1e-10);
    overriding is test-only or sensitivity runs, never production use.
    """
    if rhs.shape != grid.shape_c:
        raise ValueError("right-hand side shape does not match the grid")
    if method not in ("auto", "direct", "pcg"):
        raise ConfigurationError(f"unknown pressure method {method!r}")
    if u_star is not None and dt is None:
        raise ValueError("dt is required with u_star")
    if not rtol > 0.0:
        raise ValueError("rtol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    op = laplacian.LaplacianOp(grid, bcs, mask=mask)
    if method == "direct":
        if not is_separable(grid, bcs, mask):
            raise ConfigurationError("method=direct with a non-separable problem")
        use_direct = True
    elif method == "pcg":
        use_direct = False
    else:
        use_direct = is_separable(grid, bcs, mask)
    labels, ncomp = maskmod.label_components(mask, grid)
    dirichlet = _dirichlet_components(bcs, labels)
    predictions = _flux_predictions(grid, bcs, labels, ncomp, dt, u_star)
    working = _project_rhs(rhs, labels, ncomp, dirichlet, predictions)
    working = working - laplacian.dirichlet_data(grid, bcs)
    if use_direct:
        phi, info = _direct_solve(working, grid, bcs, op)
    else:
        phi, info = _pcg_solve(working, op, max_iter, rtol)
    phi = _apply_gauge(phi, labels, ncomp, dirichlet)
    return phi, info


def _dirichlet_components(bcs: DomainBCs, labels: NDArray[np.int64]) -> set[int]:
    """Fluid components touching a Dirichlet pressure face."""
    found: set[int] = set()
    planes = [
        (bcs.x_min, labels[:, :, 0]),
        (bcs.x_max, labels[:, :, -1]),
        (bcs.y_min, labels[:, 0, :]),
        (bcs.y_max, labels[:, -1, :]),
        (bcs.z_min, labels[0, :, :]),
        (bcs.z_max, labels[-1, :, :]),
    ]
    for face, plane in planes:
        if face.pressure_type == "dirichlet":
            for label in np.unique(plane):
                if label != 0:
                    found.add(int(label))
    return found


def _flux_predictions(
    grid: Grid,
    bcs: DomainBCs,
    labels: NDArray[np.int64],
    ncomp: int,
    dt: float | None,
    u_star: UStar | None,
) -> dict[int, float]:
    """Per-component flux prediction B_c over prescribed + outflow faces (S4.5)."""
    predictions = {label: 0.0 for label in range(1, ncomp + 1)}
    if u_star is None:
        return predictions
    assert dt is not None
    u, v, w = u_star
    if u.shape != grid.shape_u or v.shape != grid.shape_v or w.shape != grid.shape_w:
        raise ValueError("u_star shapes do not match the grid")
    flux = np.zeros(ncomp + 1, dtype=np.float64)
    _accumulate(flux, -u[:, :, 0], labels[:, :, 0], grid.dy * grid.dz, bcs.x_min, ncomp)
    _accumulate(flux, u[:, :, -1], labels[:, :, -1], grid.dy * grid.dz, bcs.x_max, ncomp)
    _accumulate(flux, -v[:, 0, :], labels[:, 0, :], grid.dx * grid.dz, bcs.y_min, ncomp)
    _accumulate(flux, v[:, -1, :], labels[:, -1, :], grid.dx * grid.dz, bcs.y_max, ncomp)
    _accumulate(flux, -w[0, :, :], labels[0, :, :], grid.dx * grid.dy, bcs.z_min, ncomp)
    _accumulate(flux, w[-1, :, :], labels[-1, :, :], grid.dx * grid.dy, bcs.z_max, ncomp)
    counts = np.bincount(labels.ravel(), minlength=ncomp + 1)
    for label in range(1, ncomp + 1):
        volume = float(counts[label]) * grid.dV
        predictions[label] = float(flux[label]) / (dt * volume)
    return predictions


def _accumulate(
    flux: NDArray[np.float64],
    outward: NDArray[np.float64],
    plane_labels: NDArray[np.int64],
    area: float,
    face: FaceBC,
    ncomp: int,
) -> None:
    if face.face_type not in FIXED_NORMAL_FACE_TYPES:
        if face.face_type != "convective_outflow":
            return
    sums = np.bincount(plane_labels.ravel(), weights=(outward * area).ravel(), minlength=ncomp + 1)
    flux += sums


def _project_rhs(
    rhs: NDArray[np.float64],
    labels: NDArray[np.int64],
    ncomp: int,
    dirichlet: set[int],
    predictions: dict[int, float],
) -> NDArray[np.float64]:
    """S4.5 compatibility test with mean subtraction per free component."""
    working = rhs.copy()
    for label in range(1, ncomp + 1):
        if label in dirichlet:
            continue
        cells = labels == label
        mean = float(working[cells].mean())
        inf = float(np.abs(working[cells]).max())
        prediction = predictions[label]
        if abs(mean - prediction) > _COMPAT_FACTOR * max(1.0, inf):
            raise CompatibilityError(
                f"component {label}: mean(rhs)={mean} not attributable (B_c={prediction})"
            )
        working[cells] -= mean
        LOG.info("pressure_rhs_projected mean=%s b_c=%s", mean, prediction)
    return working


def _apply_gauge(
    phi: NDArray[np.float64],
    labels: NDArray[np.int64],
    ncomp: int,
    dirichlet: set[int],
) -> NDArray[np.float64]:
    """Enforce mean(phi) = 0 per component without a Dirichlet face."""
    out = phi.copy()
    for label in range(1, ncomp + 1):
        if label in dirichlet:
            continue
        cells = labels == label
        out[cells] -= out[cells].mean()
    return out


def _direct_solve(
    rhs: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    op: laplacian.LaplacianOp,
) -> tuple[NDArray[np.float64], SolveInfo]:
    keys = (
        transforms.axis_transform_key(*bcs.axis_pressure_pair(0)),
        transforms.axis_transform_key(*bcs.axis_pressure_pair(1)),
        transforms.axis_transform_key(*bcs.axis_pressure_pair(2)),
    )
    forward = transforms.forward_transform(rhs, grid, bcs)
    lam = transforms.eigenvalues_3d(grid, bcs)
    hat = np.zeros_like(forward)
    nonzero = lam != 0.0
    hat[nonzero] = forward[nonzero] / lam[nonzero]
    back = transforms.inverse_transform(hat, grid, bcs)
    if np.iscomplexobj(back):
        scale = float(np.abs(np.real(back)).max())
        imag = float(np.abs(np.imag(back)).max())
        if imag > _IMAG_TOL * max(1.0, scale):
            raise RuntimeError("direct solver left a non-trivial imaginary part")
        phi = np.ascontiguousarray(np.real(back), dtype=np.float64)
    else:
        phi = np.ascontiguousarray(back, dtype=np.float64)
    residual = rhs - op.apply_full(phi)
    norm_res = float(np.linalg.norm(residual.ravel()))
    info = SolveInfo(
        method="direct", transforms=keys, preconditioner=None, iterations=0, residual=norm_res
    )
    return phi, info


def _pcg_solve(
    rhs: NDArray[np.float64],
    op: laplacian.LaplacianOp,
    max_iter: int,
    rtol: float,
) -> tuple[NDArray[np.float64], SolveInfo]:
    fluid = op.fluid
    n = op.n_fluid
    b = rhs[fluid].copy()
    norm_b = float(np.linalg.norm(b))
    phi = np.zeros_like(rhs)
    if norm_b == 0.0:
        info = SolveInfo(
            method="pcg", transforms=None, preconditioner="jacobi", iterations=0, residual=0.0
        )
        return phi, info
    a_op = LinearOperator((n, n), matvec=op.matvec, dtype=np.float64)
    diag = op.diag
    jacobi = np.where(diag != 0.0, 1.0 / np.where(diag != 0.0, diag, 1.0), 1.0)
    m_op = LinearOperator((n, n), matvec=lambda x: jacobi * x, dtype=np.float64)
    count = [0]

    def _callback(_x: NDArray[np.float64]) -> None:
        count[0] += 1

    x, _flag = cg(
        a_op,
        b,
        x0=np.zeros(n, dtype=np.float64),
        rtol=rtol,
        atol=0.0,
        maxiter=max_iter,
        M=m_op,
        callback=_callback,
    )
    true_res = float(np.linalg.norm(b - op.matvec(x)))
    tolerance = rtol * norm_b
    if true_res > tolerance:
        raise SolverNonConvergenceError(
            f"PCG did not converge: residual {true_res} exceeds {tolerance}",
            residual=true_res,
            tolerance=tolerance,
            iterations=count[0],
        )
    phi[fluid] = x
    info = SolveInfo(
        method="pcg",
        transforms=None,
        preconditioner="jacobi",
        iterations=count[0],
        residual=true_res,
    )
    return phi, info
