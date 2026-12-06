"""Spatial MMS order (SPEC S13/S14; finest-pair gate >= 1.8).

SYS-MMS-02 (B2) and SYS-MMS-03 (B3) are the M0 exit items. The B1
diffusion-operator check below is supporting M0 coverage for the
assembled Laplacian; SYS-MMS-01 proper (time-integrated B1) and
SYS-MMS-04 (B4) attach to the M1 schemes (SYS-TIME-01).
"""

import math

import numpy as np

from cfd_search.benchmarks import mms
from cfd_search.solver import convection, divgrad, laplacian, projection
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid

GRIDS = [8, 16, 32]
ORDER_GATE = 1.8
TINY = 1e-30


def _grid(n: int) -> tuple[Grid, DomainBCs]:
    grid = Grid(n, n, n, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    return grid, bcs


def _rel_l2(err: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(err.ravel()) / max(np.linalg.norm(ref.ravel()), TINY))


def _orders(errors: list[float]) -> list[float]:
    return [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]


def test_laplacian_mode_accuracy_order() -> None:
    # Supporting M0 coverage, NOT SYS-MMS-01 (which is M1/B1-integrated).
    errors = []
    for n in GRIDS:
        grid, bcs = _grid(n)
        phi, exact = mms.b1_scalar_mode(grid)
        got = laplacian.LaplacianOp(grid, bcs).apply_full(phi)
        errors.append(_rel_l2(got - exact, exact))
    assert _orders(errors)[-1] >= ORDER_GATE


def test_mms02_convection_operator_order() -> None:
    # 2.3 S14: discrete operator vs analytic field directly (no source).
    errors = []
    for n in GRIDS:
        grid, bcs = _grid(n)
        u, v, w = mms.b2_velocity_faces(grid)
        cu, cv, cw = convection.convection(u, v, w, grid, bcs)
        got_u, got_v, got_w = divgrad.to_cell_centres(cu, cv, cw, grid)
        ref_u, ref_v, ref_w = mms.b2_convection_centres(grid)
        err = np.concatenate(
            [(got_u - ref_u).ravel(), (got_v - ref_v).ravel(), (got_w - ref_w).ravel()]
        )
        ref = np.concatenate([ref_u.ravel(), ref_v.ravel(), ref_w.ravel()])
        errors.append(_rel_l2(err, ref))
    assert _orders(errors)[-1] >= ORDER_GATE


def test_mms03_projection_order() -> None:
    vel_errors = []
    psi_errors = []
    for n in GRIDS:
        grid, bcs = _grid(n)
        us, vs, ws = mms.b3_star_faces(grid)
        u, v, w, psi = projection.project(us, vs, ws, grid, bcs, None, dt=0.1)
        got_u, got_v, got_w = divgrad.to_cell_centres(u, v, w, grid)
        ref_u, ref_v, ref_w = mms.b1_velocity_centres(grid, t=0.0)
        err = np.concatenate(
            [(got_u - ref_u).ravel(), (got_v - ref_v).ravel(), (got_w - ref_w).ravel()]
        )
        ref = np.concatenate([ref_u.ravel(), ref_v.ravel(), ref_w.ravel()])
        vel_errors.append(_rel_l2(err, ref))
        q = mms.b3_q_centres(grid)
        psi_scaled = 0.1 * (psi - psi.mean())
        q_gauged = q - q.mean()
        psi_errors.append(_rel_l2(psi_scaled - q_gauged, q_gauged))
    assert _orders(vel_errors)[-1] >= ORDER_GATE
    assert _orders(psi_errors)[-1] >= ORDER_GATE
