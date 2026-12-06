"""Physics deep-dive demo: verification-grade diagnostics from CLI.

Runs entirely from the command line::

    uv run python scripts/demo_physics.py

Stages: MMS spatial order, convection energy conservation, Taylor-Green
energy-budget closure, turbulence energy spectrum with Parseval check,
Q-criterion vortex census, and Poiseuille wall shear vs analytic.
Exits 0 only if every check passes.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent

from cfd_search import runner  # noqa: E402
from cfd_search.benchmarks import (  # noqa: E402
    mms,
    poiseuille,  # noqa: E402
    tgv,
)
from cfd_search.serialize import features  # noqa: E402
from cfd_search.serialize.config import validate_config  # noqa: E402
from cfd_search.solver import (  # noqa: E402
    convection,
    divgrad,
    invariants,  # noqa: E402
    laplacian,
)
from cfd_search.solver.boundary import DomainBCs, FaceBC  # noqa: E402
from cfd_search.solver.grid import Grid  # noqa: E402
from cfd_search.solver.state import SimState  # noqa: E402

STAGES: list[tuple[str, str, float]] = []


def _banner(title: str) -> None:
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}", flush=True)


def _record(name: str, detail: str, seconds: float) -> None:
    STAGES.append((name, detail, seconds))
    print(f"  -> {detail} ({seconds:.1f}s)", flush=True)


def _rel_l2(err: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(err.ravel()) / max(np.linalg.norm(ref.ravel()), 1e-30))


def stage_mms_order() -> None:
    _banner("[1/6] Verification - MMS Laplacian mode converges 2nd order")
    start = time.perf_counter()
    errors = []
    for n in (8, 16, 32):
        grid = Grid(n, n, n, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi, 0.0, 2.0 * math.pi)
        bcs = DomainBCs.periodic_box()
        bcs.validate(grid)
        phi, exact = mms.b1_scalar_mode(grid)
        got = laplacian.LaplacianOp(grid, bcs).apply_full(phi)
        errors.append(_rel_l2(got - exact, exact))
    order = math.log2(errors[1] / errors[2])
    assert order >= 1.8, (errors, order)
    _record(
        "MMS order",
        f"errors {[f'{e:.2e}' for e in errors]}, order {order:.2f}",
        time.perf_counter() - start,
    )


def _div_free_field(grid: Grid, seed: int) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    ax = rng.standard_normal((nz + 1, ny + 1, nx)) * 0.1
    ay = rng.standard_normal((nz + 1, ny, nx + 1)) * 0.1
    az = rng.standard_normal((nz, ny + 1, nx + 1)) * 0.1
    ay[:, :, 0] = ay[:, :, -1] = 0.5 * (ay[:, :, 0] + ay[:, :, -1])
    az[:, :, 0] = az[:, :, -1] = 0.5 * (az[:, :, 0] + az[:, :, -1])
    ax[:, 0, :] = ax[:, -1, :] = 0.5 * (ax[:, 0, :] + ax[:, -1, :])
    az[:, 0, :] = az[:, -1, :] = 0.5 * (az[:, 0, :] + az[:, -1, :])
    ax[0, :, :] = ax[-1, :, :] = 0.5 * (ax[0, :, :] + ax[-1, :, :])
    ay[0, :, :] = ay[-1, :, :] = 0.5 * (ay[0, :, :] + ay[-1, :, :])
    u = (az[:, 1:, :] - az[:, :-1, :]) / grid.dy - (ay[1:, :, :] - ay[:-1, :, :]) / grid.dz
    v = (ax[1:, :, :] - ax[:-1, :, :]) / grid.dz - (az[:, :, 1:] - az[:, :, :-1]) / grid.dx
    w = (ay[:, :, 1:] - ay[:, :, :-1]) / grid.dx - (ax[:, 1:, :] - ax[:, :-1, :]) / grid.dy
    return u, v, w


def stage_skew_symmetry() -> None:
    _banner("[2/6] Energy conservation - convection is skew-symmetric")
    start = time.perf_counter()
    grid = Grid(12, 12, 12, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    u, v, w = _div_free_field(grid, 400)
    assert float(np.abs(divgrad.divergence(u, v, w, grid)).max()) <= 1e-12
    cu, cv, cw = convection.convection(u, v, w, grid, bcs)
    skew = divgrad.inner_product_faces(u, cu, v, cv, w, cw, grid)
    assert abs(skew) <= 1e-11, skew
    _record(
        "Skew-symmetry",
        f"<u,C(u)> = {skew:.2e} (convection moves, never makes, energy)",
        time.perf_counter() - start,
    )


def _run_tgv() -> tuple[Any, Grid, list[tuple[float, float]]]:
    cfg = tgv.build_config(32, t_end=0.5)
    validated = validate_config(cfg)
    samples: list[tuple[float, float]] = []

    def _hook(state: Any, grid: Grid, _step: int, sim_time: float) -> None:
        del _step
        samples.append((sim_time, invariants.specific_ke(state.u, state.v, state.w, grid)))

    result = runner.run(validated, boundary_hook=_hook)
    assert result.outcome == "completed", result.outcome
    samples.append(
        (
            result.state.t,
            invariants.specific_ke(result.state.u, result.state.v, result.state.w, validated.grid),
        )
    )
    return result.state, validated.grid, samples


def stage_energy_budget() -> None:
    _banner("[3/6] Energy budget - dKE/dt balances dissipation")
    start = time.perf_counter()
    cfg = tgv.build_config(32, t_end=0.5)
    validated = validate_config(cfg)
    series: list[tuple[float, float, float]] = []

    def _hook(state: Any, grid: Grid, _step: int, sim_time: float) -> None:
        del _step
        ke = invariants.specific_ke(state.u, state.v, state.w, grid)
        _, vort = features.q_criterion(state, grid, DomainBCs.periodic_box())
        series.append((sim_time, ke, 0.01 * float((vort * vort).mean())))

    result = runner.run(validated, boundary_hook=_hook)
    assert result.outcome == "completed", result.outcome
    times = np.array([s for s, _, _ in series])
    kes = np.array([k for _, k, _ in series])
    eps = np.array([e for _, _, e in series])
    rate = -(kes[-1] - kes[0]) / (times[-1] - times[0])
    mean_eps = float(np.trapezoid(eps, times) / (times[-1] - times[0]))
    closure = abs(rate - mean_eps) / mean_eps
    assert closure < 0.15, (rate, mean_eps)
    _record(
        "Energy budget",
        f"-dE/dt={rate:.4e} vs mean eps={mean_eps:.4e} (rel diff {closure:.2%})",
        time.perf_counter() - start,
    )


def stage_spectrum() -> None:
    _banner("[4/6] Turbulence spectrum - shell-averaged E(k) + Parseval")
    start = time.perf_counter()
    state, grid, _ = _run_tgv()
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    n = grid.nx
    uh = np.fft.fftn(uc)
    vh = np.fft.fftn(vc)
    wh = np.fft.fftn(wc)
    kx = np.fft.fftfreq(n, d=1.0 / n)
    kxx, kyy, kzz = np.meshgrid(kx, kx, kx, indexing="ij")
    shells = np.rint(np.sqrt(kxx * kxx + kyy * kyy + kzz * kzz)).astype(int)
    power = (np.abs(uh) ** 2 + np.abs(vh) ** 2 + np.abs(wh) ** 2) / n**6
    ke_direct = invariants.specific_ke(state.u, state.v, state.w, grid)
    assert abs(0.5 * float(power.sum()) - ke_direct) / ke_direct <= 1e-10
    rows = []
    for k in range(0, 13):
        rows.append(f"k={k:2d} E={0.5 * float(power[shells == k].sum()):.3e}")
    peak = int(np.argmax([0.5 * float(power[shells == k].sum()) for k in range(1, 13)]) + 1)
    print("   " + "  ".join(rows[:7]), flush=True)
    print("   " + "  ".join(rows[7:]), flush=True)
    _record(
        "Spectrum",
        f"Parseval exact; energy peak at k={peak}; KE={ke_direct:.4f}",
        time.perf_counter() - start,
    )


def stage_vortices() -> None:
    _banner("[5/6] Vortex census - Q-criterion structures + circulation")
    start = time.perf_counter()
    state, grid, _ = _run_tgv()
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    qfield, _ = features.q_criterion(state, grid, bcs)
    found = features.extract_vortices(state, grid, bcs, q_threshold=0.4 * float(qfield.max()))
    assert len(found) >= 1
    total_gamma = sum(v["circulation"] for v in found)
    c0 = found[0]["centroid"]
    noun = "structure" if len(found) == 1 else "structures"
    _record(
        "Vortices",
        f"{len(found)} {noun}, total circulation {total_gamma:.4f}, "
        f"first centroid ({c0[0]:.2f},{c0[1]:.2f},{c0[2]:.2f})",
        time.perf_counter() - start,
    )


def stage_wall_shear() -> None:
    _banner("[6/6] Wall shear - 3-point stencil vs analytic Poiseuille")
    start = time.perf_counter()
    raw = (REPO / "configs" / "golden" / "g02_poiseuille_64_ab2-cn.json").read_text(
        encoding="utf-8"
    )
    grid = validate_config(json.loads(raw)).grid
    u, v, w = poiseuille.analytic_faces(grid)
    state = SimState(u=u, v=v, w=w, phi=np.zeros(grid.shape_c))
    wall = FaceBC(face_type="no_slip", pressure_type="neumann")
    per = FaceBC(face_type="periodic", pressure_type="periodic")
    bcs = DomainBCs(x_min=per, x_max=per, y_min=wall, y_max=wall, z_min=per, z_max=per)
    bcs.validate(grid)
    entries = features.wall_shear_walls(state, grid, bcs, 0.01)
    assert len(entries) == 2
    for entry in entries:
        assert abs(abs(entry["tau"]) - 0.02) / 0.02 < 1e-9, entry
    _record(
        "Wall shear",
        f"tau={entries[0]['tau']:.6f} vs analytic 0.02 (rel err <1e-9)",
        time.perf_counter() - start,
    )


def main() -> int:
    overall = time.perf_counter()
    print("cfd-search physics deep-dive demo", flush=True)
    stage_mms_order()
    stage_skew_symmetry()
    stage_energy_budget()
    stage_spectrum()
    stage_vortices()
    stage_wall_shear()
    total = time.perf_counter() - overall
    print(f"\n{'=' * 64}\nDEMO PASS - {len(STAGES)} stages in {total:.1f}s", flush=True)
    for name, detail, seconds in STAGES:
        print(f"  [{seconds:6.1f}s] {name}: {detail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
