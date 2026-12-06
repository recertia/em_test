"""Cylinder benchmark mechanics: config, init, surface, forces, St (S15.3)."""

from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.benchmarks import cylinder
from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry import tierc as tierc_mod
from cfd_search.serialize.config import validate_config
from cfd_search.solver import divgrad
from cfd_search.solver.grid import Grid


def test_build_config_validates() -> None:
    cfg = cylinder.build_config()
    validated = validate_config(cfg)
    assert validated.grid.nx == 420
    assert validated.grid.ny == 200
    assert validated.grid.nz == 8
    assert validated.config["limits"]["max_cells"] == 420 * 200 * 8
    assert validated.config["geometry"]["tier"] == "C"
    faces = validated.config["boundary_conditions"]
    assert faces["x_min"]["type"] == "uniform_inflow"
    assert faces["x_max"]["type"] == "convective_outflow"
    assert faces["y_min"]["type"] == "slip"
    assert faces["z_min"]["type"] == "periodic"


def test_build_config_sensitivity_grid() -> None:
    cfg = cylinder.build_config(n_per_d=28)
    validated = validate_config(cfg)
    assert (validated.grid.nx, validated.grid.ny, validated.grid.nz) == (588, 280, 8)


def _small(tier: str = "C", t_end: float = 0.2) -> dict[str, Any]:
    return cylinder.build_config(n_per_d=4, t_end=t_end, seed=0, tier=tier)


def test_small_init_projects_and_resets() -> None:
    validated = validate_config(_small())
    mask = runner.build_mask(validated)
    state = runner.build_initial_state(validated)
    assert state.phi is not None
    assert float(np.abs(state.u[:, :, 0] - 1.0).max()) == 0.0
    assert float(np.abs(state.u[maskmod.face_solid_u(mask, validated.grid)]).max()) == 0.0
    div = divgrad.divergence(state.u, state.v, state.w, validated.grid, mask=mask)
    fluid = ~maskmod.as_solid(mask, validated.grid)
    assert float(np.abs(div[fluid]).max()) < 1e-6


def test_perturbation_rms_and_divergence_free() -> None:
    validated = validate_config(_small())
    grid = validated.grid
    mask = runner.build_mask(validated)
    pu, pv, pw = cylinder.perturbation(grid, validated.bcs, mask, seed=3)
    uc, vc, wc = divgrad.to_cell_centres(pu, pv, pw, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    rms = float(np.sqrt((uc[fluid] ** 2 + vc[fluid] ** 2 + wc[fluid] ** 2).mean()))
    assert rms == pytest.approx(1e-3, rel=0.05)
    pu2, _, _ = cylinder.perturbation(grid, validated.bcs, mask, seed=4)
    assert float(np.abs(pu - pu2).max()) > 0.0


def test_surface_area_converges_to_pi_d_l() -> None:
    areas = []
    for n in (20, 40):
        grid = Grid(n, n, 4, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0)
        node = sdfmod.resolve_sdf(cylinder.cylinder_sdf(), {})
        cells = maskmod.mask_from_sdf(node, grid)
        ghost = tierc_mod.build_ghosts(node, grid, cells)
        mesh = cylinder.SurfaceMesh(grid, node, ghost, cells)
        assert mesh.count > 0
        areas.append(mesh.total_area())
    exact = np.pi * 1.0 * 1.0
    assert abs(areas[1] - exact) / exact < 0.02
    assert abs(areas[1] - exact) < abs(areas[0] - exact)


def test_uniform_flow_has_zero_lift_by_symmetry() -> None:
    grid = Grid(24, 24, 4, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf(cylinder.cylinder_sdf(), {})
    cells = maskmod.mask_from_sdf(node, grid)
    ghost = tierc_mod.build_ghosts(node, grid, cells)
    mesh = cylinder.SurfaceMesh(grid, node, ghost, cells)
    uc = np.ones(grid.shape_c)
    vc = np.zeros(grid.shape_c)
    wc = np.zeros(grid.shape_c)
    phi = np.zeros(grid.shape_c)
    fx, fy, fz = cylinder.integrate_forces(mesh, uc, vc, wc, phi, ghost, 1.0, 0.01)
    assert np.isfinite(fx) and fx > 0.0
    assert abs(fy) <= 1e-8 * max(1.0, abs(fx))
    assert abs(fz) <= 1e-8 * max(1.0, abs(fx))


def test_analyse_window_recovers_synthetic_strouhal() -> None:
    t = np.arange(0.0, 160.0, 0.025)
    cl = 0.5 * np.sin(2.0 * np.pi * 0.17 * t) + 0.01
    cd = 1.35 + 0.02 * np.sin(2.0 * np.pi * 0.34 * t)
    result = cylinder.analyse_window(t, cd, cl)
    assert result.st == pytest.approx(0.17, rel=0.02)
    assert result.cycles >= 10
    assert result.cd_mean == pytest.approx(1.35, rel=0.01)
    assert result.freq_zero_crossing == pytest.approx(0.17, rel=0.05)


def test_analyse_window_counts_cycles() -> None:
    t = np.arange(0.0, 60.0, 0.05)
    cl = np.sin(2.0 * np.pi * 0.1 * t)
    result = cylinder.analyse_window(t, np.ones_like(t), cl, t_start=50.0)
    assert result.cycles < 10


def test_tierb_small_run_completes() -> None:
    result = runner.run(_small(tier="B"))
    assert result.outcome == "completed"
    assert result.steps_taken >= 1


def test_tierc_small_run_completes_with_ib() -> None:
    result = runner.run(_small(tier="C"))
    assert result.outcome == "completed"
    assert result.steps_taken >= 1
    validated = validate_config(_small(tier="C"))
    ghost = runner.build_ghost(validated, runner.build_mask(validated))
    assert ghost is not None
    mu, _, _ = tierc_mod.ib_masks(ghost)
    assert bool(mu.any())
    assert float(np.abs(result.state.u[mu]).max()) > 0.0
