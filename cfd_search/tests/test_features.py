"""M2 feature extraction: Q-vortices, shear, integrals, residuals (S7.4)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cfd_search.benchmarks import poiseuille
from cfd_search.serialize import features, jschema
from cfd_search.serialize.config import validate_config
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

GOLDEN = Path(__file__).resolve().parents[2] / "configs" / "golden"


def _b1_state() -> tuple[Grid, SimState]:
    from cfd_search.benchmarks import mms

    grid = Grid(8, 8, 8, 0.0, 6.283185307179586, 0.0, 6.283185307179586, 0.0, 6.283185307179586)
    u, v, w = mms.b1_velocity_faces(grid, 0.0)
    return grid, SimState(u=u, v=v, w=w, phi=np.zeros(grid.shape_c))


def test_q_vortices_found_on_b1() -> None:
    grid, state = _b1_state()
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    found = features.extract_vortices(state, grid, bcs, q_threshold=0.1)
    assert len(found) >= 1
    for vortex in found:
        assert vortex["volume"] > 0.0
        assert vortex["max_q"] >= 0.1
        assert all(0.0 <= c <= 6.283185307179586 for c in vortex["centroid"])
    assert any(v["circulation"] > 0.0 for v in found)


def test_wall_shear_matches_poiseuille() -> None:
    raw = (GOLDEN / "g02_poiseuille_64_ab2-cn.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    grid = validate_config(obj).grid
    u, v, w = poiseuille.analytic_faces(grid)
    state = SimState(u=u, v=v, w=w, phi=np.zeros(grid.shape_c))
    walls = features.wall_shear_walls(state, grid, DomainBCs.periodic_box(), mu=0.01)
    assert walls == []
    from cfd_search.solver.boundary import FaceBC

    wall = FaceBC(
        face_type="no_slip",
        normal_value=0.0,
        tangential_values=(0.0, 0.0),
        pressure_type="neumann",
        pressure_value=0.0,
    )
    per = FaceBC(
        face_type="periodic",
        normal_value=0.0,
        tangential_values=(0.0, 0.0),
        pressure_type="periodic",
        pressure_value=0.0,
    )
    bcs = DomainBCs(x_min=per, x_max=per, y_min=wall, y_max=wall, z_min=per, z_max=per)
    bcs.validate(grid)
    walls = features.wall_shear_walls(state, grid, bcs, mu=0.01)
    assert len(walls) == 2
    for entry in walls:
        assert entry["tier"] == "none"
        assert abs(abs(entry["tau"]) - 0.02) / 0.02 < 1e-9


def test_integrals_uniform() -> None:
    grid = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    state = SimState(
        u=np.ones(grid.shape_u),
        v=np.zeros(grid.shape_v),
        w=np.zeros(grid.shape_w),
        phi=np.zeros(grid.shape_c),
    )
    mass, momentum, ke = features.integrals(state, grid, rho=1.0)
    assert mass == pytest.approx(1.0)
    assert momentum[0] == pytest.approx(1.0)
    assert momentum[1] == momentum[2] == 0.0
    assert ke == pytest.approx(0.5)


def test_balance_residuals_finite() -> None:
    from cfd_search.solver import schemes

    grid, state = _b1_state()
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    mom, ker = features.balance_residuals(
        state, grid, bcs, schemes.ZERO_FORCE, nu=0.1, rho=1.0, t=0.0
    )
    assert np.isfinite(mom) and np.isfinite(ker)
    assert mom >= 0.0 and ker >= 0.0


def test_tierb_stair_step_shear_labelled() -> None:
    from cfd_search.geometry import mask as maskmod
    from cfd_search.geometry import sdf as sdfmod

    grid = Grid(12, 12, 12, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf({"node": "sphere", "center": [0.5, 0.5, 0.5], "radius": 0.25}, {})
    mask = maskmod.tierb_from_sdf(node, grid)
    state = SimState(
        u=np.ones(grid.shape_u),
        v=np.zeros(grid.shape_v),
        w=np.zeros(grid.shape_w),
        phi=np.zeros(grid.shape_c),
    )
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    entries = features.wall_shear_walls(state, grid, bcs, 0.01, mask, "B")
    assert len(entries) == 1
    assert entries[0]["face"] == "stair_step"
    assert entries[0]["tier"] == "B"
    assert np.isfinite(entries[0]["tau"]) and entries[0]["tau"] > 0.0


def test_integrals_mask_to_fluid() -> None:
    from cfd_search.geometry import mask as maskmod
    from cfd_search.geometry import sdf as sdfmod

    grid = Grid(8, 8, 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf({"node": "sphere", "center": [0.5, 0.5, 0.5], "radius": 0.25}, {})
    mask = maskmod.tierb_from_sdf(node, grid)
    state = SimState(
        u=np.ones(grid.shape_u),
        v=np.zeros(grid.shape_v),
        w=np.zeros(grid.shape_w),
        phi=np.zeros(grid.shape_c),
    )
    mass, _, _ = features.integrals(state, grid, 1.0, mask)
    n_fluid = int((~mask.cells).sum())
    assert mass == pytest.approx(grid.dV * n_fluid)
    assert mass < grid.dV * 512


def test_tierc_report_carries_interface_shear() -> None:
    from cfd_search.benchmarks import cylinder as cylinder_mod
    from cfd_search.geometry import mask as maskmod
    from cfd_search.geometry import sdf as sdfmod
    from cfd_search.geometry import tierc as tierc_mod
    from cfd_search.solver import schemes

    grid = Grid(16, 16, 4, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0)
    node = sdfmod.resolve_sdf(cylinder_mod.cylinder_sdf(), {})
    built = maskmod.tierb_from_sdf(node, grid)
    ghost = tierc_mod.build_ghosts(node, grid, built.cells)
    mesh = cylinder_mod.SurfaceMesh(grid, node, ghost, built.cells)
    assert mesh.count > 0
    state = SimState(
        u=np.ones(grid.shape_u),
        v=np.zeros(grid.shape_v),
        w=np.zeros(grid.shape_w),
        phi=np.zeros(grid.shape_c),
    )
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    report = features.build_report(
        state,
        grid,
        bcs,
        run_id="tierc",
        force=schemes.ZERO_FORCE,
        nu=0.01,
        rho=1.0,
        mu=0.01,
        q_threshold=1000.0,
        geometry_tier="C",
        mask=built,
        ghost=ghost,
        mesh=mesh,
    )
    faces = {entry["face"]: entry for entry in report["wall_shear"]}
    assert "immersed_interface" in faces
    assert faces["immersed_interface"]["tier"] == "C"
    assert np.isfinite(faces["immersed_interface"]["tau"]["value"])


def test_build_report_validates() -> None:
    from cfd_search.solver import schemes

    grid, state = _b1_state()
    bcs = DomainBCs.periodic_box()
    bcs.validate(grid)
    report = features.build_report(
        state,
        grid,
        bcs,
        run_id="feat",
        force=schemes.ZERO_FORCE,
        nu=0.1,
        rho=1.0,
        mu=0.1,
        q_threshold=0.1,
        geometry_tier="none",
    )
    schema_path = GOLDEN.parent.parent / "schemas" / "feature_report.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jschema.validate(schema, report)
    assert report["separation"] is None
    assert len(report["vortices"]) >= 1
