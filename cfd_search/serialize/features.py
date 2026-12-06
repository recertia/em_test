"""Feature reports: Q-vortices, wall shear, integrals, residuals (S7.4)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from cfd_search.benchmarks import cylinder as cylinder_mod
from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry import tierc as tierc_mod
from cfd_search.geometry.mask import SolidInput
from cfd_search.geometry.tierc import GhostField
from cfd_search.serialize import canonical, jschema
from cfd_search.serialize.config import ValidatedConfig
from cfd_search.solver import convection, divgrad, helmholtz, schemes
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"


def _plane(axis: int, index: int) -> tuple[slice, slice, slice]:
    sel: list[slice] = [slice(None), slice(None), slice(None)]
    sel[axis] = slice(index, index + 1)
    first, second, third = sel
    return (first, second, third)


def _slab(axis: int, start: int, stop: int) -> tuple[slice, slice, slice]:
    sel: list[slice] = [slice(None), slice(None), slice(None)]
    sel[axis] = slice(start, stop)
    first, second, third = sel
    return (first, second, third)


def _centred_gradients(
    uc: NDArray[np.float64], grid: Grid, periodic: tuple[bool, bool, bool]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Central differences of a centre field (one-sided at solid walls)."""
    grads = []
    dims = [
        (grid.nz, grid.dz, periodic[0]),
        (grid.ny, grid.dy, periodic[1]),
        (grid.nx, grid.dx, periodic[2]),
    ]
    for axis, (size, h, per) in enumerate(dims):
        assert size >= 3
        if per:
            grad = (np.roll(uc, -1, axis=axis) - np.roll(uc, 1, axis=axis)) / (2.0 * h)
        else:
            grad = np.zeros_like(uc)
            grad[_slab(axis, 1, size - 1)] = (
                uc[_slab(axis, 2, size)] - uc[_slab(axis, 0, size - 2)]
            ) / (2.0 * h)
            grad[_plane(axis, 0)] = (uc[_plane(axis, 1)] - uc[_plane(axis, 0)]) / h
            last = uc[_plane(axis, size - 1)] - uc[_plane(axis, size - 2)]
            grad[_plane(axis, size - 1)] = last / h
        grads.append(grad)
    gz, gy, gx = grads
    return gx, gy, gz


def _periodic_axes(bcs: DomainBCs) -> tuple[bool, bool, bool]:
    zper = bcs.z_min.face_type == "periodic" and bcs.z_max.face_type == "periodic"
    yper = bcs.y_min.face_type == "periodic" and bcs.y_max.face_type == "periodic"
    xper = bcs.x_min.face_type == "periodic" and bcs.x_max.face_type == "periodic"
    return (zper, yper, xper)


def q_criterion(
    state: SimState, grid: Grid, bcs: DomainBCs
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Q = (|O|^2 - |S|^2)/2 and |vorticity| at cell centres."""
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    periodic = _periodic_axes(bcs)
    ux, uy, uz = _centred_gradients(uc, grid, periodic)
    vx, vy, vz = _centred_gradients(vc, grid, periodic)
    wx, wy, wz = _centred_gradients(wc, grid, periodic)
    vort2 = (wy - vz) ** 2 + (uz - wx) ** 2 + (vx - uy) ** 2
    s_norm2 = ux**2 + vy**2 + wz**2 + 0.5 * ((uy + vx) ** 2 + (uz + wx) ** 2 + (vz + wy) ** 2)
    return 0.5 * (vort2 - s_norm2), np.sqrt(vort2)


def extract_vortices(
    state: SimState, grid: Grid, bcs: DomainBCs, q_threshold: float
) -> list[dict[str, Any]]:
    """Connected Q>threshold regions with centroid/volume/max-Q/circulation."""
    qfield, vort = q_criterion(state, grid, bcs)
    mask = qfield > q_threshold
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    dvol = grid.dx * grid.dy * grid.dz
    zc, yc, xc = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    found = []
    for ident in range(1, count + 1):
        sel = labels == ident
        cells = int(sel.sum())
        weights = qfield[sel]
        total = float(weights.sum())
        found.append(
            {
                "centroid": [
                    float((xc[sel] * weights).sum() / total),
                    float((yc[sel] * weights).sum() / total),
                    float((zc[sel] * weights).sum() / total),
                ],
                "volume": float(cells * dvol),
                "max_q": float(qfield[sel].max()),
                "circulation": float(vort[sel].sum() * dvol ** (2.0 / 3.0)),
            }
        )
    return found


@overload
def wall_normal_shear(wall: float, c0: float, c1: float, h: float) -> float: ...


@overload
def wall_normal_shear(
    wall: float, c0: NDArray[np.float64], c1: NDArray[np.float64], h: float
) -> NDArray[np.float64]: ...


def wall_normal_shear(
    wall: float, c0: float | NDArray[np.float64], c1: float | NDArray[np.float64], h: float
) -> float | NDArray[np.float64]:
    """Tier-A boundary-face formula (S9): face value + 2 nearest centres.

    Lagrange derivative on the non-uniform stencil {0, h/2, 3h/2},
    exact for quadratics: (-8*w + 9*c0 - c1) / (3*h).
    """
    return (-8.0 * wall + 9.0 * c0 - c1) / (3.0 * h)


def _tangent_pairs() -> dict[str, tuple[str, str]]:
    return {
        "x_min": ("v", "w"),
        "x_max": ("v", "w"),
        "y_min": ("u", "w"),
        "y_max": ("u", "w"),
        "z_min": ("u", "v"),
        "z_max": ("u", "v"),
    }


def _stair_step_shear(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    grid: Grid,
    solid: NDArray[np.bool_],
    mu: float,
) -> float | None:
    """Mean shear magnitude over stair-step faces (Tier B diagnostic).

    The Tier-A 3-point formula on each solid-fluid face pair with two
    adjacent fluid centres along the face normal; ragged faces without
    the full stencil are skipped. Returns None when no face qualifies.
    """
    fluid = ~solid
    taus: list[NDArray[np.float64]] = []
    comps = ((vc, wc, grid.dx, 2), (uc, wc, grid.dy, 1), (uc, vc, grid.dz, 0))
    for t1, t2, h, axis in comps:
        if axis == 2:
            plus = solid[:, :, :-2] & fluid[:, :, 1:-1] & fluid[:, :, 2:]
            if bool(plus.any()):
                d1 = wall_normal_shear(0.0, t1[:, :, 1:-1][plus], t1[:, :, 2:][plus], h)
                d2 = wall_normal_shear(0.0, t2[:, :, 1:-1][plus], t2[:, :, 2:][plus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
            minus = fluid[:, :, :-2] & fluid[:, :, 1:-1] & solid[:, :, 2:]
            if bool(minus.any()):
                d1 = wall_normal_shear(0.0, t1[:, :, 1:-1][minus], t1[:, :, :-2][minus], h)
                d2 = wall_normal_shear(0.0, t2[:, :, 1:-1][minus], t2[:, :, :-2][minus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
        elif axis == 1:
            plus = solid[:, :-2, :] & fluid[:, 1:-1, :] & fluid[:, 2:, :]
            if bool(plus.any()):
                d1 = wall_normal_shear(0.0, t1[:, 1:-1, :][plus], t1[:, 2:, :][plus], h)
                d2 = wall_normal_shear(0.0, t2[:, 1:-1, :][plus], t2[:, 2:, :][plus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
            minus = fluid[:, :-2, :] & fluid[:, 1:-1, :] & solid[:, 2:, :]
            if bool(minus.any()):
                d1 = wall_normal_shear(0.0, t1[:, 1:-1, :][minus], t1[:, :-2, :][minus], h)
                d2 = wall_normal_shear(0.0, t2[:, 1:-1, :][minus], t2[:, :-2, :][minus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
        else:
            plus = solid[:-2, :, :] & fluid[1:-1, :, :] & fluid[2:, :, :]
            if bool(plus.any()):
                d1 = wall_normal_shear(0.0, t1[1:-1, :, :][plus], t1[2:, :, :][plus], h)
                d2 = wall_normal_shear(0.0, t2[1:-1, :, :][plus], t2[2:, :, :][plus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
            minus = fluid[:-2, :, :] & fluid[1:-1, :, :] & solid[2:, :, :]
            if bool(minus.any()):
                d1 = wall_normal_shear(0.0, t1[1:-1, :, :][minus], t1[:-2, :, :][minus], h)
                d2 = wall_normal_shear(0.0, t2[1:-1, :, :][minus], t2[:-2, :, :][minus], h)
                taus.append(mu * np.sqrt(d1 * d1 + d2 * d2))
    if not taus:
        return None
    return float(np.concatenate([np.ravel(t) for t in taus]).mean())


def tierc_interface_shear(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    phi: NDArray[np.float64],
    mesh: cylinder_mod.SurfaceMesh,
    ghost: GhostField,
    rho: float,
    mu: float,
) -> float | None:
    """Area-weighted mean tangential traction (Tier C S15.3 interface)."""
    if mesh.count == 0:
        return None
    total = 0.0
    area_sum = 0.0
    tractions = cylinder_mod.segment_tractions(mesh, uc, vc, wc, phi, ghost, rho, mu)
    for idx, ((tx, ty, tz), area) in enumerate(tractions):
        nx_, ny_, _ = mesh.normals[idx]
        normal = tx * nx_ + ty * ny_
        tangent = (tx - normal * nx_, ty - normal * ny_, tz)
        total += float(np.sqrt(sum(c * c for c in tangent))) * area
        area_sum += area
    if area_sum == 0.0:
        return None
    return total / area_sum


def wall_shear_walls(
    state: SimState,
    grid: Grid,
    bcs: DomainBCs,
    mu: float,
    mask: SolidInput = None,
    tier: str = "none",
) -> list[dict[str, Any]]:
    """Mean wall-shear magnitude per no-slip/moving wall (Tier none)."""
    fields = {"u": state.u, "v": state.v, "w": state.w}
    axes = {"x": 2, "y": 1, "z": 0}
    entries = []
    for name, face in bcs.items():
        if face.face_type in ("periodic", "slip"):
            continue
        if face.face_type not in ("no_slip", "moving_wall"):
            continue
        axis_name = name.split("_")[0]
        axis = axes[axis_name]
        lo = name.endswith("min")
        comps = _tangent_pairs()[name]
        derivs = []
        for index, comp in enumerate(comps):
            arr = fields[comp]
            wall_value = 0.0
            if face.face_type == "moving_wall":
                wall_value = float(face.tangential_values[index])
            rows = []
            count = arr.shape[axis]
            for depth in range(2):
                index = depth if lo else count - 1 - depth
                rows.append(float(arr[_plane(axis, index)].mean()))
            spacing = grid.dy if axis == 1 else (grid.dx if axis == 2 else grid.dz)
            deriv = wall_normal_shear(wall_value, rows[0], rows[1], spacing)
            derivs.append(deriv if lo else -deriv)
        entries.append(
            {"face": name, "tier": "none", "tau": mu * float(np.sqrt(sum(d * d for d in derivs)))}
        )
    if tier == "B" and maskmod.has_solid(mask, grid):
        solid = maskmod.as_solid(mask, grid)
        uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
        tau = _stair_step_shear(uc, vc, wc, grid, solid, mu)
        if tau is not None:
            entries.append({"face": "stair_step", "tier": "B", "tau": tau})
    return entries


def integrals(
    state: SimState, grid: Grid, rho: float, mask: SolidInput = None
) -> tuple[float, list[float], float]:
    """Total mass, momentum vector, and kinetic energy (fluid cells)."""
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    dvol = grid.dx * grid.dy * grid.dz
    fluid = ~maskmod.as_solid(mask, grid)
    mass = float(rho * dvol * int(fluid.sum()))
    momentum = [
        float(rho * dvol * uc[fluid].sum()),
        float(rho * dvol * vc[fluid].sum()),
        float(rho * dvol * wc[fluid].sum()),
    ]
    ke = float(0.5 * rho * dvol * (uc[fluid] ** 2 + vc[fluid] ** 2 + wc[fluid] ** 2).sum())
    return mass, momentum, ke


def balance_residuals(
    state: SimState,
    grid: Grid,
    bcs: DomainBCs,
    force: Any,
    nu: float,
    rho: float,
    t: float,
    mask: SolidInput = None,
    ghost: GhostField | None = None,
) -> tuple[float, float]:
    """Momentum PDE-residual RMS (valid faces) and steady KE imbalance."""
    assert state.phi is not None
    cu, cv, cw = convection.convection(state.u, state.v, state.w, grid, bcs)
    gx, gy, gz = divgrad.gradient(state.phi, grid, bcs, mask=mask)
    fx, fy, fz = schemes.eval_force(force, grid, t, nu)
    ib_vals: tuple[Any, Any, Any] = (None, None, None)
    if ghost is not None:
        uc0, vc0, wc0 = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
        ib_vals = tierc_mod.ib_faces(uc0, vc0, wc0, ghost)[0]
    total = 0.0
    count = 0
    for comp, base, cterm, grad, fcomp, solid in zip(
        "uvw",
        (state.u, state.v, state.w),
        (cu, cv, cw),
        (gx, gy, gz),
        (fx, fy, fz),
        ib_vals,
        strict=True,
    ):
        op = helmholtz.HelmholtzOp(
            grid,
            bcs,
            comp,
            1.0,
            nu if nu > 0.0 else 1.0,
            mask=mask,
            solid_values=solid,
        )
        if nu == 0.0:
            lap = np.zeros_like(base)
        else:
            lap = op.apply_laplacian_full(base)
        full = -np.asarray(cterm) - np.asarray(grad) + nu * np.nan_to_num(lap) + np.asarray(fcomp)
        vals = full[op.unknown]
        total += float((vals * vals).sum())
        count += int(op.unknown.sum())
    dvol = grid.dx * grid.dy * grid.dz
    mom = rho * dvol * float(np.sqrt(total / max(count, 1)))
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    fc = divgrad.to_cell_centres(fx, fy, fz, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    power = rho * dvol * float((fc[0] * uc + fc[1] * vc + fc[2] * wc)[fluid].sum())
    periodic = _periodic_axes(bcs)
    dissipation = 0.0
    for field in (uc, vc, wc):
        gx_c, gy_c, gz_c = _centred_gradients(field, grid, periodic)
        dissipation += float((gx_c[fluid] ** 2 + gy_c[fluid] ** 2 + gz_c[fluid] ** 2).sum())
    dissipation *= rho * nu * dvol
    return mom, abs(power - dissipation)


def build_report(
    state: SimState,
    grid: Grid,
    bcs: DomainBCs,
    *,
    run_id: str,
    force: Any,
    nu: float,
    rho: float,
    mu: float,
    q_threshold: float,
    geometry_tier: str,
    mask: SolidInput = None,
    ghost: GhostField | None = None,
    mesh: cylinder_mod.SurfaceMesh | None = None,
) -> dict[str, Any]:
    """Assemble a schema-validated feature report (separation Tier-gated)."""
    assert state.phi is not None
    vortices = [
        {
            "centroid": {"value": entry["centroid"], "units": "m"},
            "volume": {"value": entry["volume"], "units": "m^3"},
            "max_q": {"value": entry["max_q"], "units": "1/s^2"},
            "circulation": {"value": entry["circulation"], "units": "m^2/s"},
        }
        for entry in extract_vortices(state, grid, bcs, q_threshold)
    ]
    shear = [
        {
            "face": entry["face"],
            "tier": geometry_tier,
            "tau": {"value": entry["tau"], "units": "Pa"},
        }
        for entry in wall_shear_walls(state, grid, bcs, mu, mask, geometry_tier)
    ]
    if geometry_tier == "C" and ghost is not None and mesh is not None:
        uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
        tau_c = tierc_interface_shear(uc, vc, wc, state.phi, mesh, ghost, rho, mu)
        if tau_c is not None:
            shear.append(
                {
                    "face": "immersed_interface",
                    "tier": "C",
                    "tau": {"value": tau_c, "units": "Pa"},
                }
            )
    mass, momentum, ke = integrals(state, grid, rho, mask)
    mom_res, ke_res = balance_residuals(state, grid, bcs, force, nu, rho, state.t, mask, ghost)
    report = {
        "schema_version": "1.1.0",
        "run_id": run_id,
        "step": state.step,
        "sim_time": state.t,
        "geometry_tier": geometry_tier,
        "vortices": vortices,
        "separation": None,
        "wall_shear": shear,
        "integrals": {
            "mass": {"value": mass, "units": "kg"},
            "momentum": {"value": momentum, "units": "kg*m/s"},
            "ke": {"value": ke, "units": "J"},
        },
        "residuals": {
            "momentum": {"value": mom_res, "units": "N"},
            "ke": {"value": ke_res, "units": "W"},
        },
    }
    schema = json.loads((SCHEMAS_DIR / "feature_report.schema.json").read_text(encoding="utf-8"))
    jschema.validate(schema, report)
    return report


def make_feature_writer(
    validated: ValidatedConfig, features_dir: Path, run_id: str
) -> Callable[[SimState], str]:
    """Build a runner feature writer (validated JSON per step)."""
    cfg = validated.config
    grid = validated.grid
    bcs = validated.bcs
    force = schemes.resolve_force(cfg["body_force"])
    rho = float(cfg["materials"]["rho"])
    mu = float(cfg["materials"]["mu"])
    nu = mu / rho
    threshold = float(cfg["features"]["q_threshold"])
    tier = str(cfg["geometry"]["tier"])
    mask: SolidInput = None
    ghost: GhostField | None = None
    mesh: cylinder_mod.SurfaceMesh | None = None
    if tier in ("B", "C"):
        node = sdfmod.resolve_config_geometry(cfg["geometry"])
        if node is None:
            raise ValueError(f"tier {tier} feature writer needs an SDF tree")
        built = maskmod.tierb_from_sdf(node, grid)
        mask = built
        if tier == "C":
            ghost = tierc_mod.build_ghosts(node, grid, built.cells)
            mesh = cylinder_mod.SurfaceMesh(grid, node, ghost, built.cells)

    def _write(state: SimState) -> str:
        report = build_report(
            state,
            grid,
            bcs,
            run_id=run_id,
            force=force,
            nu=nu,
            rho=rho,
            mu=mu,
            q_threshold=threshold,
            geometry_tier=tier,
            mask=mask,
            ghost=ghost,
            mesh=mesh,
        )
        path = features_dir / f"step_{state.step:06d}.json"
        tmp = path.parent / (path.name + ".tmp")
        try:
            tmp.write_bytes(canonical.canonical_bytes(report))
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return str(path)

    return _write
