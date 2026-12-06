"""Cylinder cross-flow benchmark (SPEC S15.3, Tier C).

Diameter D=1 (R=0.5), axis parallel to z, centre (0, 0) all z; domain
x[-5, 16], y[-5, 5], Lz=1; x_min uniform inflow (1, 0, 0), x_max
convective outlet, y slip walls, z periodic; Re_D=100, t_end=160.
Base resolution dx=dy=D/20, dz=Lz/8 (420x200x8) plus a one-seed D/28
sensitivity grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry import sdf as sdfmod
from cfd_search.geometry import tierc as tierc_mod
from cfd_search.geometry.mask import SolidInput
from cfd_search.geometry.sdf import Resolved
from cfd_search.geometry.tierc import GhostField
from cfd_search.solver import boundary, divgrad, outlet, projection
from cfd_search.solver.boundary import DomainBCs
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

D = 1.0
R = 0.5
U_INF = 1.0
RE_D = 100.0
T_END = 160.0
WINDOW_START = 50.0
SEEDS = (0, 1, 2, 3, 4)
PERTURBATION_RMS = 1e-3
JACOBI_ITERS = 20
LS_RADIUS_FACTOR = 1.5
CD_LO, CD_HI = 1.25, 1.45
ST_LO, ST_HI = 0.16, 0.18
MIN_CYCLES = 10


def cylinder_sdf() -> dict[str, Any]:
    """S15.3 cylinder SDF tree (caps far outside the periodic span)."""
    return {
        "node": "finite_cylinder",
        "axis": [0.0, 0.0, 1.0],
        "center": [0.0, 0.0, 0.5],
        "radius": R,
        "half_length": 5.0,
    }


def build_config(
    n_per_d: int = 20,
    t_end: float = T_END,
    seed: int = 0,
    tier: str = "C",
    perturbed: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Full S15.3 run config at ``dx = dy = D / n_per_d``."""
    if n_per_d <= 0:
        raise ValueError("n_per_d must be positive")
    if tier not in ("B", "C"):
        raise ValueError("cylinder configs require tier B or C")
    nx = 21 * n_per_d
    ny = 10 * n_per_d
    nz = 8
    total = nx * ny * nz
    tag = run_id if run_id is not None else f"cyl-{tier}-{n_per_d}-s{seed}"
    inflow = {
        "type": "uniform_inflow",
        "normal_value": U_INF,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    outflow = {
        "type": "convective_outflow",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    slip = {
        "type": "slip",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    periodic = {
        "type": "periodic",
        "normal_value": 0.0,
        "tangential_values": [0.0, 0.0],
        "pressure_type": "periodic",
        "pressure_value": 0.0,
    }
    return {
        "schema_version": "1.1.0",
        "run_id": tag,
        "benchmark_id": "cylinder_re100",
        "sensitivity_run": False,
        "domain": {"bounds": [[-5.0, 16.0], [-5.0, 5.0], [0.0, 1.0]], "cells": [nx, ny, nz]},
        "materials": {"rho": 1.0, "mu": 0.01},
        "boundary_conditions": {
            "x_min": inflow,
            "x_max": outflow,
            "y_min": slip,
            "y_max": slip,
            "z_min": periodic,
            "z_max": periodic,
        },
        "geometry": {"tier": tier, "sdf": cylinder_sdf(), "parameters": {}},
        "initial_condition": {
            "velocity": {
                "kind": "named_analytic",
                "analytic_id": "cylinder_perturbed" if perturbed else "cylinder_base",
            },
            "pressure": {"kind": "projected_initial"},
        },
        "body_force": {"kind": "none"},
        "time": {
            "scheme": "ab2-cn",
            "run_mode": "unsteady",
            "t_end": t_end,
            "dt_mode": "computed",
            "dt_fixed": None,
            "cfl_target": 0.5,
            "max_steps": 100000,
        },
        "pressure": {"method": "auto"},
        "checkpoint": {"interval_steps": 500, "directory": "checkpoints"},
        "outputs": {
            "directory": f"outputs/{tag}",
            "snapshot_interval_steps": 0,
            "feature_interval_steps": 0,
            "overwrite_policy": "reject",
            "stl": {"enabled": False},
        },
        "features": {"q_threshold": 1.0, "report_wall_shear": True},
        "probes": [],
        "random": {"seed": seed},
        "characteristics": {
            "characteristic_velocity": U_INF,
            "forcing_velocity": None,
            "ke_bound": None,
        },
        "limits": {"max_cells": total, "memory_budget_bytes": 240 * total},
        "baseline_mutation_policy": {
            "inflow_velocity_range": [0.5, 1.5],
            "outlet_pressure_range_pa": None,
        },
    }


def _inflow_names(bcs: DomainBCs) -> list[str]:
    return [name for name, face in bcs.items() if face.face_type == "uniform_inflow"]


def reset_inflow(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
    u_inf: float,
) -> None:
    """Reset uniform-inflow normal planes to ``u_inf`` (S15.3)."""
    del grid
    names = _inflow_names(bcs)
    if len(names) != 1:
        raise ConfigurationError("cylinder init needs exactly one uniform_inflow face")
    name = names[0]
    if name == "x_min":
        u[:, :, 0] = u_inf
    elif name == "x_max":
        u[:, :, -1] = u_inf
    elif name == "y_min":
        v[:, 0, :] = u_inf
    elif name == "y_max":
        v[:, -1, :] = u_inf
    elif name == "z_min":
        w[0, :, :] = u_inf
    else:
        w[-1, :, :] = u_inf


def u_base(
    grid: Grid, bcs: DomainBCs, mask: SolidInput, u_inf: float = U_INF
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """S15.3 base flow: uniform faces, solid zeros, project, reset inflow."""
    u = np.full(grid.shape_u, u_inf, dtype=np.float64)
    v = np.zeros(grid.shape_v, dtype=np.float64)
    w = np.zeros(grid.shape_w, dtype=np.float64)
    u[maskmod.face_solid_u(mask, grid)] = 0.0
    v[maskmod.face_solid_v(mask, grid)] = 0.0
    w[maskmod.face_solid_w(mask, grid)] = 0.0
    reset_inflow(u, v, w, grid, bcs, u_inf)
    u, v, w, phi = projection.project(u, v, w, grid, bcs, mask, 1.0)
    reset_inflow(u, v, w, grid, bcs, u_inf)
    return u, v, w, phi


def _jacobi_smooth(
    component: NDArray[np.float64], grid: Grid, bcs: DomainBCs
) -> NDArray[np.float64]:
    """Exactly 20 Jacobi iterations of ``(I - L_c) x = b`` (S15.3)."""
    periodic = (
        bcs.x_min.face_type == "periodic",
        bcs.y_min.face_type == "periodic",
        bcs.z_min.face_type == "periodic",
    )
    ix2, iy2, iz2 = 1.0 / grid.dx**2, 1.0 / grid.dy**2, 1.0 / grid.dz**2
    diag = 1.0 + 2.0 * (ix2 + iy2 + iz2)
    x = component.copy()
    for _ in range(JACOBI_ITERS):
        west = np.roll(x, 1, axis=2)
        east = np.roll(x, -1, axis=2)
        south = np.roll(x, 1, axis=1)
        north = np.roll(x, -1, axis=1)
        bottom = np.roll(x, 1, axis=0)
        top = np.roll(x, -1, axis=0)
        if not periodic[0]:
            west[:, :, 0] = x[:, :, 0]
            east[:, :, -1] = x[:, :, -1]
        if not periodic[1]:
            south[:, 0, :] = x[:, 0, :]
            north[:, -1, :] = x[:, -1, :]
        if not periodic[2]:
            bottom[0, :, :] = x[0, :, :]
            top[-1, :, :] = x[-1, :, :]
        x = (component + ix2 * (west + east) + iy2 * (south + north) + iz2 * (bottom + top)) / diag
    return x


def _centre_curl(
    ax: NDArray[np.float64],
    ay: NDArray[np.float64],
    az: NDArray[np.float64],
    grid: Grid,
    bcs: DomainBCs,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Discrete ``curl A`` at cell centres (central, one-sided at walls)."""
    periodic = (
        bcs.x_min.face_type == "periodic",
        bcs.y_min.face_type == "periodic",
        bcs.z_min.face_type == "periodic",
    )

    def _diff(f: NDArray[np.float64], h: float, axis: int, per: bool) -> NDArray[np.float64]:
        if per:
            return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * h)
        out = np.zeros_like(f)
        if axis == 0:
            out[1:-1, :, :] = (f[2:, :, :] - f[:-2, :, :]) / (2.0 * h)
            out[0, :, :] = (f[1, :, :] - f[0, :, :]) / h
            out[-1, :, :] = (f[-1, :, :] - f[-2, :, :]) / h
        elif axis == 1:
            out[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * h)
            out[:, 0, :] = (f[:, 1, :] - f[:, 0, :]) / h
            out[:, -1, :] = (f[:, -1, :] - f[:, -2, :]) / h
        else:
            out[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * h)
            out[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / h
            out[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / h
        return out

    dax_dy = _diff(ax, grid.dy, 1, periodic[1])
    dax_dz = _diff(ax, grid.dz, 0, periodic[2])
    day_dx = _diff(ay, grid.dx, 2, periodic[0])
    day_dz = _diff(ay, grid.dz, 0, periodic[2])
    daz_dx = _diff(az, grid.dx, 2, periodic[0])
    daz_dy = _diff(az, grid.dy, 1, periodic[1])
    return day_dz - daz_dy, daz_dx - dax_dz, dax_dy - day_dx


def _centres_to_faces(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Average cell centres to faces (one-sided at domain boundaries)."""
    if uc.shape != grid.shape_c or vc.shape != grid.shape_c or wc.shape != grid.shape_c:
        raise ValueError("cell field shape does not match the grid")
    u = np.zeros(grid.shape_u, dtype=np.float64)
    v = np.zeros(grid.shape_v, dtype=np.float64)
    w = np.zeros(grid.shape_w, dtype=np.float64)
    u[:, :, 1:-1] = 0.5 * (uc[:, :, :-1] + uc[:, :, 1:])
    u[:, :, 0] = uc[:, :, 0]
    u[:, :, -1] = uc[:, :, -1]
    v[:, 1:-1, :] = 0.5 * (vc[:, :-1, :] + vc[:, 1:, :])
    v[:, 0, :] = vc[:, 0, :]
    v[:, -1, :] = vc[:, -1, :]
    w[1:-1, :, :] = 0.5 * (wc[:-1, :, :] + wc[1:, :, :])
    w[0, :, :] = wc[0, :, :]
    w[-1, :, :] = wc[-1, :, :]
    return u, v, w


def perturbation(
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput,
    seed: int,
    u_inf: float = U_INF,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """S15.3 divergence-free perturbation at RMS 1e-3 ``u_inf`` (fluid)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    ax = _jacobi_smooth(rng.standard_normal(grid.shape_c), grid, bcs)
    ay = _jacobi_smooth(rng.standard_normal(grid.shape_c), grid, bcs)
    az = _jacobi_smooth(rng.standard_normal(grid.shape_c), grid, bcs)
    uc, vc, wc = _centre_curl(ax, ay, az, grid, bcs)
    u, v, w = _centres_to_faces(uc, vc, wc, grid)
    _average_seams(u, v, w, bcs)
    u[maskmod.face_solid_u(mask, grid)] = 0.0
    v[maskmod.face_solid_v(mask, grid)] = 0.0
    w[maskmod.face_solid_w(mask, grid)] = 0.0
    fc_u, fc_v, fc_w = divgrad.to_cell_centres(u, v, w, grid)
    fluid = ~maskmod.as_solid(mask, grid)
    count = int(fluid.sum())
    if count == 0:
        raise ConfigurationError("perturbation needs at least one fluid cell")
    rms = float(np.sqrt((fc_u[fluid] ** 2 + fc_v[fluid] ** 2 + fc_w[fluid] ** 2).sum() / count))
    if rms == 0.0:
        raise ConfigurationError("perturbation RMS is zero")
    scale = PERTURBATION_RMS * u_inf / rms
    return scale * u, scale * v, scale * w


def _average_seams(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    w: NDArray[np.float64],
    bcs: DomainBCs,
) -> None:
    """Identify periodic seam planes (a split seam breaks S4.5 telescoping)."""
    if bcs.x_min.face_type == "periodic":
        for arr in (u, v, w):
            mean = 0.5 * (arr[:, :, 0] + arr[:, :, -1])
            arr[:, :, 0] = mean
            arr[:, :, -1] = mean
    if bcs.y_min.face_type == "periodic":
        for arr in (v, u, w):
            mean = 0.5 * (arr[:, 0, :] + arr[:, -1, :])
            arr[:, 0, :] = mean
            arr[:, -1, :] = mean
    if bcs.z_min.face_type == "periodic":
        for arr in (w, u, v):
            mean = 0.5 * (arr[0, :, :] + arr[-1, :, :])
            arr[0, :, :] = mean
            arr[-1, :, :] = mean


def cylinder_initial_state(
    grid: Grid,
    bcs: DomainBCs,
    mask: SolidInput,
    seed: int,
    perturbed: bool = True,
    u_inf: float = U_INF,
) -> SimState:
    """S15.3 initial state: ``u_base`` plus the seeded perturbation."""
    u, v, w, phi = u_base(grid, bcs, mask, u_inf)
    if perturbed:
        pu, pv, pw = perturbation(grid, bcs, mask, seed, u_inf)
        u = u + pu
        v = v + pv
        w = w + pw
        boundary.enforce_face_velocities(u, v, w, grid, bcs)
        # ADR-010: the seeded perturbation carries random-walk net flux
        # (measured 7e-4); neutralizing it pre-projection keeps init div
        # at solver tolerance instead of uniform net/V (3.4e-6).
        outlet.flux_shift(u, v, w, grid, bcs, mask, stage="init")
        u, v, w, phi = projection.project(u, v, w, grid, bcs, mask, 1.0)
        reset_inflow(u, v, w, grid, bcs, u_inf)
    # Perturbation draws are deterministic in the seed; the stored generator
    # seeds any downstream stochastic use (stepping itself draws nothing).
    rng = np.random.Generator(np.random.PCG64(seed))
    return SimState(u=u, v=v, w=w, phi=phi, rng=rng)


# Marching-squares segments as edge pairs per solid-corner case
# (corners c00/c10/c11/c01, edges bottom/right/top/left).
_MS_SEGMENTS: dict[int, tuple[tuple[str, str], ...]] = {
    1: (("left", "bottom"),),
    2: (("bottom", "right"),),
    3: (("left", "right"),),
    4: (("right", "top"),),
    6: (("bottom", "top"),),
    7: (("left", "top"),),
    8: (("left", "top"),),
    9: (("bottom", "top"),),
    11: (("right", "top"),),
    12: (("left", "right"),),
    13: (("bottom", "right"),),
    14: (("left", "bottom"),),
}


def _edge_point(
    edge: str,
    s00: float,
    s10: float,
    s11: float,
    s01: float,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
) -> tuple[float, float]:
    if edge == "bottom":
        t = s00 / (s00 - s10)
        return x0 + t * dx, y0
    if edge == "right":
        t = s10 / (s10 - s11)
        return x0 + dx, y0 + t * dy
    if edge == "top":
        t = s01 / (s01 - s11)
        return x0 + t * dx, y0 + dy
    t = s00 / (s00 - s01)
    return x0, y0 + t * dy


class SurfaceMesh:
    """Precomputed S15.3 surface description (one build per geometry).

    Per z-layer marching squares over cell-centre SDF values; segments
    carry midpoints, outward (solid->fluid) normals, areas, phi stencils
    (bilinear at the layer plane, which is the exact trilinear value
    there; fluid+ghost corners, others dropped and renormalized), and
    least-squares velocity-gradient stencils over fluid+ghost centres.
    """

    def __init__(
        self,
        grid: Grid,
        node: Resolved,
        ghost: GhostField,
        solid: NDArray[np.bool_],
    ) -> None:
        self.grid = grid
        self.midpoints: list[tuple[float, float, float]] = []
        self.normals: list[tuple[float, float, float]] = []
        self.areas: list[float] = []
        self.phi_corners: list[NDArray[np.int64]] = []
        self.phi_weights: list[NDArray[np.float64]] = []
        self.ls_rows: list[NDArray[np.float64]] = []
        self.ls_points: list[NDArray[np.int64]] = []
        self.ls_ghost: list[NDArray[np.bool_]] = []
        self._build(node, ghost, solid)

    @property
    def count(self) -> int:
        return len(self.areas)

    def total_area(self) -> float:
        return float(sum(self.areas))

    def _build(self, node: Resolved, ghost: GhostField, solid: NDArray[np.bool_]) -> None:
        grid = self.grid
        zc, yc, xc = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
        sdf_c = sdfmod.evaluate_grid(node, xc, yc, zc)
        fluid = ~np.asarray(solid, dtype=bool)
        ghosts = ghost.ghosts
        radius = LS_RADIUS_FACTOR * max(grid.dx, grid.dy)
        for k in range(grid.nz):
            layer = sdf_c[k]
            for j in range(grid.ny - 1):
                for i in range(grid.nx - 1):
                    s00 = float(layer[j, i])
                    s10 = float(layer[j, i + 1])
                    s11 = float(layer[j + 1, i + 1])
                    s01 = float(layer[j + 1, i])
                    case = (
                        (1 if s00 < 0.0 else 0)
                        | (2 if s10 < 0.0 else 0)
                        | (4 if s11 < 0.0 else 0)
                        | (8 if s01 < 0.0 else 0)
                    )
                    if case in (0, 15):
                        continue
                    x0 = float(grid.x_centres[i])
                    y0 = float(grid.y_centres[j])
                    pairs: tuple[tuple[str, str], ...]
                    if case == 5:
                        centre = (s00 + s10 + s11 + s01) / 4.0
                        if centre < 0.0:
                            pairs = (("bottom", "right"), ("left", "top"))
                        else:
                            pairs = (("left", "bottom"), ("right", "top"))
                    elif case == 10:
                        centre = (s00 + s10 + s11 + s01) / 4.0
                        if centre < 0.0:
                            pairs = (("left", "bottom"), ("right", "top"))
                        else:
                            pairs = (("bottom", "right"), ("left", "top"))
                    else:
                        pairs = _MS_SEGMENTS[case]
                    for e0, e1 in pairs:
                        p0 = _edge_point(e0, s00, s10, s11, s01, x0, y0, grid.dx, grid.dy)
                        p1 = _edge_point(e1, s00, s10, s11, s01, x0, y0, grid.dx, grid.dy)
                        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
                        mz = float(grid.z_centres[k])
                        length = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                        if length == 0.0:
                            continue
                        (nx_, ny_, _), _ = sdfmod.gradient(node, mx, my, mz)
                        norm = float(np.hypot(nx_, ny_))
                        if norm == 0.0:
                            raise ConfigurationError("cylinder: degenerate surface normal")
                        self.midpoints.append((mx, my, mz))
                        self.normals.append((nx_ / norm, ny_ / norm, 0.0))
                        self.areas.append(length * grid.dz)
                        self._phi_stencil(mx, my, k, fluid, ghosts)
                        self._ls_stencil(mx, my, k, fluid, ghosts, radius)

    def _phi_stencil(
        self,
        mx: float,
        my: float,
        k: int,
        fluid: NDArray[np.bool_],
        ghosts: NDArray[np.bool_],
    ) -> None:
        grid = self.grid
        fx = (mx - grid.x0) / grid.dx - 0.5
        fy = (my - grid.y0) / grid.dy - 0.5
        i0, j0 = int(np.floor(fx)), int(np.floor(fy))
        tx, ty = fx - i0, fy - j0
        if min(i0, j0) < 0 or i0 + 1 >= grid.nx or j0 + 1 >= grid.ny:
            raise ConfigurationError("cylinder: surface phi stencil outside the domain")
        corners = []
        weights = []
        for jj, wy in ((j0, 1.0 - ty), (j0 + 1, ty)):
            for ii, wx in ((i0, 1.0 - tx), (i0 + 1, tx)):
                if not (fluid[k, jj, ii] or ghosts[k, jj, ii]):
                    continue
                corners.append((k * grid.ny + jj) * grid.nx + ii)
                weights.append(wx * wy)
        total = float(sum(weights))
        if total == 0.0:
            raise ConfigurationError("cylinder: surface phi stencil has no usable corner")
        self.phi_corners.append(np.array(corners, dtype=np.int64))
        self.phi_weights.append(np.array(weights, dtype=np.float64) / total)

    def _ls_stencil(
        self,
        mx: float,
        my: float,
        k: int,
        fluid: NDArray[np.bool_],
        ghosts: NDArray[np.bool_],
        radius: float,
    ) -> None:
        grid = self.grid
        probe = int(np.ceil(radius / min(grid.dx, grid.dy))) + 1
        ic = int(round((mx - grid.x0) / grid.dx - 0.5))
        jc = int(round((my - grid.y0) / grid.dy - 0.5))
        rows = []
        points = []
        flags = []
        for jj in range(max(0, jc - probe), min(grid.ny, jc + probe + 1)):
            for ii in range(max(0, ic - probe), min(grid.nx, ic + probe + 1)):
                if not (fluid[k, jj, ii] or ghosts[k, jj, ii]):
                    continue
                px = float(grid.x_centres[ii])
                py = float(grid.y_centres[jj])
                if np.hypot(px - mx, py - my) > radius:
                    continue
                rows.append((1.0, px - mx, py - my))
                points.append((k * grid.ny + jj) * grid.nx + ii)
                flags.append(bool(ghosts[k, jj, ii]))
        design = np.array(rows, dtype=np.float64)
        if design.shape[0] < 3 or np.linalg.matrix_rank(design) < 3:
            raise ConfigurationError("cylinder: rank-deficient velocity-gradient stencil (S15.3)")
        pseudo, _, _, _ = np.linalg.lstsq(design, np.eye(design.shape[0]), rcond=None)
        self.ls_rows.append(np.ascontiguousarray(pseudo))
        self.ls_points.append(np.array(points, dtype=np.int64))
        self.ls_ghost.append(np.array(flags, dtype=bool))


def segment_tractions(
    mesh: SurfaceMesh,
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    phi: NDArray[np.float64],
    ghost: GhostField,
    rho: float,
    mu: float,
) -> list[tuple[tuple[float, float, float], float]]:
    """Per-segment ``((tx, ty, tz), area)`` S15.3 tractions."""
    gu, gv, gw = tierc_mod.reconstruct_velocity(uc, vc, wc, ghost)
    gphi = tierc_mod.reconstruct_scalar(phi, ghost)
    uc_full = np.where(ghost.ghosts, gu, uc).ravel()
    vc_full = np.where(ghost.ghosts, gv, vc).ravel()
    wc_full = np.where(ghost.ghosts, gw, wc).ravel()
    phi_full = np.where(ghost.ghosts, gphi, phi).ravel()
    out: list[tuple[tuple[float, float, float], float]] = []
    for idx in range(mesh.count):
        corners = mesh.phi_corners[idx]
        weights = mesh.phi_weights[idx]
        press = rho * float(weights @ phi_full[corners])
        pseudo = mesh.ls_rows[idx]
        points = mesh.ls_points[idx]
        du = pseudo @ uc_full[points]
        dv = pseudo @ vc_full[points]
        dw = pseudo @ wc_full[points]
        dudx, dudy = float(du[1]), float(du[2])
        dvdx, dvdy = float(dv[1]), float(dv[2])
        dwdx, dwdy = float(dw[1]), float(dw[2])
        nx_, ny_, _ = mesh.normals[idx]
        area = mesh.areas[idx]
        sxx = 2.0 * dudx
        syy = 2.0 * dvdy
        sxy = dudy + dvdx
        sxz = dwdx
        syz = dwdy
        tx = -press * nx_ + mu * (sxx * nx_ + sxy * ny_)
        ty = -press * ny_ + mu * (sxy * nx_ + syy * ny_)
        tz = mu * (sxz * nx_ + syz * ny_)
        out.append(((tx, ty, tz), area))
    return out


def integrate_forces(
    mesh: SurfaceMesh,
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    wc: NDArray[np.float64],
    phi: NDArray[np.float64],
    ghost: GhostField,
    rho: float,
    mu: float,
) -> tuple[float, float, float]:
    """S15.3 surface traction integrated to ``(Fx, Fy, Fz)``."""
    fx = fy = fz = 0.0
    for (tx, ty, tz), area in segment_tractions(mesh, uc, vc, wc, phi, ghost, rho, mu):
        fx += tx * area
        fy += ty * area
        fz += tz * area
    return fx, fy, fz


def coefficients(
    fx: float, fy: float, rho: float = 1.0, u_inf: float = U_INF, d: float = D, lz: float = 1.0
) -> tuple[float, float]:
    """Drag/lift coefficients from integrated forces."""
    dyn = 0.5 * rho * u_inf * u_inf * d * lz
    return fx / dyn, fy / dyn


def forces_on_state(
    state: SimState,
    grid: Grid,
    mesh: SurfaceMesh,
    ghost: GhostField,
    rho: float,
    mu: float,
) -> tuple[float, float, float]:
    """Convenience wrapper: faces -> centres -> integrated forces."""
    if state.phi is None:
        raise ValueError("force integration needs state.phi")
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    return integrate_forces(mesh, uc, vc, wc, state.phi, ghost, rho, mu)


class StResult:
    """Strouhal analysis over the S15.3 averaging window."""

    def __init__(
        self,
        st: float,
        freq_fft: float,
        freq_zero_crossing: float,
        cycles: int,
        cd_mean: float,
        cl_mean: float,
        cl_rms: float,
    ) -> None:
        self.st = st
        self.freq_fft = freq_fft
        self.freq_zero_crossing = freq_zero_crossing
        self.cycles = cycles
        self.cd_mean = cd_mean
        self.cl_mean = cl_mean
        self.cl_rms = cl_rms


class SeedResult:
    """One seeded run: force history plus window analysis."""

    def __init__(
        self,
        seed: int,
        outcome: str,
        steps: int,
        wall_time: float,
        times: NDArray[np.float64],
        cds: NDArray[np.float64],
        cls: NDArray[np.float64],
        analysis: StResult | None,
    ) -> None:
        self.seed = seed
        self.outcome = outcome
        self.steps = steps
        self.wall_time = wall_time
        self.times = times
        self.cds = cds
        self.cls = cls
        self.analysis = analysis


def run_seed(
    seed: int,
    t_end: float = T_END,
    n_per_d: int = 20,
    tier: str = "C",
    run_id: str | None = None,
) -> SeedResult:
    """Run one S15.3 seed end to end, sampling (t, Cd, Cl) every step."""
    import time as _time

    from cfd_search import runner as runner_mod
    from cfd_search.serialize.config import validate_config as _validate

    tag = run_id if run_id is not None else f"cyl-{tier}-{n_per_d}-s{seed}"
    cfg = build_config(n_per_d=n_per_d, t_end=t_end, seed=seed, tier=tier, run_id=tag)
    validated = _validate(cfg)
    grid = validated.grid
    mask = runner_mod.build_mask(validated)
    ghost = runner_mod.build_ghost(validated, mask)
    if ghost is None:
        raise ConfigurationError("cylinder campaign needs Tier C ghosts")
    node = sdfmod.resolve_config_geometry(validated.config["geometry"])
    if node is None:
        raise ConfigurationError("cylinder campaign needs an SDF tree")
    mesh = SurfaceMesh(grid, node, ghost, maskmod.as_solid(mask, grid))
    rho = float(validated.config["materials"]["rho"])
    mu = float(validated.config["materials"]["mu"])
    times: list[float] = []
    cds: list[float] = []
    cls: list[float] = []

    def _sample(state: SimState, _grid: Grid, _step: int, sim_time: float) -> None:
        del _step
        fx, fy, _ = forces_on_state(state, _grid, mesh, ghost, rho, mu)
        cd, cl = coefficients(fx, fy, rho, U_INF, D, _grid.Lz)
        times.append(sim_time)
        cds.append(cd)
        cls.append(cl)

    start = _time.perf_counter()
    result = runner_mod.run(validated, boundary_hook=_sample)
    wall = _time.perf_counter() - start
    fx, fy, _ = forces_on_state(result.state, grid, mesh, ghost, rho, mu)
    cd, cl = coefficients(fx, fy, rho, U_INF, D, grid.Lz)
    times.append(result.state.t)
    cds.append(cd)
    cls.append(cl)
    analysis: StResult | None = None
    if result.outcome == "completed" and result.state.t >= WINDOW_START:
        analysis = analyse_window(np.array(times), np.array(cds), np.array(cls))
    return SeedResult(
        seed=seed,
        outcome=result.outcome,
        steps=result.steps_taken,
        wall_time=wall,
        times=np.array(times),
        cds=np.array(cds),
        cls=np.array(cls),
        analysis=analysis,
    )


def analyse_window(
    times: NDArray[np.float64],
    cds: NDArray[np.float64],
    cls: NDArray[np.float64],
    t_start: float = WINDOW_START,
    d: float = D,
    u_inf: float = U_INF,
) -> StResult:
    """Mean Cd plus FFT Strouhal with a zero-crossing cross-check."""
    sel = times >= t_start
    if int(sel.sum()) < 16:
        raise ConfigurationError("cylinder: averaging window holds too few samples")
    t = np.ascontiguousarray(times[sel], dtype=np.float64)
    cd = np.ascontiguousarray(cds[sel], dtype=np.float64)
    cl = np.ascontiguousarray(cls[sel], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, cd, cl = t[order], cd[order], cl[order]
    dt_med = float(np.median(np.diff(t)))
    if dt_med <= 0.0:
        raise ConfigurationError("cylinder: non-increasing sample times")
    grid_t = np.arange(t[0], t[-1] + 0.5 * dt_med, dt_med)
    cl_u = np.interp(grid_t, t, cl)
    cd_mean = float(cd.mean())
    cl_mean = float(cl.mean())
    resid = cl_u - cl_u.mean()
    cl_rms = float(np.sqrt(float((resid**2).mean())))
    spectrum = np.fft.rfft(resid)
    mags = np.abs(spectrum)
    mags[0] = 0.0
    peak = int(np.argmax(mags))
    if peak <= 0 or peak >= mags.size - 1 or mags[peak] == 0.0:
        raise ConfigurationError("cylinder: no interior FFT peak for St")
    left, mid, right = mags[peak - 1], mags[peak], mags[peak + 1]
    denom = left - 2.0 * mid + right
    delta = 0.5 * (left - right) / denom if denom != 0.0 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    df = 1.0 / (grid_t.size * dt_med)
    freq_fft = (peak + delta) * df
    signs = np.sign(resid)
    signs[signs == 0.0] = 1.0
    crossings = np.count_nonzero(signs[1:] != signs[:-1])
    cycles = crossings // 2
    span = float(grid_t[-1] - grid_t[0])
    freq_zc = (cycles / span) if span > 0.0 and cycles > 0 else 0.0
    return StResult(
        st=freq_fft * d / u_inf,
        freq_fft=freq_fft,
        freq_zero_crossing=freq_zc,
        cycles=int(cycles),
        cd_mean=cd_mean,
        cl_mean=cl_mean,
        cl_rms=cl_rms,
    )
