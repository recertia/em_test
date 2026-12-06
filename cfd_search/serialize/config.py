"""Run-configuration schemas and validation, M0 subset (SPEC S7.1)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from cfd_search.solver.boundary import DomainBCs, FaceBC
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.poisson import PRESSURE_MAX_ITER, PRESSURE_RTOL

SCHEMA_VERSION = "1.1.0"
RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
MMS_IDS = frozenset({"mms_b1", "mms_b2", "mms_b4"})
CYLINDER_IDS = frozenset({"cylinder_base", "cylinder_perturbed"})
ANALYTIC_IDS = MMS_IDS | CYLINDER_IDS
SCHEMES = frozenset({"explicit-ref", "ab2-cn"})
RUN_MODES = frozenset({"unsteady", "steady"})
DT_MODES = frozenset({"computed", "fixed"})
PRESSURE_METHODS = frozenset({"auto", "direct", "pcg"})
VELOCITY_KINDS = frozenset({"zero", "uniform", "named_analytic"})
PRESSURE_KINDS = frozenset({"zero", "projected_initial"})
FORCE_KINDS = frozenset({"none", "constant", "manufactured"})
GEOMETRY_TIERS = frozenset({"none", "A", "B", "C"})
SDF_KINDS = frozenset(
    {"sphere", "box", "plane", "finite_cylinder", "union", "intersection", "difference"}
)
MEMORY_BYTES_PER_CELL = 240

REQUIRED_TOP_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "benchmark_id",
        "sensitivity_run",
        "domain",
        "materials",
        "boundary_conditions",
        "geometry",
        "initial_condition",
        "body_force",
        "time",
        "pressure",
        "checkpoint",
        "outputs",
        "features",
        "probes",
        "random",
        "characteristics",
        "limits",
        "baseline_mutation_policy",
    }
)
ALLOWED_TOP_FIELDS = REQUIRED_TOP_FIELDS | {"steady"}


@dataclass(frozen=True)
class ValidatedConfig:
    """Accepted configuration with built grid and boundary map."""

    config: dict[str, Any]
    grid: Grid
    bcs: DomainBCs


def _fail(path: str, reason: str) -> NoReturn:
    raise ConfigurationError(f"{path}: {reason}")


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    return value


def _no_unknown(obj: dict[str, Any], allowed: frozenset[str], path: str) -> None:
    for key in obj:
        if key not in allowed:
            _fail(path, f"unknown field '{key}'")


def _required(obj: dict[str, Any], key: str, path: str) -> Any:
    if key not in obj:
        _fail(path, f"missing required field '{key}'")
    return obj[key]


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, "must be a number")
    result = float(value)
    if not math.isfinite(result):
        _fail(path, "must be finite")
    return result


def _positive_number(value: Any, path: str) -> float:
    result = _number(value, path)
    if result <= 0.0:
        _fail(path, "must be > 0")
    return result


def _integer(value: Any, path: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, "must be an integer")
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, "must be a string")
    return value


def _nonempty_text(value: Any, path: str) -> str:
    text = _text(value, path)
    if text == "":
        _fail(path, "must be nonempty")
    return text


def _flag(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _enum(value: Any, options: frozenset[str], path: str) -> str:
    text = _text(value, path)
    if text not in options:
        _fail(path, f"must be one of {sorted(options)}, got {text!r}")
    return text


def validate_config(obj: Any) -> ValidatedConfig:
    """Validate a production run configuration (raises on any violation)."""
    root = _mapping(obj, "config")
    _no_unknown(root, ALLOWED_TOP_FIELDS, "config")
    for field in REQUIRED_TOP_FIELDS:
        if field not in root:
            _fail("config", f"missing required field '{field}'")
    if root["schema_version"] != SCHEMA_VERSION:
        _fail("config.schema_version", f"must be {SCHEMA_VERSION!r}")
    run_id = _text(root["run_id"], "config.run_id")
    if RUN_ID_RE.fullmatch(run_id) is None:
        _fail("config.run_id", "must match [A-Za-z0-9_-]{1,64}")
    benchmark_id = root["benchmark_id"]
    if benchmark_id is not None:
        _text(benchmark_id, "config.benchmark_id")
    sensitivity_run = _flag(root["sensitivity_run"], "config.sensitivity_run")
    grid = _validate_domain(root["domain"])
    _validate_materials(root["materials"])
    bcs = _validate_bcs(root["boundary_conditions"], grid)
    _validate_geometry(root["geometry"])
    _validate_initial_condition(root["initial_condition"])
    _validate_body_force(root["body_force"])
    run_mode = _validate_time(root["time"])
    _validate_steady(root, run_mode)
    method = _validate_pressure(root["pressure"], sensitivity_run)
    _reject_direct_with_dirichlet(method, bcs)
    _validate_checkpoint(root["checkpoint"])
    _validate_outputs(root["outputs"])
    _validate_features(root["features"])
    _validate_probes(root["probes"], grid)
    _validate_random(root["random"])
    _validate_characteristics(root["characteristics"])
    max_cells, budget = _validate_limits(root["limits"])
    check_limits(grid.nx, grid.ny, grid.nz, max_cells, budget)
    _validate_mutation_policy(root["baseline_mutation_policy"])
    _validate_geometry_scope(root)
    return ValidatedConfig(config=root, grid=grid, bcs=bcs)


def _validate_geometry_scope(root: dict[str, Any]) -> None:
    tier = root["geometry"]["tier"]
    has_sdf = root["geometry"]["sdf"] != "none"
    if tier in ("B", "C") and not has_sdf:
        _fail("geometry.sdf", f"tier {tier} requires an SDF tree")
    if tier in ("none", "A") and has_sdf:
        _fail("geometry.sdf", f"tier {tier} takes no SDF tree")
    vel = root["initial_condition"]["velocity"]
    if vel.get("kind") == "named_analytic" and vel.get("analytic_id") in CYLINDER_IDS:
        if tier not in ("B", "C"):
            _fail("geometry.tier", "cylinder ICs require tier B or C")


def validate_run_request(
    obj: Any, *, restart_from: str | None = None, mutation: dict[str, Any] | None = None
) -> ValidatedConfig:
    """Validate a config plus run-request options (restart/mutation)."""
    validated = validate_config(obj)
    if restart_from is not None and mutation is not None:
        _fail("run_request", "restart+mutation combined in one request")
    if restart_from is not None:
        _nonempty_text(restart_from, "run_request.restart_from")
    if mutation is not None:
        _mapping(mutation, "run_request.mutation")
    return validated


def check_limits(nx: int, ny: int, nz: int, max_cells: int, memory_budget_bytes: int) -> None:
    """Pre-allocation gate: S10 estimate and cell cap (refuses explicitly)."""
    total = nx * ny * nz
    if total > max_cells:
        _fail("limits", f"cell count {total} exceeds max_cells {max_cells}")
    estimate = MEMORY_BYTES_PER_CELL * total
    if estimate > memory_budget_bytes:
        _fail(
            "limits",
            f"memory estimate {estimate} exceeds memory_budget_bytes {memory_budget_bytes}",
        )


def load_config_file(path: str | Path) -> ValidatedConfig:
    """Load, parse (finite JSON, no duplicate keys), and validate a file."""
    try:
        obj = json.loads(
            Path(path).read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicates,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ConfigurationError(f"invalid config JSON: {exc}") from exc
    return validate_config(obj)


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-finite constant {value} (canonical JSON forbids NaN/Inf)")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field '{key}'")
        obj[key] = value
    return obj


def _validate_domain(obj: Any) -> Grid:
    dom = _mapping(obj, "domain")
    _no_unknown(dom, frozenset({"bounds", "cells"}), "domain")
    bounds = _required(dom, "bounds", "domain")
    cells = _required(dom, "cells", "domain")
    if not isinstance(bounds, list) or len(bounds) != 3:
        _fail("domain.bounds", "must be [[x0,x1],[y0,y1],[z0,z1]]")
    spans: list[tuple[float, float]] = []
    for axis, span in zip("xyz", bounds):
        if not isinstance(span, list) or len(span) != 2:
            _fail(f"domain.bounds.{axis}", "must be [lo, hi]")
        lo = _number(span[0], f"domain.bounds.{axis}[0]")
        hi = _number(span[1], f"domain.bounds.{axis}[1]")
        if not hi > lo:
            _fail(f"domain.bounds.{axis}", "hi must exceed lo")
        spans.append((lo, hi))
    if not isinstance(cells, list) or len(cells) != 3:
        _fail("domain.cells", "must be [Nx, Ny, Nz]")
    counts = [_integer(c, f"domain.cells[{i}]", minimum=4) for i, c in enumerate(cells)]
    (x0, x1), (y0, y1), (z0, z1) = spans
    return Grid(nx=counts[0], ny=counts[1], nz=counts[2], x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)


def _validate_materials(obj: Any) -> None:
    mat = _mapping(obj, "materials")
    _no_unknown(mat, frozenset({"rho", "mu"}), "materials")
    _positive_number(_required(mat, "rho", "materials"), "materials.rho")
    _positive_number(_required(mat, "mu", "materials"), "materials.mu")


def _validate_bcs(obj: Any, grid: Grid) -> DomainBCs:
    raw = _mapping(obj, "boundary_conditions")
    names = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    _no_unknown(raw, frozenset(names), "boundary_conditions")
    faces: dict[str, FaceBC] = {}
    for name in names:
        entry = _mapping(_required(raw, name, "boundary_conditions"), f"boundary_conditions.{name}")
        allowed = frozenset(
            {"type", "normal_value", "tangential_values", "pressure_type", "pressure_value"}
        )
        _no_unknown(entry, allowed, f"boundary_conditions.{name}")
        face_type = _text(_required(entry, "type", name), f"{name}.type")
        normal_value = _number(_required(entry, "normal_value", name), f"{name}.normal_value")
        tangents = _required(entry, "tangential_values", name)
        if not isinstance(tangents, list) or len(tangents) != 2:
            _fail(f"{name}.tangential_values", "must be [t1, t2]")
        tvals = (
            _number(tangents[0], f"{name}.tangential_values[0]"),
            _number(tangents[1], f"{name}.tangential_values[1]"),
        )
        pressure_type = _text(_required(entry, "pressure_type", name), f"{name}.pressure_type")
        pressure_value = _number(_required(entry, "pressure_value", name), f"{name}.pressure_value")
        faces[name] = FaceBC(
            face_type=face_type,
            normal_value=normal_value,
            tangential_values=tvals,
            pressure_type=pressure_type,
            pressure_value=pressure_value,
        )
    bcs = DomainBCs(
        x_min=faces["x_min"],
        x_max=faces["x_max"],
        y_min=faces["y_min"],
        y_max=faces["y_max"],
        z_min=faces["z_min"],
        z_max=faces["z_max"],
    )
    bcs.validate(grid)
    return bcs


def _validate_geometry(obj: Any) -> None:
    geo = _mapping(obj, "geometry")
    _no_unknown(geo, frozenset({"tier", "sdf", "parameters"}), "geometry")
    _enum(_required(geo, "tier", "geometry"), GEOMETRY_TIERS, "geometry.tier")
    params = _mapping(_required(geo, "parameters", "geometry"), "geometry.parameters")
    resolved: dict[str, float] = {}
    for name, spec in params.items():
        entry = _mapping(spec, f"geometry.parameters.{name}")
        _no_unknown(entry, frozenset({"value", "min", "max"}), f"geometry.parameters.{name}")
        value = _number(_required(entry, "value", name), f"{name}.value")
        lo = _number(_required(entry, "min", name), f"{name}.min")
        hi = _number(_required(entry, "max", name), f"{name}.max")
        if lo > value or value > hi:
            _fail(f"geometry.parameters.{name}", "value outside [min, max]")
        resolved[name] = value
    sdf = _required(geo, "sdf", "geometry")
    if sdf != "none":
        _validate_sdf_node(sdf, resolved, "geometry.sdf")


def _scalar(value: Any, params: dict[str, float], path: str) -> float:
    if isinstance(value, dict):
        _no_unknown(value, frozenset({"parameter"}), path)
        name = _text(_required(value, "parameter", path), f"{path}.parameter")
        if name not in params:
            _fail(path, f"unknown parameter '{name}'")
        return params[name]
    return _number(value, path)


def _vec3(value: Any, params: dict[str, float], path: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        _fail(path, "must be [x, y, z]")
    parts = tuple(_scalar(v, params, f"{path}[{i}]") for i, v in enumerate(value))
    return parts[0], parts[1], parts[2]


def _unit_vec3(value: Any, params: dict[str, float], path: str) -> None:
    x, y, z = _vec3(value, params, path)
    norm = math.sqrt(x * x + y * y + z * z)
    if abs(norm - 1.0) > 1e-12:
        _fail(path, "must be a unit vector")


def _validate_sdf_node(node: Any, params: dict[str, float], path: str) -> None:
    entry = _mapping(node, path)
    kind = _enum(_required(entry, "node", path), SDF_KINDS, f"{path}.node")
    if kind in ("union", "intersection"):
        _no_unknown(entry, frozenset({"node", "children"}), path)
        children = _required(entry, "children", path)
        if not isinstance(children, list) or len(children) < 2:
            _fail(path, f"{kind} needs >= 2 children")
        for i, child in enumerate(children):
            _validate_sdf_node(child, params, f"{path}.children[{i}]")
    elif kind == "difference":
        _no_unknown(entry, frozenset({"node", "children"}), path)
        children = _required(entry, "children", path)
        if not isinstance(children, list) or len(children) != 2:
            _fail(path, "difference needs exactly 2 children")
        for i, child in enumerate(children):
            _validate_sdf_node(child, params, f"{path}.children[{i}]")
    elif kind == "sphere":
        _no_unknown(entry, frozenset({"node", "center", "radius"}), path)
        _vec3(_required(entry, "center", path), params, f"{path}.center")
        radius = _scalar(_required(entry, "radius", path), params, f"{path}.radius")
        if radius <= 0.0:
            _fail(f"{path}.radius", "must be > 0")
    elif kind == "box":
        _no_unknown(entry, frozenset({"node", "center", "half_extents"}), path)
        _vec3(_required(entry, "center", path), params, f"{path}.center")
        extents = _required(entry, "half_extents", path)
        if not isinstance(extents, list) or len(extents) != 3:
            _fail(f"{path}.half_extents", "must be [hx, hy, hz]")
        for i, extent in enumerate(extents):
            value = _scalar(extent, params, f"{path}.half_extents[{i}]")
            if value <= 0.0:
                _fail(f"{path}.half_extents[{i}]", "must be > 0")
    elif kind == "plane":
        _no_unknown(entry, frozenset({"node", "point", "normal"}), path)
        _vec3(_required(entry, "point", path), params, f"{path}.point")
        _unit_vec3(_required(entry, "normal", path), params, f"{path}.normal")
    else:
        _no_unknown(entry, frozenset({"node", "axis", "center", "radius", "half_length"}), path)
        _unit_vec3(_required(entry, "axis", path), params, f"{path}.axis")
        _vec3(_required(entry, "center", path), params, f"{path}.center")
        radius = _scalar(_required(entry, "radius", path), params, f"{path}.radius")
        if radius <= 0.0:
            _fail(f"{path}.radius", "must be > 0")
        half = _scalar(_required(entry, "half_length", path), params, f"{path}.half_length")
        if half <= 0.0:
            _fail(f"{path}.half_length", "must be > 0")


def _vec3_plain(value: Any, path: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        _fail(path, "must be [x, y, z]")
    parts = tuple(_number(v, f"{path}[{i}]") for i, v in enumerate(value))
    return parts[0], parts[1], parts[2]


def _validate_initial_condition(obj: Any) -> None:
    ic = _mapping(obj, "initial_condition")
    _no_unknown(ic, frozenset({"velocity", "pressure"}), "initial_condition")
    vel = _mapping(_required(ic, "velocity", "initial_condition"), "initial_condition.velocity")
    kind = _enum(_required(vel, "kind", "velocity"), VELOCITY_KINDS, "velocity.kind")
    if kind == "uniform":
        _no_unknown(vel, frozenset({"kind", "vector"}), "velocity")
        _vec3_plain(_required(vel, "vector", "velocity"), "velocity.vector")
    elif kind == "named_analytic":
        _no_unknown(vel, frozenset({"kind", "analytic_id"}), "velocity")
        ident = _text(_required(vel, "analytic_id", "velocity"), "velocity.analytic_id")
        if ident not in ANALYTIC_IDS:
            _fail("velocity.analytic_id", f"unknown analytic_id {ident!r}")
    else:
        _no_unknown(vel, frozenset({"kind"}), "velocity")
    pre = _mapping(_required(ic, "pressure", "initial_condition"), "initial_condition.pressure")
    _no_unknown(pre, frozenset({"kind"}), "pressure")
    pressure_kind = _enum(_required(pre, "kind", "pressure"), PRESSURE_KINDS, "pressure.kind")
    if (
        kind == "named_analytic"
        and vel["analytic_id"] in CYLINDER_IDS
        and pressure_kind != "projected_initial"
    ):
        _fail("initial_condition.pressure.kind", "cylinder ICs require projected_initial")


def _validate_body_force(obj: Any) -> None:
    force = _mapping(obj, "body_force")
    kind = _enum(_required(force, "kind", "body_force"), FORCE_KINDS, "body_force.kind")
    if kind == "constant":
        _no_unknown(force, frozenset({"kind", "vector_acceleration"}), "body_force")
        vec = _required(force, "vector_acceleration", "body_force")
        _vec3_plain(vec, "body_force.vector_acceleration")
    elif kind == "manufactured":
        _no_unknown(force, frozenset({"kind", "manufactured_id"}), "body_force")
        ident = _text(
            _required(force, "manufactured_id", "body_force"), "body_force.manufactured_id"
        )
        if ident not in MMS_IDS:
            _fail("body_force.manufactured_id", f"unknown manufactured_id {ident!r}")
    else:
        _no_unknown(force, frozenset({"kind"}), "body_force")


def _validate_time(obj: Any) -> str:
    time = _mapping(obj, "time")
    _no_unknown(
        time,
        frozenset(
            {"scheme", "run_mode", "t_end", "dt_mode", "dt_fixed", "cfl_target", "max_steps"}
        ),
        "time",
    )
    _enum(_required(time, "scheme", "time"), SCHEMES, "time.scheme")
    run_mode = _enum(_required(time, "run_mode", "time"), RUN_MODES, "time.run_mode")
    _positive_number(_required(time, "t_end", "time"), "time.t_end")
    dt_mode = _enum(_required(time, "dt_mode", "time"), DT_MODES, "time.dt_mode")
    dt_fixed = _required(time, "dt_fixed", "time")
    if dt_mode == "fixed":
        _positive_number(dt_fixed, "time.dt_fixed")
    elif dt_fixed is not None:
        _fail("time.dt_fixed", "must be null unless dt_mode is fixed")
    cfl = _number(_required(time, "cfl_target", "time"), "time.cfl_target")
    if not 0.0 < cfl <= 1.0:
        _fail("time.cfl_target", "must be in (0, 1]")
    _integer(_required(time, "max_steps", "time"), "time.max_steps", minimum=1)
    return run_mode


def _validate_steady(root: dict[str, Any], run_mode: str) -> None:
    if run_mode == "steady":
        steady = _mapping(_required(root, "steady", "config"), "steady")
        _no_unknown(
            steady, frozenset({"residual_tolerance", "sustain_steps", "max_steps"}), "steady"
        )
        _positive_number(
            _required(steady, "residual_tolerance", "steady"), "steady.residual_tolerance"
        )
        _integer(_required(steady, "sustain_steps", "steady"), "steady.sustain_steps", minimum=1)
        _integer(_required(steady, "max_steps", "steady"), "steady.max_steps", minimum=1)
    elif "steady" in root:
        _fail("config.steady", "steady block only if run_mode is steady")


def _validate_pressure(obj: Any, sensitivity_run: bool) -> str:
    pressure = _mapping(obj, "pressure")
    _no_unknown(pressure, frozenset({"method", "rtol", "max_iter"}), "pressure")
    method = _enum(_required(pressure, "method", "pressure"), PRESSURE_METHODS, "pressure.method")
    if "rtol" in pressure:
        value = _number(pressure["rtol"], "pressure.rtol")
        if value <= 0.0:
            _fail("pressure.rtol", "must be > 0")
        if not sensitivity_run and value != PRESSURE_RTOL:
            _fail("pressure.rtol", "differs from frozen 1e-10 (production)")
    if "max_iter" in pressure:
        value = _integer(pressure["max_iter"], "pressure.max_iter", minimum=1)
        if not sensitivity_run and value != PRESSURE_MAX_ITER:
            _fail("pressure.max_iter", "differs from frozen 2000 (production)")
    return method


def _reject_direct_with_dirichlet(method: str, bcs: DomainBCs) -> None:
    if method == "direct":
        for _, face in bcs.items():
            if face.pressure_type == "dirichlet":
                _fail("pressure.method", "'direct' with Dirichlet pressure axis")


def _validate_checkpoint(obj: Any) -> None:
    checkpoint = _mapping(obj, "checkpoint")
    _no_unknown(checkpoint, frozenset({"interval_steps", "directory"}), "checkpoint")
    _integer(
        _required(checkpoint, "interval_steps", "checkpoint"),
        "checkpoint.interval_steps",
        minimum=1,
    )
    _nonempty_text(_required(checkpoint, "directory", "checkpoint"), "checkpoint.directory")


def _validate_outputs(obj: Any) -> None:
    outputs = _mapping(obj, "outputs")
    _no_unknown(
        outputs,
        frozenset(
            {
                "directory",
                "snapshot_interval_steps",
                "feature_interval_steps",
                "overwrite_policy",
                "stl",
            }
        ),
        "outputs",
    )
    _nonempty_text(_required(outputs, "directory", "outputs"), "outputs.directory")
    _integer(
        _required(outputs, "snapshot_interval_steps", "outputs"),
        "outputs.snapshot_interval_steps",
        minimum=0,
    )
    _integer(
        _required(outputs, "feature_interval_steps", "outputs"),
        "outputs.feature_interval_steps",
        minimum=0,
    )
    policy = _text(_required(outputs, "overwrite_policy", "outputs"), "outputs.overwrite_policy")
    if policy != "reject":
        _fail("outputs.overwrite_policy", "must be 'reject'")
    stl = _mapping(_required(outputs, "stl", "outputs"), "outputs.stl")
    _no_unknown(stl, frozenset({"enabled", "path"}), "outputs.stl")
    _flag(_required(stl, "enabled", "stl"), "outputs.stl.enabled")
    if "path" in stl:
        _nonempty_text(stl["path"], "outputs.stl.path")


def _validate_features(obj: Any) -> None:
    features = _mapping(obj, "features")
    _no_unknown(features, frozenset({"q_threshold", "report_wall_shear"}), "features")
    _number(_required(features, "q_threshold", "features"), "features.q_threshold")
    _flag(_required(features, "report_wall_shear", "features"), "features.report_wall_shear")


def _validate_probes(obj: Any, grid: Grid) -> None:
    if not isinstance(obj, list):
        _fail("probes", "must be a list")
    seen: set[str] = set()
    for i, probe in enumerate(obj):
        entry = _mapping(probe, f"probes[{i}]")
        _no_unknown(entry, frozenset({"name", "indices"}), f"probes[{i}]")
        name = _nonempty_text(_required(entry, "name", "probe"), f"probes[{i}].name")
        if name in seen:
            _fail(f"probes[{i}].name", f"duplicate probe name {name!r}")
        seen.add(name)
        indices = _required(entry, "indices", "probe")
        if not isinstance(indices, list) or len(indices) != 3:
            _fail(f"probes[{i}].indices", "must be [i, j, k]")
        bounds = (grid.nx, grid.ny, grid.nz)
        for axis, (value, count) in enumerate(zip(indices, bounds)):
            number = _integer(value, f"probes[{i}].indices[{axis}]", minimum=0)
            if number >= count:
                _fail(f"probes[{i}].indices[{axis}]", "out of range")


def _validate_random(obj: Any) -> None:
    random = _mapping(obj, "random")
    _no_unknown(random, frozenset({"seed"}), "random")
    seed = _integer(_required(random, "seed", "random"), "random.seed", minimum=0)
    if seed > 2**64 - 1:
        _fail("random.seed", "must fit uint64")


def _validate_characteristics(obj: Any) -> None:
    chars = _mapping(obj, "characteristics")
    _no_unknown(
        chars,
        frozenset({"characteristic_velocity", "forcing_velocity", "ke_bound"}),
        "characteristics",
    )
    for key in ("characteristic_velocity", "forcing_velocity", "ke_bound"):
        value = _required(chars, key, "characteristics")
        if value is not None and _number(value, f"characteristics.{key}") <= 0.0:
            _fail(f"characteristics.{key}", "must be > 0 or null")


def _validate_limits(obj: Any) -> tuple[int, int]:
    limits = _mapping(obj, "limits")
    _no_unknown(limits, frozenset({"max_cells", "memory_budget_bytes"}), "limits")
    max_cells = _integer(_required(limits, "max_cells", "limits"), "limits.max_cells", minimum=1)
    budget = _integer(
        _required(limits, "memory_budget_bytes", "limits"),
        "limits.memory_budget_bytes",
        minimum=1,
    )
    return max_cells, budget


def _validate_range_or_null(value: Any, path: str) -> None:
    if value is None:
        return
    if not isinstance(value, list) or len(value) != 2:
        _fail(path, "must be [min, max] or null")
    lo = _number(value[0], f"{path}[0]")
    hi = _number(value[1], f"{path}[1]")
    if lo > hi:
        _fail(path, "min must not exceed max")


def _validate_mutation_policy(obj: Any) -> None:
    policy = _mapping(obj, "baseline_mutation_policy")
    _no_unknown(policy, frozenset({"inflow_velocity_range", "outlet_pressure_range_pa"}), "policy")
    _validate_range_or_null(
        _required(policy, "inflow_velocity_range", "policy"), "policy.inflow_velocity_range"
    )
    _validate_range_or_null(
        _required(policy, "outlet_pressure_range_pa", "policy"), "policy.outlet_pressure_range_pa"
    )
