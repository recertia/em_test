"""AI mutation validation, application, queue, and acceptance (S8.1)."""

from __future__ import annotations

import copy
import json
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cfd_search.serialize import canonical, jschema
from cfd_search.serialize.config import MEMORY_BYTES_PER_CELL, validate_config
from cfd_search.serialize.jsonlog import envelope
from cfd_search.serialize.manifest import verify_baseline
from cfd_search.solver.exceptions import BaselineError, ConfigurationError, MutationError

SCHEMA_VERSION = "1.1.0"
MAX_PENDING_MUTATIONS = 32
MATERIAL_FRACTION = 0.20
REFINEMENT_FACTORS = frozenset({1.5, 2.0})
MIN_CELLS_PER_AXIS = 4
_BOUND_EPS = 1e-12

SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"
EventSink = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class Verdict:
    """Validation outcome: rejections are data (reason + detail), never raises."""

    accepted: bool
    reason: str | None
    detail: str | None = None


@dataclass(frozen=True)
class MutationRecord:
    """Queued validated mutation with its original-baseline hash."""

    mutation_id: str
    mutation: dict[str, Any]
    parent_hash: str


@dataclass(frozen=True)
class Acceptance:
    """Post-run acceptance outcome (AI-04 blocks on invariant violation)."""

    accepted: bool
    reason: str | None
    detail: str | None = None


def load_mutation_schema() -> dict[str, Any]:
    """Load the frozen mutation schema."""
    raw = (SCHEMAS_DIR / "mutation.schema.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


def refined_count(cells: int, factor: float) -> int:
    """Nearest int with exact .5 rounding up (S8.1 refinement rule)."""
    return int(float(cells) * float(factor) + 0.5)


def _reject(reason: str, detail: str | None = None) -> Verdict:
    return Verdict(accepted=False, reason=reason, detail=detail)


def _within_fraction(value: float, base: float, fraction: float) -> bool:
    if not base > 0.0:
        return False
    ratio = value / base
    return (1.0 - fraction) * (1.0 - _BOUND_EPS) <= ratio <= (1.0 + fraction) * (1.0 + _BOUND_EPS)


def _inventory(changes: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    material = changes.get("material")
    if isinstance(material, dict):
        fields.extend(f"material.{key}" for key in ("mu", "rho") if key in material)
    boundary = changes.get("boundary")
    if isinstance(boundary, dict):
        fields.extend(
            f"boundary.{key}"
            for key in ("inflow_velocity", "outlet_pressure_pa")
            if key in boundary
        )
    grid = changes.get("grid_refinement")
    if isinstance(grid, dict) and isinstance(grid.get("factors"), dict):
        factors: dict[str, Any] = grid["factors"]
        fields.extend(
            f"grid_refinement.factors.{axis}" for axis in ("x", "y", "z") if axis in factors
        )
    params = changes.get("geometry_parameters")
    if isinstance(params, dict):
        fields.extend(f"geometry_parameters.{name}" for name in sorted(params))
    time = changes.get("time")
    if isinstance(time, dict):
        fields.extend(f"time.{key}" for key in ("scheme", "cfl_target") if key in time)
    return fields


def _check_material(section: dict[str, Any], baseline: dict[str, Any]) -> Verdict | None:
    materials = baseline["materials"]
    for key in ("mu", "rho"):
        if key not in section:
            continue
        value = section[key]
        base = materials[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return _reject(f"material_{key}_not_a_number")
        if not value > 0.0:
            return _reject(f"material_{key}_nonpositive", f"{key}={value}")
        if not _within_fraction(float(value), float(base), MATERIAL_FRACTION):
            return _reject(
                f"material_{key}_outside_20pct",
                f"{key}={value} vs baseline={base}",
            )
    return None


def _faces_of_type(baseline: dict[str, Any], face_type: str) -> list[str]:
    faces = baseline["boundary_conditions"]
    return [name for name, face in faces.items() if face["type"] == face_type]


def _check_boundary(section: dict[str, Any], baseline: dict[str, Any]) -> Verdict | None:
    policy = baseline["baseline_mutation_policy"]
    if "inflow_velocity" in section:
        if not _faces_of_type(baseline, "uniform_inflow"):
            return _reject("boundary_inflow_undeclared", "baseline has no uniform_inflow face")
        allowed = policy["inflow_velocity_range"]
        if allowed is None:
            return _reject("boundary_inflow_no_policy_range")
        value = section["inflow_velocity"]
        if not (allowed[0] <= value <= allowed[1]):
            return _reject("boundary_inflow_out_of_range", f"{value} outside {allowed}")
    if "outlet_pressure_pa" in section:
        if not _faces_of_type(baseline, "pressure_outlet"):
            return _reject("boundary_outlet_undeclared", "baseline has no pressure_outlet face")
        allowed = policy["outlet_pressure_range_pa"]
        if allowed is None:
            return _reject("boundary_outlet_no_policy_range")
        value = section["outlet_pressure_pa"]
        if not (allowed[0] <= value <= allowed[1]):
            return _reject("boundary_outlet_out_of_range", f"{value} outside {allowed}")
    return None


def _check_refinement(section: dict[str, Any], baseline: dict[str, Any]) -> Verdict | None:
    factors = section["factors"]
    cells: list[int] = list(baseline["domain"]["cells"])
    names = ("x", "y", "z")
    for pos, axis in enumerate(names):
        if axis not in factors:
            continue
        factor = factors[axis]
        if factor not in REFINEMENT_FACTORS:
            return _reject("refinement_factor_not_allowed", f"{axis}={factor} not in {{1.5, 2.0}}")
        cells[pos] = refined_count(cells[pos], factor)
        if cells[pos] < MIN_CELLS_PER_AXIS:
            return _reject(
                "refinement_below_minimum_cells",
                f"{axis}={cells[pos]} < {MIN_CELLS_PER_AXIS}",
            )
    total = cells[0] * cells[1] * cells[2]
    limits = baseline["limits"]
    if total > limits["max_cells"]:
        return _reject("refinement_exceeds_max_cells", f"{total} > {limits['max_cells']}")
    if MEMORY_BYTES_PER_CELL * total > limits["memory_budget_bytes"]:
        return _reject(
            "refinement_exceeds_memory_budget",
            f"S10 estimate {MEMORY_BYTES_PER_CELL * total} exceeds budget",
        )
    return None


def _check_geometry(section: dict[str, Any], baseline: dict[str, Any]) -> Verdict | None:
    declared = baseline["geometry"]["parameters"]
    for name, value in section.items():
        spec = declared.get(name)
        if spec is None:
            return _reject("geometry_parameter_undeclared", name)
        if not (spec["min"] <= value <= spec["max"]):
            return _reject(
                "geometry_parameter_out_of_bounds",
                f"{name}={value} outside [{spec['min']}, {spec['max']}]",
            )
    return None


def _check_time(section: dict[str, Any]) -> Verdict | None:
    if "cfl_target" in section:
        value = section["cfl_target"]
        if not (0.0 < value <= 1.0):
            return _reject("time_cfl_out_of_range", f"cfl_target={value}")
    return None


def validate_mutation(
    mutation: Any, baseline: dict[str, Any], *, restart_pending: bool = False
) -> Verdict:
    """Validate an untrusted mutation against the ORIGINAL baseline (S8.1).

    Rejections are returned as verdicts (never raised); only programmer
    errors on the trusted baseline raise.
    """
    if not isinstance(mutation, dict):
        return _reject("not_an_object", f"got {type(mutation).__name__}")
    try:
        jschema.validate(load_mutation_schema(), mutation)
    except ConfigurationError as exc:
        return _reject("schema_violation", str(exc))
    if restart_pending:
        return _reject("restart_with_mutation", "restart+mutation in one request")
    changes: dict[str, Any] = mutation["changes"]
    if not _inventory(changes):
        return _reject("empty_changes", "at least one change is required")
    checks: dict[str, Callable[[dict[str, Any]], Verdict | None]] = {
        "material": lambda section: _check_material(section, baseline),
        "boundary": lambda section: _check_boundary(section, baseline),
        "grid_refinement": lambda section: _check_refinement(section, baseline),
        "geometry_parameters": lambda section: _check_geometry(section, baseline),
        "time": _check_time,
    }
    for key, check in checks.items():
        if key in changes:
            failed = check(changes[key])
            if failed is not None:
                return failed
    return Verdict(accepted=True, reason=None)


def apply_mutation(baseline: dict[str, Any], mutation: dict[str, Any]) -> dict[str, Any]:
    """Apply a pre-validated mutation to a baseline copy (re-validated).

    Material applies before boundary so outlet phi=p/rho uses the new rho.
    Raises MutationError when the result fails full config validation.
    """
    verdict = validate_mutation(mutation, baseline)
    if not verdict.accepted:
        raise MutationError(f"cannot apply rejected mutation: {verdict.reason}")
    applied = copy.deepcopy(baseline)
    changes: dict[str, Any] = mutation["changes"]
    material = changes.get("material", {})
    for key in ("mu", "rho"):
        if key in material:
            applied["materials"][key] = material[key]
    boundary = changes.get("boundary", {})
    if "inflow_velocity" in boundary:
        for name in _faces_of_type(applied, "uniform_inflow"):
            applied["boundary_conditions"][name]["normal_value"] = boundary["inflow_velocity"]
    if "outlet_pressure_pa" in boundary:
        phi = boundary["outlet_pressure_pa"] / applied["materials"]["rho"]
        for name in _faces_of_type(applied, "pressure_outlet"):
            applied["boundary_conditions"][name]["pressure_value"] = phi
    grid = changes.get("grid_refinement")
    if grid is not None:
        factors: dict[str, Any] = grid["factors"]
        cells: list[int] = list(applied["domain"]["cells"])
        for pos, axis in enumerate(("x", "y", "z")):
            if axis in factors:
                cells[pos] = refined_count(cells[pos], factors[axis])
        applied["domain"]["cells"] = cells
    params = changes.get("geometry_parameters", {})
    for name, value in params.items():
        applied["geometry"]["parameters"][name]["value"] = value
    time = changes.get("time", {})
    for key in ("scheme", "cfl_target"):
        if key in time:
            applied["time"][key] = time[key]
    try:
        validate_config(applied)
    except ConfigurationError as exc:
        raise MutationError(f"applied mutation failed config validation: {exc}") from exc
    return applied


def build_lineage(
    *,
    mutation_id: str,
    parent_hash: str,
    result_hash: str,
    fields_changed: list[str],
    validator_schema_version: str,
    outcome: str,
    rejection_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble the S7.6 mutation lineage record."""
    return {
        "mutation_id": mutation_id,
        "parent_config_hash": parent_hash,
        "resulting_config_hash": result_hash,
        "whitelist_fields_changed": list(fields_changed),
        "validator_schema_version": validator_schema_version,
        "outcome": outcome,
        "rejection_reason": rejection_reason,
    }


def load_verified_baseline_file(path: str | Path, expected_sha256: str) -> dict[str, Any]:
    """Load a baseline copy pinned by an expected hash (validator child form)."""
    raw: bytes
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise BaselineError(f"baseline unreadable: {exc}") from exc
    digest = canonical.sha256_hex(raw)
    if digest.lower() != expected_sha256.lower():
        raise BaselineError("baseline hash mismatch: fail closed")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineError(f"baseline malformed: {exc}") from exc
    if not isinstance(obj, dict):
        raise BaselineError("baseline malformed: not an object")
    return obj


def load_run_baseline(
    outputs_dir: str | Path, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Load a run baseline via its sidecar, optionally pinned (MUT-05)."""
    if not verify_baseline(outputs_dir):
        raise BaselineError("baseline missing or hash mismatch: fail closed")
    path = Path(outputs_dir) / "baseline" / "baseline_config.json"
    raw = path.read_bytes()
    if expected_sha256 is not None and canonical.sha256_hex(raw).lower() != expected_sha256.lower():
        raise BaselineError("baseline hash mismatch vs expected: fail closed")
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise BaselineError("baseline malformed: not an object")
    return obj


def judge_acceptance(
    *, outcome: str, invariants_ok: bool, detail: str | None, mutation_id: str
) -> Acceptance:
    """Judge a mutated run: only completed + invariant-clean runs pass."""
    _ = mutation_id
    if outcome != "completed":
        return Acceptance(accepted=False, reason="run_not_completed", detail=outcome)
    if not invariants_ok:
        return Acceptance(accepted=False, reason="invariant_violation", detail=detail)
    return Acceptance(accepted=True, reason=None)


class MutationQueue:
    """Sequential FIFO mutation queue (never parallel, max 32 pending)."""

    def __init__(self, run_id: str | None = None) -> None:
        self._pending: deque[MutationRecord] = deque()
        self.solve_active = False
        self._run_id = run_id
        self._seq = 0
        self._seq_lock = threading.Lock()

    def bind_run(self, run_id: str) -> None:
        """Bind the S7.6 envelope to a run (sequence restarts at 1)."""
        with self._seq_lock:
            self._run_id = run_id
            self._seq = 0

    def __len__(self) -> int:
        return len(self._pending)

    def _emit(self, sink: EventSink | None, record: dict[str, Any]) -> None:
        if sink is None:
            return
        if self._run_id is None:
            sink(record)
            return
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        event = str(record.get("event", "log"))
        level = "warning" if event == "mutation_rejected" else "info"
        data = {key: value for key, value in record.items() if key != "event"}
        assert self._run_id is not None
        sink(envelope(self._run_id, seq, level, event, **data))

    def submit(
        self,
        mutation: Any,
        baseline: dict[str, Any],
        *,
        event_sink: EventSink | None = None,
        restart_pending: bool = False,
    ) -> Verdict:
        """Validate and enqueue (rejects never queue; emits JSONL events)."""
        mutation_id = mutation.get("mutation_id") if isinstance(mutation, dict) else None
        label = str(mutation_id) if mutation_id is not None else "<unknown>"
        self._emit(event_sink, {"event": "mutation_received", "mutation_id": label})
        verdict = validate_mutation(mutation, baseline, restart_pending=restart_pending)
        if not verdict.accepted:
            self._emit(
                event_sink,
                {
                    "event": "mutation_rejected",
                    "mutation_id": label,
                    "rejection_reason": verdict.reason,
                },
            )
            return verdict
        assert isinstance(mutation, dict)
        if self.solve_active:
            self._emit(
                event_sink,
                {
                    "event": "mutation_rejected",
                    "mutation_id": label,
                    "rejection_reason": "solve_active",
                },
            )
            return _reject("solve_active", "running solve accepts no mutation")
        if len(self._pending) >= MAX_PENDING_MUTATIONS:
            self._emit(
                event_sink,
                {
                    "event": "mutation_rejected",
                    "mutation_id": label,
                    "rejection_reason": "mutation_queue_full",
                },
            )
            return _reject("mutation_queue_full", "max 32 pending")
        parent_hash = canonical.sha256_hex(canonical.canonical_bytes(baseline))
        self._pending.append(
            MutationRecord(
                mutation_id=str(mutation["mutation_id"]),
                mutation=copy.deepcopy(mutation),
                parent_hash=parent_hash,
            )
        )
        self._emit(event_sink, {"event": "mutation_validated", "mutation_id": label})
        self._emit(
            event_sink, {"event": "mutation_queued", "mutation_id": label, "queue_depth": len(self)}
        )
        return verdict

    def drain_one(self) -> MutationRecord | None:
        """Pop the oldest pending mutation (FIFO)."""
        if not self._pending:
            return None
        return self._pending.popleft()

    def apply_next(
        self, baseline: dict[str, Any], *, event_sink: EventSink | None = None
    ) -> tuple[MutationRecord, dict[str, Any]] | None:
        """Drain one mutation, apply it, and emit the applied event."""
        record = self.drain_one()
        if record is None:
            return None
        applied = apply_mutation(baseline, record.mutation)
        resulting = canonical.sha256_hex(canonical.canonical_bytes(applied))
        self._emit(
            event_sink,
            {
                "event": "mutation_applied",
                "mutation_id": record.mutation_id,
                "resulting_config_hash": resulting,
                "whitelist_fields_changed": _inventory(record.mutation["changes"]),
            },
        )
        return record, applied
