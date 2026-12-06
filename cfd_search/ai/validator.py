"""Validator child entrypoint: single validation or full cycle (S8.3/SBX-03)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cfd_search.ai import mutations
from cfd_search.serialize import canonical, driver, jsonlog
from cfd_search.serialize.config import validate_config
from cfd_search.solver import invariants
from cfd_search.solver.exceptions import BaselineError


def _verdict_json(verdict: mutations.Verdict) -> dict[str, Any]:
    return {"accepted": verdict.accepted, "reason": verdict.reason, "detail": verdict.detail}


def _cycle_run_id(base_run_id: str, mutation_id: str) -> str:
    """Derive a config-valid run id for the mutated run (sanitized)."""
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", f"{base_run_id}-{mutation_id}")
    return clean[:64] or "cycle"


def _require_schemas(schemas_dir: str) -> None:
    """Pin the expected local-schema input set (content ships with the package)."""
    needle = Path(schemas_dir) / "mutation.schema.json"
    if not needle.is_file():
        raise FileNotFoundError(f"local schemas missing: {needle}")


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate one mutation file against a pinned baseline copy (child)."""
    _require_schemas(args.schemas)
    try:
        raw = Path(args.mutation).read_bytes()
    except OSError as exc:
        print(json.dumps({"accepted": False, "reason": "mutation_unreadable", "detail": str(exc)}))
        return 0
    try:
        mutation = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(json.dumps({"accepted": False, "reason": "malformed_json", "detail": str(exc)}))
        return 0
    try:
        baseline = mutations.load_verified_baseline_file(args.baseline, args.expected_sha256)
    except BaselineError as exc:
        print(json.dumps({"accepted": False, "reason": "baseline_unavailable", "detail": str(exc)}))
        return 0
    verdict = mutations.validate_mutation(mutation, baseline, restart_pending=args.restart_pending)
    print(json.dumps(_verdict_json(verdict)))
    return 0


def _judge_run(result: Any, grid: Any) -> tuple[bool, str | None]:
    if result.outcome != "completed":
        return False, result.outcome
    if result.state.phi is None:
        return False, "missing_pressure"
    finite = invariants.check_finite(
        result.state.u, result.state.v, result.state.w, result.state.phi
    )
    if not finite.passed:
        return False, "nan_detected"
    div = invariants.check_divergence(
        result.state.u, result.state.v, result.state.w, grid, result.u_ref, result.l_ref
    )
    if not div.passed:
        return False, "div_exceeded_gate"
    return True, None


def run_cycle(
    *,
    baseline_path: str | Path,
    mutation_path: str | Path,
    expected_sha256: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Validate, run, and judge one mutation (SBX-03 unattended cycle)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = "cycle"
    events: list[dict[str, Any]] = []

    def note(event: str, **data: Any) -> None:
        events.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": "info",
                "event": event,
                "run_id": run_id,
                "sequence_no": len(events) + 1,
                **data,
            }
        )

    try:
        mutation = json.loads(Path(mutation_path).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        note("mutation_received", mutation_id="<unknown>")
        note("mutation_rejected", mutation_id="<unknown>", rejection_reason="malformed_json")
        summary: dict[str, Any] = {
            "cycle_outcome": "rejected",
            "reason": "malformed_json",
            "detail": str(exc),
        }
    else:
        mutation_id = mutation.get("mutation_id") if isinstance(mutation, dict) else None
        label = str(mutation_id) if mutation_id is not None else "<unknown>"
        note("mutation_received", mutation_id=label)
        try:
            baseline = mutations.load_verified_baseline_file(baseline_path, expected_sha256)
        except BaselineError as exc:
            note("mutation_rejected", mutation_id=label, rejection_reason="baseline_unavailable")
            summary = {"cycle_outcome": "rejected_configuration", "reason": str(exc)}
        else:
            run_id = _cycle_run_id(str(baseline.get("run_id", "base")), label)
            verdict = mutations.validate_mutation(mutation, baseline)
            (out / "verdict.json").write_text(
                json.dumps(_verdict_json(verdict), indent=2), encoding="utf-8"
            )
            if not verdict.accepted:
                note("mutation_rejected", mutation_id=label, rejection_reason=verdict.reason)
                summary = {
                    "cycle_outcome": "rejected",
                    "mutation_verdict": _verdict_json(verdict),
                }
            else:
                summary = _run_accepted_cycle(out, note, baseline, mutation, label, run_id, verdict)
    with jsonlog.JsonlWriter(out / "mutation_log.jsonl") as sink:
        for record in events:
            sink.write(record)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_accepted_cycle(
    out: Path,
    note: Any,
    baseline: dict[str, Any],
    mutation: dict[str, Any],
    label: str,
    run_id: str,
    verdict: mutations.Verdict,
) -> dict[str, Any]:
    """Run and judge an accepted mutation (cycle happy path)."""
    note("mutation_validated", mutation_id=label)
    note("mutation_queued", mutation_id=label, queue_depth=1)
    applied = mutations.apply_mutation(baseline, mutation)
    applied["run_id"] = run_id
    applied["outputs"]["directory"] = str(out / "run")
    applied["checkpoint"]["directory"] = str(out / "checkpoints")
    resulting_hash = canonical.sha256_hex(canonical.canonical_bytes(applied))
    parent_hash = canonical.sha256_hex(canonical.canonical_bytes(baseline))
    fields = mutations._inventory(mutation["changes"])
    note(
        "mutation_applied",
        mutation_id=label,
        resulting_config_hash=resulting_hash,
        whitelist_fields_changed=fields,
    )
    result = driver.run_with_outputs(
        applied, original_baseline=baseline, mutation_log_ref="../mutation_log.jsonl"
    )
    grid = validate_config(applied).grid
    clean, detail = _judge_run(result, grid)
    acceptance = mutations.judge_acceptance(
        outcome=result.outcome, invariants_ok=clean, detail=detail, mutation_id=label
    )
    lineage = mutations.build_lineage(
        mutation_id=label,
        parent_hash=parent_hash,
        result_hash=resulting_hash,
        fields_changed=fields,
        validator_schema_version=mutations.SCHEMA_VERSION,
        outcome="accepted" if acceptance.accepted else "blocked",
        rejection_reason=acceptance.reason,
    )
    note("mutation_lineage", **lineage)
    return {
        "cycle_outcome": "completed" if acceptance.accepted else "blocked",
        "mutation_verdict": _verdict_json(verdict),
        "run_outcome": result.outcome,
        "acceptance": {
            "accepted": acceptance.accepted,
            "reason": acceptance.reason,
            "detail": acceptance.detail,
        },
    }


def cmd_cycle(args: argparse.Namespace) -> int:
    """Full mutation cycle with outputs (SBX-03 container command)."""
    _require_schemas(args.schemas)
    try:
        summary = run_cycle(
            baseline_path=args.baseline,
            mutation_path=args.mutation,
            expected_sha256=args.expected_sha256,
            output_dir=args.output,
        )
    except Exception:  # noqa: BLE001 - unattended: report, then nonzero
        traceback.print_exc()
        return 3
    print(json.dumps(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cfd-validator", description="M3 validator child (S8.3)")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--baseline", required=True)
    common.add_argument("--mutation", required=True)
    common.add_argument("--expected-sha256", required=True)
    common.add_argument("--schemas", required=True)
    val = sub.add_parser("validate", parents=[common])
    val.add_argument("--restart-pending", action="store_true")
    cyc = sub.add_parser("cycle", parents=[common])
    cyc.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (fixed validator command, S8.4)."""
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "cycle":
        return cmd_cycle(args)
    raise AssertionError(f"unknown command {args.command}")


if __name__ == "__main__":
    sys.exit(main())
