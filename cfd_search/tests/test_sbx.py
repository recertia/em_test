"""SYS-SBX-01/02 sandbox + validator child + local cycle (S8.3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cfd_search import runner
from cfd_search.ai import sandbox, validator
from cfd_search.serialize import canonical
from cfd_search.tests.helpers import make_config

REPO = Path(__file__).resolve().parents[2]
SCHEMAS = REPO / "schemas"


def _bundle(
    tmp_path: Path, mutation: Any, baseline: dict[str, Any] | None = None
) -> dict[str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    base = baseline if baseline is not None else make_config()
    raw = canonical.canonical_bytes(base)
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_bytes(raw)
    mutation_file = tmp_path / "mutation.json"
    if isinstance(mutation, bytes):
        mutation_file.write_bytes(mutation)
    else:
        mutation_file.write_text(json.dumps(mutation), encoding="utf-8")
    return {
        "baseline": str(baseline_file),
        "mutation": str(mutation_file),
        "expected": canonical.sha256_hex(raw),
    }


def _mutation(mutation_id: str, changes: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.1.0", "mutation_id": mutation_id, "changes": changes}


def test_sbx01_timeout_kills_child_only_host_and_solve_unaffected() -> None:
    assert sandbox.VALIDATOR_TIMEOUT_S == 60.0
    code, out, _ = sandbox.run_child(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=2.0
    )
    assert code is None
    assert out == b""
    result = runner.run(make_config())
    assert result.outcome == "completed"


def test_sbx01_validator_child_timeout_verdict(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, _mutation("m", {"material": {"mu": 0.11}}))
    verdict = sandbox.run_validator_child(
        mutation_path=bundle["mutation"],
        baseline_path=bundle["baseline"],
        expected_sha256=bundle["expected"],
        schemas_dir=SCHEMAS,
        timeout_s=300.0,
    )
    assert verdict.accepted
    assert not verdict.timed_out


@pytest.mark.nightly
def test_sbx01_real_sixty_second_wall_clock() -> None:
    code, _, _ = sandbox.run_child(
        [sys.executable, "-c", "import time; time.sleep(65)"],
        timeout_s=sandbox.VALIDATOR_TIMEOUT_S,
    )
    assert code is None


def test_sbx02_traversal_injected_oob_malformed_blocked(tmp_path: Path) -> None:
    traversal = _bundle(
        tmp_path / "t",
        {
            "schema_version": "1.1.0",
            "mutation_id": "../evil",
            "changes": {"material": {"mu": 0.11}},
        },
    )
    verdict = sandbox.run_validator_child(
        mutation_path=traversal["mutation"],
        baseline_path=traversal["baseline"],
        expected_sha256=traversal["expected"],
        schemas_dir=SCHEMAS,
    )
    assert not verdict.accepted
    assert verdict.reason == "schema_violation"
    injected = _bundle(
        tmp_path / "i",
        {"schema_version": "1.1.0", "mutation_id": "m", "changes": {"network": {"open": True}}},
    )
    verdict = sandbox.run_validator_child(
        mutation_path=injected["mutation"],
        baseline_path=injected["baseline"],
        expected_sha256=injected["expected"],
        schemas_dir=SCHEMAS,
    )
    assert verdict.reason == "schema_violation"
    oob = _bundle(tmp_path / "o", _mutation("m", {"material": {"mu": -1.0}}))
    verdict = sandbox.run_validator_child(
        mutation_path=oob["mutation"],
        baseline_path=oob["baseline"],
        expected_sha256=oob["expected"],
        schemas_dir=SCHEMAS,
    )
    assert verdict.reason == "material_mu_nonpositive"
    malformed = _bundle(tmp_path / "j", b"{not json")
    verdict = sandbox.run_validator_child(
        mutation_path=malformed["mutation"],
        baseline_path=malformed["baseline"],
        expected_sha256=malformed["expected"],
        schemas_dir=SCHEMAS,
    )
    assert verdict.reason == "malformed_json"
    assert not verdict.crashed


def test_sbx02_oversized_payload_blocked_prespawn(tmp_path: Path) -> None:
    big = _mutation("m", {"material": {"mu": 0.11}})
    blob = (json.dumps(big) + " ").encode("utf-8") * (sandbox.MAX_MUTATION_BYTES // 64 + 2)
    assert len(blob) > sandbox.MAX_MUTATION_BYTES
    bundle = _bundle(tmp_path, blob)
    verdict = sandbox.run_validator_child(
        mutation_path=bundle["mutation"],
        baseline_path=bundle["baseline"],
        expected_sha256=bundle["expected"],
        schemas_dir=SCHEMAS,
    )
    assert verdict.reason == "mutation_payload_oversized"
    assert "spawn suppressed" in (verdict.detail or "")


def test_sbx_crash_maps_to_validator_crash(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, _mutation("m", {"material": {"mu": 0.11}}))
    verdict = sandbox.run_validator_child(
        mutation_path=bundle["mutation"],
        baseline_path=bundle["baseline"],
        expected_sha256=bundle["expected"],
        schemas_dir=tmp_path / "empty",
    )
    assert verdict.reason == "validator_crash"
    assert verdict.crashed


def test_sbx_baseline_tamper_fails_closed_in_child(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, _mutation("m", {"material": {"mu": 0.11}}))
    verdict = sandbox.run_validator_child(
        mutation_path=bundle["mutation"],
        baseline_path=bundle["baseline"],
        expected_sha256="0" * 64,
        schemas_dir=SCHEMAS,
    )
    assert verdict.reason == "baseline_unavailable"


def test_sbx_validate_cli_exit_zero_with_verdict(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, _mutation("m", {"material": {"mu": 0.11}}))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cfd_search.ai.validator",
            "validate",
            "--baseline",
            bundle["baseline"],
            "--mutation",
            bundle["mutation"],
            "--expected-sha256",
            bundle["expected"],
            "--schemas",
            str(SCHEMAS),
        ],
        capture_output=True,
        timeout=120,
        env=sandbox.child_env(),
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout.decode("utf-8"))["accepted"] is True


def test_sbx_cycle_local_completed(tmp_path: Path) -> None:
    base = make_config()
    bundle = _bundle(
        tmp_path, _mutation("m1", {"material": {"mu": 0.11}, "time": {"cfl_target": 0.4}}), base
    )
    summary = validator.run_cycle(
        baseline_path=bundle["baseline"],
        mutation_path=bundle["mutation"],
        expected_sha256=bundle["expected"],
        output_dir=tmp_path / "cycle",
    )
    assert summary["cycle_outcome"] == "completed"
    assert summary["run_outcome"] == "completed"
    manifest = json.loads(
        (tmp_path / "cycle" / "run" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["baseline_config_hash"] == bundle["expected"]
    assert manifest["mutation_log_ref"] == "../mutation_log.jsonl"
    log = (tmp_path / "cycle" / "mutation_log.jsonl").read_text(encoding="utf-8").splitlines()
    kinds = [json.loads(line)["event"] for line in log]
    assert kinds == [
        "mutation_received",
        "mutation_validated",
        "mutation_queued",
        "mutation_applied",
        "mutation_lineage",
    ]
    lineage = json.loads(log[-1])
    assert lineage["whitelist_fields_changed"] == ["material.mu", "time.cfl_target"]
    assert lineage["outcome"] == "accepted"


def test_sbx_cycle_rejected_and_fail_closed(tmp_path: Path) -> None:
    bad = _bundle(tmp_path / "r", _mutation("m", {"material": {"mu": -1.0}}))
    summary = validator.run_cycle(
        baseline_path=bad["baseline"],
        mutation_path=bad["mutation"],
        expected_sha256=bad["expected"],
        output_dir=tmp_path / "rej",
    )
    assert summary["cycle_outcome"] == "rejected"
    assert not (tmp_path / "rej" / "run").exists()
    good = _bundle(tmp_path / "c", _mutation("m", {"material": {"mu": 0.11}}))
    summary = validator.run_cycle(
        baseline_path=good["baseline"],
        mutation_path=good["mutation"],
        expected_sha256="f" * 64,
        output_dir=tmp_path / "fc",
    )
    assert summary["cycle_outcome"] == "rejected_configuration"
