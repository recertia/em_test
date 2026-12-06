"""SYS-OBS-01/02: log fields, frozen events, lineage chain (S7.6)."""

import json
import threading
from pathlib import Path
from typing import Any

from cfd_search import runner
from cfd_search.ai import control, mutations
from cfd_search.serialize import canonical
from cfd_search.serialize.config import validate_config
from cfd_search.serialize.driver import run_with_outputs
from cfd_search.serialize.jsonlog import FROZEN_EVENTS
from cfd_search.tests.helpers import make_config

S76_FROZEN = frozenset(
    {
        "run_started",
        "run_completed",
        "run_failed",
        "config_rejected",
        "step_completed",
        "pressure_solve_completed",
        "pressure_solve_failed",
        "pressure_rhs_projected",
        "helmholtz_solve_failed",
        "cfl_violation",
        "segment_landing_step",
        "checkpoint_written",
        "checkpoint_write_failed",
        "hdf5_write_failed",
        "invariant_violation",
        "restart_loaded",
        "mutation_received",
        "mutation_validated",
        "mutation_rejected",
        "mutation_queued",
        "mutation_applied",
        "snapshot_requested",
        "snapshot_served",
        "probe_requested",
        "probe_served",
        "abort_requested",
        "abort_honoured",
        "validation_timeout",
        "sandbox_rejected",
    }
)


def _mutation(ident: str, changes: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.1.0", "mutation_id": ident, "changes": changes}


def _run_jsonl(tmp_path: Path) -> list[dict[str, Any]]:
    cfg = make_config()
    cfg["outputs"]["directory"] = str(tmp_path / "outputs")
    cfg["checkpoint"]["directory"] = str(tmp_path / "checkpoints")
    result = run_with_outputs(cfg)
    assert result.outcome == "completed"
    lines = (tmp_path / "outputs" / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _assert_envelope(records: list[dict[str, Any]], run_id: str) -> None:
    assert len(records) > 0
    for index, record in enumerate(records, start=1):
        for field in ("timestamp", "level", "event", "run_id", "sequence_no"):
            assert field in record, record
        assert record["run_id"] == run_id
        assert record["sequence_no"] == index
        assert isinstance(record["timestamp"], str) and record["timestamp"]


def test_obs01_run_jsonl_fields(tmp_path: Path) -> None:
    records = _run_jsonl(tmp_path)
    _assert_envelope(records, "time-test")
    for record in records:
        assert isinstance(record["step"], int)
        assert isinstance(record["sim_time"], float)
        assert record["level"] in ("info", "warning", "error")


def test_obs01_queue_envelope_when_bound() -> None:
    base = make_config()
    events: list[dict[str, Any]] = []
    queue = mutations.MutationQueue(run_id="obs-q")
    queue.submit(_mutation("m1", {"material": {"mu": 0.11}}), base, event_sink=events.append)
    queue.submit(_mutation("bad", {"material": {"mu": -1.0}}), base, event_sink=events.append)
    _assert_envelope(events, "obs-q")
    by_event = {record["event"]: record for record in events}
    assert by_event["mutation_rejected"]["level"] == "warning"
    assert by_event["mutation_queued"]["level"] == "info"


def test_obs01_unbound_queue_stays_raw() -> None:
    base = make_config()
    events: list[dict[str, Any]] = []
    queue = mutations.MutationQueue()
    queue.submit(_mutation("m1", {"material": {"mu": 0.11}}), base, event_sink=events.append)
    assert events[0] == {"event": "mutation_received", "mutation_id": "m1"}


def test_obs01_control_envelope_when_bound() -> None:
    cfg = make_config()
    result = runner.run(cfg)
    assert result.outcome == "completed"
    grid = validate_config(cfg).grid
    events: list[dict[str, Any]] = []
    bus = control.ControlQueue()
    boundary = control.BoundaryControl(
        bus,
        abort_event=threading.Event(),
        probes=[],
        u_ref=result.u_ref,
        l_ref=result.l_ref,
        event_sink=events.append,
        run_id="obs-b",
    )
    future = bus.submit(
        {
            "schema_version": "1.1.0",
            "request_id": "00000000-0000-0000-0000-000000000001",
            "operation": "probe_request",
            "params": {"location": {"i": 0, "j": 0, "k": 0}},
        }
    )
    boundary.poll(result.state, grid, 0, 0.0)
    assert future.result(timeout=5)["status"] == "completed"
    _assert_envelope(events, "obs-b")
    assert [record["event"] for record in events] == ["probe_requested", "probe_served"]


def test_obs02_frozen_events_only(tmp_path: Path) -> None:
    assert S76_FROZEN <= FROZEN_EVENTS
    assert {"log", "mutation_lineage"} <= FROZEN_EVENTS
    records = _run_jsonl(tmp_path)
    base = make_config()
    queue = mutations.MutationQueue(run_id="obs-q2")
    queue.submit(_mutation("m1", {"material": {"mu": 0.11}}), base, event_sink=records.append)
    queue.submit(_mutation("bad", {"nope": {}}), base, event_sink=records.append)
    for record in records:
        assert record["event"] in FROZEN_EVENTS, record["event"]
    assert len(records) > 5


def test_obs02_lineage_chain_unbroken() -> None:
    base = make_config()
    base_hash = canonical.sha256_hex(canonical.canonical_bytes(base))
    queue = mutations.MutationQueue()
    queue.submit(_mutation("m1", {"material": {"mu": 0.11}}), base)
    out1 = queue.apply_next(base)
    assert out1 is not None
    record1, applied1 = out1
    hash1 = canonical.sha256_hex(canonical.canonical_bytes(applied1))
    queue.submit(_mutation("m2", {"time": {"cfl_target": 0.4}}), applied1)
    out2 = queue.apply_next(applied1)
    assert out2 is not None
    record2, applied2 = out2
    hash2 = canonical.sha256_hex(canonical.canonical_bytes(applied2))
    assert record1.parent_hash == base_hash
    assert record2.parent_hash == hash1
    lineage1 = mutations.build_lineage(
        mutation_id=record1.mutation_id,
        parent_hash=record1.parent_hash,
        result_hash=hash1,
        fields_changed=["material.mu"],
        validator_schema_version=mutations.SCHEMA_VERSION,
        outcome="accepted",
    )
    lineage2 = mutations.build_lineage(
        mutation_id=record2.mutation_id,
        parent_hash=record2.parent_hash,
        result_hash=hash2,
        fields_changed=["time.cfl_target"],
        validator_schema_version=mutations.SCHEMA_VERSION,
        outcome="accepted",
    )
    assert lineage2["parent_config_hash"] == lineage1["resulting_config_hash"] == hash1
    assert lineage1["parent_config_hash"] == base_hash
    for lineage in (lineage1, lineage2):
        for field in (
            "mutation_id",
            "parent_config_hash",
            "resulting_config_hash",
            "whitelist_fields_changed",
            "validator_schema_version",
            "outcome",
        ):
            assert field in lineage
