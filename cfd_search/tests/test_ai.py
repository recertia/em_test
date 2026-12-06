"""SYS-AI-01..05 control API: order/cancel/probe/acceptance/dedup (S8.2)."""

from __future__ import annotations

import base64
import threading
import uuid
from typing import Any

import pytest

from cfd_search import runner
from cfd_search.ai import control, mutations
from cfd_search.serialize import jschema
from cfd_search.serialize.config import validate_config
from cfd_search.solver import divgrad, invariants
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState
from cfd_search.tests.helpers import make_config


def _request(
    operation: str, params: dict[str, Any], request_id: str | None = None
) -> dict[str, Any]:
    return {
        "schema_version": "1.1.0",
        "request_id": request_id or str(uuid.uuid4()),
        "operation": operation,
        "params": params,
    }


def _solved_state() -> tuple[SimState, Grid, float, float]:
    cfg = make_config()
    result = runner.run(cfg)
    assert result.outcome == "completed"
    grid = validate_config(cfg).grid
    return result.state, grid, result.u_ref, result.l_ref


def _context(
    event_sink: control.EventSink | None = None,
    probes: list[dict[str, Any]] | None = None,
    max_snapshot_bytes: int = control.MAX_SNAPSHOT_BYTES,
) -> control.SolverContext:
    state, grid, u_ref, l_ref = _solved_state()
    return control.SolverContext(
        state=state,
        grid=grid,
        abort_event=threading.Event(),
        probes=probes or [],
        u_ref=u_ref,
        l_ref=l_ref,
        event_sink=event_sink,
        max_snapshot_bytes=max_snapshot_bytes,
    )


def test_ai01_queued_requests_served_in_order() -> None:
    ctx = _context()
    bus = control.ControlQueue()
    served: list[str] = []
    futures = [
        bus.submit(_request("probe_request", {"location": {"i": n, "j": 0, "k": 0}}))
        for n in range(3)
    ]

    def handler(request: dict[str, Any]) -> dict[str, Any]:
        served.append(request["request_id"])
        return control.serve_request(request, ctx)

    assert bus.drain(handler) == 3
    assert [future.result(timeout=5)["status"] for future in futures] == ["completed"] * 3
    assert served == [future.result(timeout=5)["request_id"] for future in futures]


def test_ai02_abort_cancelled_between_steps_with_final_ckpt() -> None:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 1e-3
    cfg["time"]["t_end"] = 0.5
    cfg["checkpoint"]["interval_steps"] = 10**9
    validated = validate_config(cfg)
    bus = control.ControlQueue()
    abort = threading.Event()
    events: list[dict[str, Any]] = []
    ckpts: list[int] = []
    started = threading.Event()

    def checkpoint_writer(state: SimState) -> str:
        ckpts.append(state.step)
        return f"ckpt-{state.step}"

    def run_sink(record: dict[str, Any]) -> None:
        events.append(record)
        if record["event"] == "step_completed" and record["step"] >= 5:
            started.set()

    boundary = control.BoundaryControl(
        bus,
        abort_event=abort,
        probes=[],
        u_ref=1.0,
        l_ref=1.0,
        event_sink=events.append,
    )
    box: dict[str, Any] = {}

    def target() -> None:
        box["result"] = runner.run(
            validated,
            should_abort=boundary.abort_hook,
            event_sink=run_sink,
            checkpoint_writer=checkpoint_writer,
            boundary_hook=boundary.poll,
        )

    worker = threading.Thread(target=target, name="ai02-solver", daemon=True)
    worker.start()
    assert started.wait(timeout=60)
    reply = bus.submit(_request("abort_request", {})).result(timeout=60)
    assert reply["status"] == "completed"
    worker.join(timeout=60)
    assert not worker.is_alive()
    result = box["result"]
    assert result.outcome == "cancelled"
    assert ckpts == [result.state.step]
    kinds = [record["event"] for record in events]
    assert "abort_requested" in kinds
    assert kinds.count("abort_honoured") == 1


def test_ai03_probe_mapping_corner_and_named() -> None:
    ctx = _context(probes=[{"name": "corner", "indices": [1, 2, 3]}])
    direct = control.serve_request(
        _request("probe_request", {"location": {"i": 1, "j": 2, "k": 3}}), ctx
    )
    assert direct["status"] == "completed"
    assert direct["payload"]["indices"] == [1, 2, 3]
    uc, vc, wc = divgrad.to_cell_centres(ctx.state.u, ctx.state.v, ctx.state.w, ctx.grid)
    assert direct["payload"]["u"] == pytest.approx(float(uc[3, 2, 1]))
    assert direct["payload"]["v"] == pytest.approx(float(vc[3, 2, 1]))
    assert direct["payload"]["w"] == pytest.approx(float(wc[3, 2, 1]))
    assert ctx.state.phi is not None
    assert direct["payload"]["p"] == pytest.approx(float(ctx.state.phi[3, 2, 1]))
    named = control.serve_request(_request("probe_request", {"named_probe": "corner"}), ctx)
    assert named["payload"] == direct["payload"]
    corner = control.serve_request(
        _request("probe_request", {"location": {"i": 0, "j": 0, "k": 0}}), ctx
    )
    assert corner["status"] == "completed"


def test_ai03_out_of_range_rejected_never_clipped_and_logged() -> None:
    events: list[dict[str, Any]] = []
    ctx = _context(event_sink=events.append)
    for location in (
        {"i": 8, "j": 0, "k": 0},
        {"i": 0, "j": -1, "k": 0},
        {"i": 0, "j": 0, "k": 99},
    ):
        reply = control.serve_request(_request("probe_request", {"location": location}), ctx)
        assert reply["status"] == "rejected"
        assert reply["rejection_reason"] == "probe_out_of_range"
        assert reply["payload"] is None
    assert [record["event"] for record in events].count("probe_requested") == 3
    assert all(record.get("rejection_reason") == "probe_out_of_range" for record in events)
    unknown = control.serve_request(_request("probe_request", {"named_probe": "nope"}), ctx)
    assert unknown["rejection_reason"] == "unknown_probe"
    both = control.serve_request(
        _request(
            "probe_request",
            {"location": {"i": 0, "j": 0, "k": 0}, "named_probe": "corner"},
        ),
        ctx,
    )
    assert both["rejection_reason"] == "probe_needs_location_or_name"


def test_ai_snapshot_payload_and_field_bytes_cap() -> None:
    ctx = _context()
    reply = control.serve_request(_request("snapshot_request", {"include_fields": True}), ctx)
    assert reply["status"] == "completed"
    payload = reply["payload"]
    assert set(payload) >= {
        "vel_min",
        "vel_max",
        "div_abs_max",
        "div_normalized",
        "phi_min",
        "phi_max",
        "ke",
        "fields_hdf5_b64",
        "fields_bytes",
    }
    div_abs, div_norm = invariants.divergence_norms(
        ctx.state.u, ctx.state.v, ctx.state.w, ctx.grid, None, u_ref=ctx.u_ref, l_ref=ctx.l_ref
    )
    assert payload["div_abs_max"] == pytest.approx(div_abs)
    assert payload["div_normalized"] == pytest.approx(div_norm)
    assert payload["ke"] == pytest.approx(
        invariants.specific_ke(ctx.state.u, ctx.state.v, ctx.state.w, ctx.grid, None)
    )
    raw = base64.b64decode(payload["fields_hdf5_b64"])
    assert raw[:8] == b"\x89HDF\r\n\x1a\n"
    assert payload["fields_bytes"] == len(raw)
    tiny = _context(max_snapshot_bytes=10)
    capped = control.serve_request(_request("snapshot_request", {"include_fields": True}), tiny)
    assert capped["payload"]["snapshot_fields_omitted"] == "size_limit"
    assert "fields_hdf5_b64" not in capped["payload"]
    plain = control.serve_request(_request("snapshot_request", {}), ctx)
    assert "fields_hdf5_b64" not in plain["payload"]
    assert "snapshot_fields_omitted" not in plain["payload"]


def test_ai04_acceptance_real_run_then_planted_violation() -> None:
    cfg = make_config()
    result = runner.run(cfg)
    assert result.outcome == "completed"
    assert result.state.phi is not None
    finite = invariants.check_finite(
        result.state.u, result.state.v, result.state.w, result.state.phi
    )
    real = mutations.judge_acceptance(
        outcome=result.outcome, invariants_ok=finite.passed, detail=None, mutation_id="m"
    )
    assert real.accepted
    planted = mutations.judge_acceptance(
        outcome="completed", invariants_ok=False, detail="planted div blowup", mutation_id="m"
    )
    assert not planted.accepted
    assert planted.reason == "invariant_violation"


def test_ai05_duplicate_cached_overflow_rejected_solver_thread_only() -> None:
    ctx = _context()
    bus = control.ControlQueue()
    ident = str(uuid.uuid4())
    params = {"location": {"i": 0, "j": 0, "k": 0}}
    first = bus.submit(_request("probe_request", params, request_id=ident))
    serves = 0

    def handler(request: dict[str, Any]) -> dict[str, Any]:
        nonlocal serves
        serves += 1
        assert threading.get_ident() == drain_ident
        return control.serve_request(request, ctx)

    drain_ident = threading.get_ident()
    assert bus.drain(handler) == 1
    assert first.result(timeout=5)["status"] == "completed"
    again = bus.submit(_request("probe_request", params, request_id=ident))
    assert bus.drain(handler) == 0
    dup = again.result(timeout=5)
    assert dup["status"] == "duplicate"
    assert dup["payload"] == first.result(timeout=5)["payload"]
    assert serves == 1
    served_thread: list[int] = []

    def probe_handler(request: dict[str, Any]) -> dict[str, Any]:
        served_thread.append(threading.get_ident())
        return control.serve_request(request, ctx)

    full = control.ControlQueue()
    futures = [full.submit(_request("probe_request", params)) for _ in range(128)]
    overflow = full.submit(_request("probe_request", params))
    assert overflow.result(timeout=5)["rejection_reason"] == "control_queue_full"
    assert full.drain(probe_handler) == 128
    assert all(future.result(timeout=5)["status"] == "completed" for future in futures)
    assert set(served_thread) == {threading.get_ident()}


def test_ai05_concurrent_callers_all_served() -> None:
    ctx = _context()
    bus = control.ControlQueue()
    outcomes: list[str] = []
    lock = threading.Lock()

    def caller(count: int) -> None:
        for _ in range(count):
            future = bus.submit(_request("probe_request", {"location": {"i": 0, "j": 0, "k": 0}}))
            with lock:
                outcomes.append(future.result(timeout=30)["status"])

    threads = [threading.Thread(target=caller, args=(10,), daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    served = 0
    while served < 80:
        served += bus.drain(lambda req: control.serve_request(req, ctx))
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()
    assert outcomes == ["completed"] * 80


def test_ai_responses_validate_against_schema() -> None:
    import json
    from pathlib import Path

    schema = json.loads(
        (
            Path(control.__file__).resolve().parent.parent.parent
            / "schemas"
            / "control_response.schema.json"
        ).read_text(encoding="utf-8")
    )
    ctx = _context()
    for reply in (
        control.serve_request(_request("snapshot_request", {}), ctx),
        control.serve_request(
            _request("probe_request", {"location": {"i": 0, "j": 0, "k": 0}}), ctx
        ),
        control.serve_request(_request("abort_request", {}), ctx),
    ):
        jschema.validate(schema, reply)
