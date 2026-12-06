"""In-process control API: queue, solver-side serving, boundary poll (S8.2)."""

from __future__ import annotations

import base64
import json
import queue
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np

from cfd_search.serialize import jschema
from cfd_search.serialize.jsonlog import envelope
from cfd_search.solver import divgrad, invariants
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

SCHEMA_VERSION = "1.1.0"
MAX_PENDING_CONTROL = 128
MAX_CACHED_RESPONSES = 2048
MAX_SNAPSHOT_BYTES = 64 * 2**20
NIL_UUID = "00000000-0000-0000-0000-000000000000"

SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"
EventSink = Callable[[dict[str, Any]], None]


def _load_schema(name: str) -> dict[str, Any]:
    raw = (SCHEMAS_DIR / name).read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


_REQUEST_SCHEMA = _load_schema("control_request.schema.json")
_RESPONSE_SCHEMA = _load_schema("control_response.schema.json")


@dataclass
class SolverContext:
    """Solver-thread serving context (state is read, never mutated)."""

    state: SimState
    grid: Grid
    abort_event: threading.Event
    probes: list[dict[str, Any]]
    u_ref: float
    l_ref: float
    event_sink: EventSink | None = None
    max_snapshot_bytes: int = MAX_SNAPSHOT_BYTES


def _respond(
    request_id: str,
    status: str,
    step: int,
    sim_time: float,
    *,
    payload: dict[str, Any] | None = None,
    rejection_reason: str | None = None,
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "status": status,
        "step": step,
        "sim_time": sim_time,
        "payload": payload,
        "rejection_reason": rejection_reason,
    }
    jschema.validate(_RESPONSE_SCHEMA, response)
    return response


def _emit(ctx: SolverContext, record: dict[str, Any]) -> None:
    if ctx.event_sink is not None:
        ctx.event_sink(record)


def _state_hdf5_bytes(state: SimState, grid: Grid) -> bytes:
    """Serialize fields to an in-memory HDF5 image (core driver, no file)."""
    assert state.phi is not None
    with h5py.File("snapshot.h5", "w", driver="core", backing_store=False) as handle:
        fields = handle.create_group("fields")
        fields.create_dataset("u", data=np.ascontiguousarray(state.u))
        fields.create_dataset("v", data=np.ascontiguousarray(state.v))
        fields.create_dataset("w", data=np.ascontiguousarray(state.w))
        fields.create_dataset("p", data=np.ascontiguousarray(state.phi))
        fields.attrs["step"] = state.step
        fields.attrs["sim_time"] = state.t
        cells = handle.create_group("grid")
        cells.attrs["cells"] = (grid.nx, grid.ny, grid.nz)
        image = bytes(handle.id.get_file_image())
    assert len(image) > 0
    return image


def _serve_snapshot(request_id: str, params: dict[str, Any], ctx: SolverContext) -> dict[str, Any]:
    state, grid = ctx.state, ctx.grid
    unknown = set(params) - {"include_fields"}
    if unknown:
        return _respond(
            request_id,
            "rejected",
            state.step,
            state.t,
            rejection_reason=f"unknown_snapshot_param:{sorted(unknown)[0]}",
        )
    include = params.get("include_fields", False)
    if not isinstance(include, bool):
        return _respond(
            request_id,
            "rejected",
            state.step,
            state.t,
            rejection_reason="snapshot_include_fields_not_bool",
        )
    vel_min = float(min(state.u.min(), state.v.min(), state.w.min()))
    vel_max = float(max(state.u.max(), state.v.max(), state.w.max()))
    div_abs, div_norm = invariants.divergence_norms(
        state.u, state.v, state.w, grid, None, u_ref=ctx.u_ref, l_ref=ctx.l_ref
    )
    if state.phi is None:
        phi_min = phi_max = None
    else:
        phi_min, phi_max = float(state.phi.min()), float(state.phi.max())
    payload: dict[str, Any] = {
        "vel_min": vel_min,
        "vel_max": vel_max,
        "div_abs_max": div_abs,
        "div_normalized": div_norm,
        "phi_min": phi_min,
        "phi_max": phi_max,
        "ke": invariants.specific_ke(state.u, state.v, state.w, grid, None),
    }
    if include:
        image = _state_hdf5_bytes(state, grid)
        if len(image) <= ctx.max_snapshot_bytes:
            payload["fields_hdf5_b64"] = base64.b64encode(image).decode("ascii")
            payload["fields_bytes"] = len(image)
        else:
            payload["snapshot_fields_omitted"] = "size_limit"
    _emit(ctx, {"event": "snapshot_requested", "request_id": request_id})
    _emit(ctx, {"event": "snapshot_served", "request_id": request_id, "step": state.step})
    return _respond(request_id, "completed", state.step, state.t, payload=payload)


def _resolve_probe_indices(
    params: dict[str, Any], ctx: SolverContext
) -> tuple[int, int, int] | str:
    has_location = "location" in params
    has_named = "named_probe" in params
    if has_location == has_named:
        return "probe_needs_location_or_name"
    if has_named:
        name = params["named_probe"]
        for probe in ctx.probes:
            if probe.get("name") == name:
                indices: list[int] = probe["indices"]
                return indices[0], indices[1], indices[2]
        return "unknown_probe"
    location = params["location"]
    if (
        not isinstance(location, dict)
        or not all(key in location for key in ("i", "j", "k"))
        or not all(
            isinstance(location[key], int) and not isinstance(location[key], bool)
            for key in ("i", "j", "k")
        )
    ):
        return "probe_location_malformed"
    return location["i"], location["j"], location["k"]


def _serve_probe(request_id: str, params: dict[str, Any], ctx: SolverContext) -> dict[str, Any]:
    state, grid = ctx.state, ctx.grid
    resolved = _resolve_probe_indices(params, ctx)
    if isinstance(resolved, str):
        _emit(
            ctx,
            {"event": "probe_requested", "request_id": request_id, "rejection_reason": resolved},
        )
        return _respond(request_id, "rejected", state.step, state.t, rejection_reason=resolved)
    i, j, k = resolved
    if not (0 <= i < grid.nx and 0 <= j < grid.ny and 0 <= k < grid.nz):
        _emit(
            ctx,
            {
                "event": "probe_requested",
                "request_id": request_id,
                "rejection_reason": "probe_out_of_range",
            },
        )
        return _respond(
            request_id, "rejected", state.step, state.t, rejection_reason="probe_out_of_range"
        )
    uc, vc, wc = divgrad.to_cell_centres(state.u, state.v, state.w, grid)
    payload: dict[str, Any] = {
        "indices": [i, j, k],
        "u": float(uc[k, j, i]),
        "v": float(vc[k, j, i]),
        "w": float(wc[k, j, i]),
        "p": float(state.phi[k, j, i]) if state.phi is not None else None,
    }
    _emit(ctx, {"event": "probe_requested", "request_id": request_id})
    _emit(ctx, {"event": "probe_served", "request_id": request_id, "step": state.step})
    return _respond(request_id, "completed", state.step, state.t, payload=payload)


def _serve_abort(request_id: str, params: dict[str, Any], ctx: SolverContext) -> dict[str, Any]:
    state = ctx.state
    if params:
        return _respond(
            request_id, "rejected", state.step, state.t, rejection_reason="abort_takes_no_params"
        )
    ctx.abort_event.set()
    _emit(ctx, {"event": "abort_requested", "request_id": request_id})
    return _respond(request_id, "completed", state.step, state.t, payload={})


def serve_request(request: dict[str, Any], ctx: SolverContext) -> dict[str, Any]:
    """Serve one validated request on the solver thread (never raises)."""
    request_id = str(request["request_id"])
    operation = request["operation"]
    params: dict[str, Any] = request["params"]
    if operation == "snapshot_request":
        return _serve_snapshot(request_id, params, ctx)
    if operation == "probe_request":
        return _serve_probe(request_id, params, ctx)
    if operation == "abort_request":
        return _serve_abort(request_id, params, ctx)
    return _respond(
        request_id, "rejected", ctx.state.step, ctx.state.t, rejection_reason="unknown_operation"
    )


def _request_id_or_nil(request: Any) -> str:
    if isinstance(request, dict):
        candidate = request.get("request_id")
        if isinstance(candidate, str):
            try:
                jschema.validate(_REQUEST_SCHEMA, request)
            except ConfigurationError:
                pass
            else:
                return candidate
    return NIL_UUID


class ControlQueue:
    """Thread-safe in-process control queue (solver thread serves)."""

    def __init__(self) -> None:
        self._pending: queue.Queue[tuple[dict[str, Any], Future[dict[str, Any]]]] = queue.Queue(
            maxsize=MAX_PENDING_CONTROL
        )
        self._lock = threading.Lock()
        self._served: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._inflight: dict[str, Future[dict[str, Any]]] = {}

    def submit(self, request: Any) -> Future[dict[str, Any]]:
        """Enqueue an immutable request; returns its response future."""
        outcome: Future[dict[str, Any]] = Future()
        try:
            jschema.validate(_REQUEST_SCHEMA, request)
        except ConfigurationError as exc:
            outcome.set_result(
                _respond(
                    _request_id_or_nil(request),
                    "rejected",
                    0,
                    0.0,
                    rejection_reason=f"request_schema_violation:{exc}",
                )
            )
            return outcome
        assert isinstance(request, dict)
        request_id = str(request["request_id"])
        with self._lock:
            cached = self._served.get(request_id)
            if cached is not None:
                duplicate = dict(cached)
                duplicate["status"] = "duplicate"
                outcome.set_result(duplicate)
                return outcome
            first = self._inflight.get(request_id)
            if first is not None:
                first.add_done_callback(
                    lambda done: (
                        outcome.set_result({**done.result(), "status": "duplicate"})
                        if not outcome.done()
                        else None
                    )
                )
                return outcome
            try:
                self._pending.put_nowait((request, outcome))
            except queue.Full:
                outcome.set_result(
                    _respond(
                        request_id,
                        "rejected",
                        0,
                        0.0,
                        rejection_reason="control_queue_full",
                    )
                )
                return outcome
            self._inflight[request_id] = outcome
            return outcome

    def drain(self, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> int:
        """Serve every pending request in FIFO order (solver thread only)."""
        count = 0
        while True:
            try:
                request, outcome = self._pending.get_nowait()
            except queue.Empty:
                return count
            request_id = str(request["request_id"])
            try:
                response = handler(request)
            except Exception as exc:  # noqa: BLE001 - resolve caller, then fail loud
                with self._lock:
                    self._inflight.pop(request_id, None)
                if not outcome.done():
                    outcome.set_exception(exc)
                raise
            with self._lock:
                self._served[request_id] = response
                while len(self._served) > MAX_CACHED_RESPONSES:
                    self._served.popitem(last=False)
                self._inflight.pop(request_id, None)
            if not outcome.done():
                outcome.set_result(response)
            count += 1


class BoundaryControl:
    """Runner boundary hook: drains control + honours abort between steps."""

    def __init__(
        self,
        control: ControlQueue,
        *,
        abort_event: threading.Event,
        probes: list[dict[str, Any]],
        u_ref: float,
        l_ref: float,
        event_sink: EventSink | None = None,
        max_snapshot_bytes: int = MAX_SNAPSHOT_BYTES,
        run_id: str | None = None,
    ) -> None:
        self._control = control
        self._abort_event = abort_event
        self._probes = probes
        self._u_ref = u_ref
        self._l_ref = l_ref
        self._sink = event_sink
        self._max_snapshot_bytes = max_snapshot_bytes
        self._honoured = False
        self._run_id = run_id
        self._seq = 0

    def _wrapped_sink(self) -> EventSink | None:
        if self._sink is None or self._run_id is None:
            return self._sink

        def _write(record: dict[str, Any]) -> None:
            assert self._sink is not None
            assert self._run_id is not None
            self._seq += 1
            event = str(record.get("event", "log"))
            data = {key: value for key, value in record.items() if key != "event"}
            self._sink(envelope(self._run_id, self._seq, "info", event, **data))

        return _write

    def abort_hook(self, step: int, sim_time: float) -> bool:
        """AbortHook wiring for ``runner.run`` (polled between steps)."""
        _ = (step, sim_time)
        return self._abort_event.is_set()

    def poll(self, state: SimState, grid: Grid, step: int, sim_time: float) -> None:
        """BoundaryHook wiring: serve pending, then honour abort (once)."""
        _ = (step, sim_time)
        ctx = SolverContext(
            state=state,
            grid=grid,
            abort_event=self._abort_event,
            probes=self._probes,
            u_ref=self._u_ref,
            l_ref=self._l_ref,
            event_sink=self._wrapped_sink(),
            max_snapshot_bytes=self._max_snapshot_bytes,
        )
        self._control.drain(lambda request: serve_request(request, ctx))
        if self._abort_event.is_set() and not self._honoured:
            self._honoured = True
            wrapped = self._wrapped_sink()
            if wrapped is not None:
                wrapped({"event": "abort_honoured", "step": state.step})
