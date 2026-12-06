"""JSONL event log writer (S7.6, one JSON object per line)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

FROZEN_EVENTS = frozenset(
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
        # M5 additive events (S7.6 permits additive-only extension):
        # stdlib bridge records and mutation lineage notes.
        "log",
        "mutation_lineage",
    }
)


def envelope(run_id: str, sequence_no: int, level: str, event: str, **data: Any) -> dict[str, Any]:
    """S7.6 record envelope shared by control/queue emitters."""
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "event": event,
        "run_id": run_id,
        "sequence_no": sequence_no,
        **data,
    }


class JsonlWriter:
    """Append-only JSONL sink (flushed per record for crash safety)."""

    def __init__(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO | None = open(target, "a", encoding="utf-8")
        self.path = target

    def write(self, record: dict[str, Any]) -> None:
        """Append one record (NaN/Inf pass through as JSON tokens)."""
        assert self._handle is not None
        self._handle.write(json.dumps(record) + "\n")
        self._handle.flush()

    def close(self) -> None:
        """Close idempotently."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
