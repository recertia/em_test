"""Validator child sandbox: disposable process, wall clock, capture (S8.3)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cfd_search

VALIDATOR_TIMEOUT_S = 60.0
MAX_MUTATION_BYTES = 2**20
MAX_CAPTURE_BYTES = 65536


@dataclass(frozen=True)
class ChildVerdict:
    """Host-side validator outcome (verdict data or host-observed failure)."""

    accepted: bool
    reason: str | None
    detail: str | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    timed_out: bool = False
    crashed: bool = False


def _tail(data: bytes) -> str:
    return data[-MAX_CAPTURE_BYTES:].decode("utf-8", errors="replace")


def run_child(cmd: Sequence[str], timeout_s: float) -> tuple[int | None, bytes, bytes]:
    """Run one disposable child; timeout kills the child only (host safe)."""
    try:
        proc = subprocess.run(
            list(cmd), capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired as exc:
        return None, bytes(exc.stdout or b""), bytes(exc.stderr or b"")
    return proc.returncode, proc.stdout, proc.stderr


def child_env() -> dict[str, str]:
    """Child environment: host env plus the repo root for the import."""
    env = dict(os.environ)
    root = str(Path(cfd_search.__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = root if not existing else root + os.pathsep + existing
    return env


def run_validator_child(
    *,
    mutation_path: str | Path,
    baseline_path: str | Path,
    expected_sha256: str,
    schemas_dir: str | Path,
    timeout_s: float = VALIDATOR_TIMEOUT_S,
    restart_pending: bool = False,
    python: str = sys.executable,
) -> ChildVerdict:
    """Validate one mutation in a disposable child (S8.3 trust boundary).

    The child receives only a baseline copy, the expected hash, the
    mutation file, and local schemas: no solver arrays, no control API,
    no checkpoint paths, no network.
    """
    try:
        size = Path(mutation_path).stat().st_size
    except OSError as exc:
        return ChildVerdict(accepted=False, reason="mutation_unreadable", detail=str(exc))
    if size > MAX_MUTATION_BYTES:
        return ChildVerdict(
            accepted=False,
            reason="mutation_payload_oversized",
            detail=f"{size} > {MAX_MUTATION_BYTES} (spawn suppressed)",
        )
    cmd = [
        python,
        "-m",
        "cfd_search.ai.validator",
        "validate",
        "--baseline",
        str(baseline_path),
        "--mutation",
        str(mutation_path),
        "--expected-sha256",
        expected_sha256,
        "--schemas",
        str(schemas_dir),
    ]
    if restart_pending:
        cmd.append("--restart-pending")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL, env=child_env()
        )
    except subprocess.TimeoutExpired as exc:
        return ChildVerdict(
            accepted=False,
            reason="validation_timeout",
            detail=f"killed after {timeout_s}s (host unaffected)",
            stdout_tail=_tail(bytes(exc.stdout or b"")),
            stderr_tail=_tail(bytes(exc.stderr or b"")),
            timed_out=True,
        )
    out, err = _tail(proc.stdout), _tail(proc.stderr)
    if proc.returncode != 0:
        return ChildVerdict(
            accepted=False,
            reason="validator_crash",
            detail=f"exit={proc.returncode}",
            stdout_tail=out,
            stderr_tail=err,
            crashed=True,
        )
    try:
        obj = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ChildVerdict(
            accepted=False,
            reason="validator_crash",
            detail=f"bad verdict: {exc}",
            stdout_tail=out,
            stderr_tail=err,
            crashed=True,
        )
    if not isinstance(obj, dict) or "accepted" not in obj:
        return ChildVerdict(
            accepted=False,
            reason="validator_crash",
            detail="verdict shape",
            stdout_tail=out,
            stderr_tail=err,
            crashed=True,
        )
    return ChildVerdict(
        accepted=bool(obj["accepted"]),
        reason=obj.get("reason"),
        detail=obj.get("detail"),
        stdout_tail=out,
        stderr_tail=err,
    )
