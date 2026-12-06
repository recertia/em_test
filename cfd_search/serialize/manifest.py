"""Run manifest + immutable baseline writer/verifier (S7.2)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
from pathlib import Path
from typing import Any

from cfd_search.serialize import canonical, jschema

SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _memory_bytes() -> str:
    getter = getattr(os, "sysconf", None)
    if getter is None:
        return "unknown"
    try:
        return str(int(getter("SC_PHYS_PAGES")) * int(getter("SC_PAGE_SIZE")))
    except (ValueError, OSError):
        return "unknown"


def stack_info() -> dict[str, str]:
    """Interpreter/platform/CPU/memory/package identity for the manifest."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or "unknown",
        "memory": _memory_bytes(),
        "numpy_version": _package_version("numpy"),
        "scipy_version": _package_version("scipy"),
        "h5py_version": _package_version("h5py"),
    }


def _schema() -> dict[str, Any]:
    raw = (SCHEMAS_DIR / "manifest.schema.json").read_text(encoding="utf-8")
    obj: dict[str, Any] = json.loads(raw)
    return obj


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate a manifest object against its schema (raises on violation)."""
    jschema.validate(_schema(), manifest)


def write_baseline(outputs_dir: str | Path, config: dict[str, Any]) -> tuple[Path, str]:
    """Write the immutable baseline config + hash sidecar (verified)."""
    baseline_dir = Path(outputs_dir) / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    data = canonical.canonical_bytes(config)
    digest = canonical.sha256_hex(data)
    config_file = baseline_dir / "baseline_config.json"
    config_file.write_bytes(data)
    (baseline_dir / "baseline_config.json.sha256").write_text(
        f"{digest}  baseline_config.json\n", encoding="utf-8"
    )
    for path in (config_file, baseline_dir / "baseline_config.json.sha256"):
        try:
            os.chmod(path, 0o444)
        except OSError:
            pass
    if not verify_baseline(outputs_dir, config):
        raise OSError("baseline write verification failed")
    return config_file, digest


def verify_baseline(outputs_dir: str | Path, config: dict[str, Any] | None = None) -> bool:
    """Check baseline presence, sidecar hash match, and optional config match."""
    try:
        baseline_dir = Path(outputs_dir) / "baseline"
        data = (baseline_dir / "baseline_config.json").read_bytes()
        sidecar = (baseline_dir / "baseline_config.json.sha256").read_text(encoding="utf-8")
    except OSError:
        return False
    digest = canonical.sha256_hex(data)
    if not sidecar.startswith(digest):
        return False
    if config is not None and canonical.sha256_hex(canonical.canonical_bytes(config)) != digest:
        return False
    return True


def build_manifest(
    *,
    run_id: str,
    parent_run_id: str | None,
    seed: int,
    started_at: str,
    ended_at: str,
    scheme: str,
    pressure_method: str,
    per_axis_detail: str,
    u_ref: float,
    l_ref: float,
    ke_bound: float,
    baseline_config_hash: str,
    baseline_config_ref: str,
    config_hash: str,
    parent_checkpoint_refs: list[str] | None,
    parent_checkpoint_manifest_hash: str | None,
    parent_fields_hash: str | None,
    outcome: str,
    failure_detail: str | None,
    sensitivity_run: bool,
    mutation_log_ref: str | None = None,
) -> dict[str, Any]:
    """Assemble a validated run manifest (S7.2)."""
    stack = stack_info()
    manifest = {
        "schema_version": "1.1.0",
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "git_commit": None,
        "lock_deps": {
            "numpy": stack["numpy_version"],
            "scipy": stack["scipy_version"],
            "h5py": stack["h5py_version"],
        },
        "platform_info": stack,
        "seed": seed,
        "started_at": started_at,
        "ended_at": ended_at,
        "scheme": scheme,
        "pressure_solver": {"method": pressure_method, "per_axis": per_axis_detail},
        "u_ref": u_ref,
        "l_ref": l_ref,
        "ke_bound": ke_bound,
        "baseline_config_hash": baseline_config_hash,
        "baseline_config_ref": baseline_config_ref,
        "config_hash": config_hash,
        "parent_checkpoint_refs": parent_checkpoint_refs,
        "parent_checkpoint_manifest_hash": parent_checkpoint_manifest_hash,
        "parent_fields_hash": parent_fields_hash,
        "mutation_log_ref": mutation_log_ref,
        "outcome": outcome,
        "failure_detail": failure_detail,
        "benchmark_refs": None,
        "sensitivity_run": sensitivity_run,
        "sandbox_mode": None,
    }
    validate_manifest(manifest)
    return manifest


def write_manifest(outputs_dir: str | Path, manifest: dict[str, Any]) -> Path:
    """Validate and write ``manifest.json`` (restart may overwrite with lineage)."""
    validate_manifest(manifest)
    path = Path(outputs_dir) / "manifest.json"
    path.write_bytes(canonical.canonical_bytes(manifest))
    return path
