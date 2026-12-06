"""M2 run driver: outputs, baseline, manifest, JSONL, checkpoints, restart."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cfd_search import runner
from cfd_search.serialize import canonical, checkpoint, features, hdf5, jsonlog, manifest
from cfd_search.serialize.config import ValidatedConfig, validate_config
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.solver.state import SimState


def _coerce(config: dict[str, Any] | ValidatedConfig) -> ValidatedConfig:
    return config if isinstance(config, ValidatedConfig) else validate_config(config)


def _writers(
    validated: ValidatedConfig,
    outputs: Path,
    ckpt_dir: Path,
    run_id: str,
    parent_run_id: str | None = None,
    parent_checkpoint_ref: str | None = None,
) -> tuple[runner.StateSink, runner.StateSink]:
    grid = validated.grid
    config = validated.config
    tier = str(config["geometry"]["tier"])
    mask = runner.build_mask(validated)

    def _snapshot(state: SimState) -> str:
        path = outputs / "fields" / f"step_{state.step:06d}.h5"
        hdf5.write_snapshot(
            path,
            state,
            grid,
            run_id=run_id,
            geometry_tier=tier,
            pressure_kind="kinematic",
        )
        return str(path)

    def _checkpoint(state: SimState) -> str:
        path = checkpoint.write_checkpoint(
            ckpt_dir,
            state,
            grid,
            config,
            run_id=run_id,
            parent_run_id=parent_run_id,
            parent_checkpoint_ref=parent_checkpoint_ref,
            mask=mask,
        )
        return str(path)

    return _snapshot, _checkpoint


def run_with_outputs(
    config: dict[str, Any] | ValidatedConfig,
    *,
    should_abort: runner.AbortHook | None = None,
    original_baseline: dict[str, Any] | None = None,
    mutation_log_ref: str | None = None,
) -> runner.RunResult:
    """Validate, prepare outputs, run with writers, and record the manifest."""
    validated = _coerce(config)
    cfg = validated.config
    outputs = Path(cfg["outputs"]["directory"])
    if outputs.exists():
        raise ConfigurationError(f"outputs directory {outputs} exists (rejected_configuration)")
    ckpt_dir = Path(cfg["checkpoint"]["directory"])
    outputs.mkdir(parents=True)
    (outputs / "fields").mkdir(exist_ok=True)
    (outputs / "features").mkdir(exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, baseline_hash = manifest.write_baseline(
        outputs, original_baseline if original_baseline is not None else cfg
    )
    config_hash = canonical.sha256_hex(canonical.canonical_bytes(cfg))
    started = datetime.now(UTC).isoformat()
    with jsonlog.JsonlWriter(outputs / "run.jsonl") as sink:
        snapshot_writer, checkpoint_writer = _writers(
            validated, outputs, ckpt_dir, str(cfg["run_id"])
        )
        feature_writer = features.make_feature_writer(
            validated, outputs / "features", str(cfg["run_id"])
        )
        result = runner.run(
            validated,
            should_abort=should_abort,
            event_sink=sink.write,
            snapshot_writer=snapshot_writer,
            checkpoint_writer=checkpoint_writer,
            feature_writer=feature_writer,
        )
    ended = datetime.now(UTC).isoformat()
    manifest.write_manifest(
        outputs,
        manifest.build_manifest(
            run_id=str(cfg["run_id"]),
            parent_run_id=None,
            seed=int(cfg["random"]["seed"]),
            started_at=started,
            ended_at=ended,
            scheme=str(cfg["time"]["scheme"]),
            pressure_method=str(cfg["pressure"]["method"]),
            per_axis_detail=result.pressure_solver_detail or "unknown",
            u_ref=result.u_ref,
            l_ref=result.l_ref,
            ke_bound=result.ke_bound,
            baseline_config_hash=baseline_hash,
            baseline_config_ref="baseline/baseline_config.json",
            config_hash=config_hash,
            parent_checkpoint_refs=None,
            parent_checkpoint_manifest_hash=None,
            parent_fields_hash=None,
            outcome=result.outcome,
            failure_detail=result.failure_detail,
            sensitivity_run=bool(cfg["sensitivity_run"]),
            mutation_log_ref=mutation_log_ref,
        ),
    )
    return result


def restart_with_checkpoint(
    config: dict[str, Any] | ValidatedConfig,
    checkpoint_path: str | Path,
    *,
    should_abort: runner.AbortHook | None = None,
) -> runner.RunResult:
    """Restart from a checkpoint dir with S7.5 precedence (authorized)."""
    validated = _coerce(config)
    cfg = validated.config
    ckpt = Path(checkpoint_path)
    restored = checkpoint.load_checkpoint(ckpt)
    checkpoint.check_restart_compat(cfg, restored.config, restored.state.t)
    outputs = Path(cfg["outputs"]["directory"])
    ckpt_dir = Path(cfg["checkpoint"]["directory"])
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "fields").mkdir(exist_ok=True)
    (outputs / "features").mkdir(exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    baseline_file = outputs / "baseline" / "baseline_config.json"
    if baseline_file.exists():
        if not manifest.verify_baseline(outputs, restored.config):
            raise ConfigurationError("restart baseline lineage mismatch (rejected_configuration)")
        baseline_hash = canonical.sha256_hex(canonical.canonical_bytes(restored.config))
    else:
        _, baseline_hash = manifest.write_baseline(outputs, restored.config)
    config_hash = canonical.sha256_hex(canonical.canonical_bytes(cfg))
    fields_hash = hashlib.sha256((ckpt / "fields.h5").read_bytes()).hexdigest()
    ckpt_manifest = json.loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
    ckpt_manifest_hash = canonical.sha256_hex(canonical.canonical_bytes(ckpt_manifest))
    started = datetime.now(UTC).isoformat()
    with jsonlog.JsonlWriter(outputs / "run.jsonl") as sink:
        snapshot_writer, checkpoint_writer = _writers(
            validated,
            outputs,
            ckpt_dir,
            str(cfg["run_id"]),
            parent_run_id=restored.run_id,
            parent_checkpoint_ref=ckpt.name,
        )
        feature_writer = features.make_feature_writer(
            validated, outputs / "features", str(cfg["run_id"])
        )
        result = runner.restart_run(
            validated,
            restored.state,
            should_abort=should_abort,
            event_sink=sink.write,
            snapshot_writer=snapshot_writer,
            checkpoint_writer=checkpoint_writer,
            feature_writer=feature_writer,
        )
    ended = datetime.now(UTC).isoformat()
    manifest.write_manifest(
        outputs,
        manifest.build_manifest(
            run_id=str(cfg["run_id"]),
            parent_run_id=restored.run_id,
            seed=int(cfg["random"]["seed"]),
            started_at=started,
            ended_at=ended,
            scheme=str(cfg["time"]["scheme"]),
            pressure_method=str(cfg["pressure"]["method"]),
            per_axis_detail=result.pressure_solver_detail or "unknown",
            u_ref=result.u_ref,
            l_ref=result.l_ref,
            ke_bound=result.ke_bound,
            baseline_config_hash=baseline_hash,
            baseline_config_ref="baseline/baseline_config.json",
            config_hash=config_hash,
            parent_checkpoint_refs=[ckpt.name],
            parent_checkpoint_manifest_hash=ckpt_manifest_hash,
            parent_fields_hash=fields_hash,
            outcome=result.outcome,
            failure_detail=result.failure_detail,
            sensitivity_run=bool(cfg["sensitivity_run"]),
        ),
    )
    return result
