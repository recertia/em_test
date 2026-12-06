"""Checkpoints: atomic write, validated load, restart precedence (S7.5)."""

from __future__ import annotations

import copy
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from cfd_search.geometry import mask as maskmod
from cfd_search.geometry.mask import SolidInput
from cfd_search.serialize import canonical, hdf5, jschema
from cfd_search.serialize.config import validate_config
from cfd_search.solver.exceptions import CheckpointError, ConfigurationError
from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

SCHEMA_VERSION = "1.1.0"
SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"

MIGRATORS: dict[tuple[int, int], Callable[[dict[str, Any]], dict[str, Any]]] = {}


@dataclass
class RestoredRun:
    """Validated checkpoint contents ready for restart."""

    state: SimState
    config: dict[str, Any]
    path: Path
    run_id: str


def _load_schema(name: str) -> dict[str, Any]:
    obj: dict[str, Any] = json.loads((SCHEMAS_DIR / name).read_text(encoding="utf-8"))
    return obj


def _parse_version(value: Any, path: Path) -> tuple[int, int]:
    if not isinstance(value, str):
        raise CheckpointError(f"checkpoint corrupt (S1): bad schema_version in {path}")
    try:
        major, minor, _ = (int(part) for part in value.split("."))
    except ValueError:
        raise CheckpointError(f"checkpoint corrupt (S1): bad schema_version in {path}") from None
    return major, minor


def _migrate(obj: dict[str, Any], path: Path) -> dict[str, Any]:
    major, minor = _parse_version(obj.get("schema_version"), path)
    if major != 1:
        raise CheckpointError(f"checkpoint schema major {major} unsupported in {path}")
    if minor != 1:
        migrate = MIGRATORS.get((major, minor))
        if migrate is None:
            raise CheckpointError(f"checkpoint schema {major}.{minor} has no migrator in {path}")
        obj = migrate(obj)
    return obj


def write_checkpoint(
    directory: str | Path,
    state: SimState,
    grid: Grid,
    config: dict[str, Any],
    *,
    run_id: str,
    parent_run_id: str | None = None,
    parent_checkpoint_ref: str | None = None,
    mask: SolidInput = None,
) -> Path:
    """Write ``step_%06d/`` atomically (tmp dir + fsync + rename)."""
    if state.phi is None:
        raise ValueError("cannot checkpoint a state without phi")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step_{state.step:06d}"
    tmp = root / f"step_{state.step:06d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tier = str(config.get("geometry", {}).get("tier", "none"))
    try:
        hdf5.write_snapshot(
            tmp / "fields.h5",
            state,
            grid,
            run_id=run_id,
            geometry_tier=tier,
            pressure_kind="kinematic",
        )
        with h5py.File(tmp / "fields.h5", "r+") as handle:
            group = handle.create_group("checkpoint")
            if tier in ("B", "C"):
                solid = maskmod.as_solid(mask, grid)
                group.create_dataset(
                    "solid_mask",
                    data=np.ascontiguousarray(solid),
                    compression="gzip",
                    compression_opts=4,
                )
            if state.history_valid and state.conv_prev is not None:
                for name, arr in zip(("u", "v", "w"), state.conv_prev):
                    group.create_dataset(
                        f"conv_history_{name}",
                        data=np.ascontiguousarray(arr),
                        compression="gzip",
                        compression_opts=4,
                    )
                group.create_dataset("conv_history_valid", data=np.int8(1))
            else:
                assert state.phi is not None
                for name, shape in (("u", grid.shape_u), ("v", grid.shape_v), ("w", grid.shape_w)):
                    group.create_dataset(
                        f"conv_history_{name}",
                        data=np.zeros(shape),
                        compression="gzip",
                        compression_opts=4,
                    )
                group.create_dataset("conv_history_valid", data=np.int8(0))
            assert state.phi is not None
            group.create_dataset(
                "phi", data=np.ascontiguousarray(state.phi), compression="gzip", compression_opts=4
            )
            handle.flush()
        grid_spec = canonical.canonical_bytes(config)
        (tmp / "grid_spec.json").write_bytes(grid_spec)
        rng_state = None if state.rng is None else state.rng.bit_generator.state
        state_obj = {
            "schema_version": SCHEMA_VERSION,
            "step": state.step,
            "sim_time": state.t,
            "dt": state.dt,
            "segment_id": state.segment_id,
            "halving_count": state.halving_count,
            "cfl_target": float(config["time"]["cfl_target"]),
            "scheme": str(config["time"]["scheme"]),
            "rng": {
                "algorithm": "PCG64",
                "seed": int(config["random"]["seed"]),
                "state": rng_state,
            },
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "parent_checkpoint_ref": parent_checkpoint_ref,
            "mutation_lineage_ref": None,
        }
        jschema.validate(_load_schema("checkpoint_state.schema.json"), state_obj)
        (tmp / "state.json").write_bytes(canonical.canonical_bytes(state_obj))
        manifest_obj = {
            "schema_version": SCHEMA_VERSION,
            "step": state.step,
            "sim_time": state.t,
            "run_id": run_id,
            "config_hash": canonical.sha256_hex(grid_spec),
            "files": [
                {
                    "path": name,
                    "sha256": canonical.sha256_hex((tmp / name).read_bytes()),
                }
                for name in ("fields.h5", "grid_spec.json", "state.json")
            ],
        }
        jschema.validate(_load_schema("checkpoint_manifest.schema.json"), manifest_obj)
        manifest_file = tmp / "manifest.json"
        manifest_file.write_bytes(canonical.canonical_bytes(manifest_obj))
        for name in ("fields.h5", "grid_spec.json", "state.json", "manifest.json"):
            hdf5.fsync_file(tmp / name)
        hdf5.fsync_dir(tmp)
        os.replace(tmp, final)
        hdf5.fsync_dir(root)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def _manifest_valid(directory: Path) -> dict[str, Any] | None:
    manifest_file = directory / "manifest.json"
    if not manifest_file.is_file():
        return None
    try:
        manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8"))
        jschema.validate(_load_schema("checkpoint_manifest.schema.json"), manifest)
        grid_spec = directory / "grid_spec.json"
        if canonical.sha256_hex(grid_spec.read_bytes()) != manifest["config_hash"]:
            return None
    except (ValueError, OSError, ConfigurationError):
        return None
    return manifest


def find_checkpoints(directory: str | Path) -> list[Path]:
    """Checkpoint dirs with a valid manifest, sorted (ignores ``*.tmp``)."""
    root = Path(directory)
    if not root.is_dir():
        return []
    found = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.suffix == ".tmp" or entry.suffix == ".TMP":
            continue
        if not entry.name.startswith("step_"):
            continue
        if _manifest_valid(entry) is not None:
            found.append(entry)
    return found


def find_latest_checkpoint(directory: str | Path) -> Path | None:
    """Newest valid checkpoint, or None when absent."""
    found = find_checkpoints(directory)
    return found[-1] if found else None


def read_solid_mask(fields_h5: str | Path) -> NDArray[np.bool_] | None:
    """Stored Tier B/C solid mask, or None when absent (tier none)."""
    target = Path(fields_h5)
    with h5py.File(target, "r") as handle:
        group = handle.get("checkpoint")
        if group is None or "solid_mask" not in group:
            return None
        return np.array(group["solid_mask"], dtype=bool)


def load_checkpoint(path: str | Path) -> RestoredRun:
    """Load and fully verify a checkpoint (S1 corruption fails closed)."""
    directory = Path(path)
    manifest_file = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(
            f"checkpoint corrupt (S1): unreadable manifest in {directory}"
        ) from exc
    manifest = _migrate(manifest, manifest_file)
    jschema.validate(_load_schema("checkpoint_manifest.schema.json"), manifest)
    for entry in manifest["files"]:
        full = directory / entry["path"]
        try:
            digest = canonical.sha256_hex(full.read_bytes())
        except OSError as exc:
            raise CheckpointError(f"checkpoint corrupt (S1): missing {entry['path']}") from exc
        if digest != entry["sha256"]:
            raise CheckpointError(f"checkpoint corrupt (S1): hash mismatch on {entry['path']}")
    grid_spec_file = directory / "grid_spec.json"
    if canonical.sha256_hex(grid_spec_file.read_bytes()) != manifest["config_hash"]:
        raise CheckpointError(f"checkpoint corrupt (S1): grid_spec hash mismatch in {directory}")
    try:
        config = json.loads(grid_spec_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CheckpointError(f"checkpoint corrupt (S1): bad grid_spec in {directory}") from exc
    state_file = directory / "state.json"
    try:
        state_obj = json.loads(state_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CheckpointError(f"checkpoint corrupt (S1): bad state.json in {directory}") from exc
    state_obj = _migrate(state_obj, state_file)
    jschema.validate(_load_schema("checkpoint_state.schema.json"), state_obj)
    validate_config(config)
    with h5py.File(directory / "fields.h5", "r") as handle:
        fields = handle["fields"]
        group = handle["checkpoint"]
        p = np.array(fields["p"], dtype=np.float64)
        phi = np.array(group["phi"], dtype=np.float64)
        if not np.array_equal(p, phi):
            raise CheckpointError(
                f"checkpoint corrupt (S1): /fields/p != /checkpoint/phi in {directory}"
            )
        valid = bool(int(group["conv_history_valid"][()]))
        conv = (
            np.array(group["conv_history_u"], dtype=np.float64),
            np.array(group["conv_history_v"], dtype=np.float64),
            np.array(group["conv_history_w"], dtype=np.float64),
        )
        rng_state = state_obj["rng"]["state"]
        rng = None
        if rng_state is not None:
            bitgen = np.random.PCG64()
            bitgen.state = rng_state
            rng = np.random.Generator(bitgen)
        else:
            rng = np.random.default_rng(int(state_obj["rng"]["seed"]))
        state = SimState(
            u=np.array(fields["u"], dtype=np.float64),
            v=np.array(fields["v"], dtype=np.float64),
            w=np.array(fields["w"], dtype=np.float64),
            phi=phi,
            t=float(state_obj["sim_time"]),
            step=int(state_obj["step"]),
            dt=float(state_obj["dt"]),
            conv_prev=conv if valid else None,
            history_valid=valid,
            segment_id=int(state_obj["segment_id"]),
            halving_count=int(state_obj["halving_count"]),
            rng=rng,
        )
    return RestoredRun(state=state, config=config, path=directory, run_id=str(state_obj["run_id"]))


def check_restart_compat(
    cli_config: dict[str, Any], ckpt_config: dict[str, Any], ckpt_sim_time: float
) -> None:
    """Enforce S7.5 restart precedence (only listed overrides may differ)."""
    if cli_config["time"]["scheme"] != ckpt_config["time"]["scheme"]:
        raise ConfigurationError("restart scheme mismatch (rejected_configuration)")
    if not cli_config["time"]["t_end"] > ckpt_sim_time:
        raise ConfigurationError("restart t_end must exceed checkpoint sim_time")
    pruned_cli = copy.deepcopy(cli_config)
    pruned_ckpt = copy.deepcopy(ckpt_config)
    pruned_cli["time"]["t_end"] = None
    pruned_ckpt["time"]["t_end"] = None
    pruned_cli["checkpoint"]["interval_steps"] = None
    pruned_ckpt["checkpoint"]["interval_steps"] = None
    for key in ("directory", "snapshot_interval_steps", "feature_interval_steps"):
        pruned_cli["outputs"][key] = None
        pruned_ckpt["outputs"][key] = None
    pruned_cli["run_id"] = None
    pruned_ckpt["run_id"] = None
    if pruned_cli != pruned_ckpt:
        raise ConfigurationError("restart config differs on authoritative fields")
