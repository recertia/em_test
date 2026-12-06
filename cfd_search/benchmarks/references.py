"""Benchmark reference registry loader (BENCH-06, M1 subset).

Validates IDs, file existence, provenance presence, and SHA-256 hashes at
load time (pre-solve), and gates dataset use on ``approval_status``.
File paths in the registry are repository-relative (``benchmarks/...``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cfd_search
from cfd_search.solver.exceptions import ConfigurationError

REGISTRY_SCHEMA_VERSION = "1.1.0"
REGISTRY_ENV_VAR = "CFD_BENCHMARKS_DIR"


class DatasetNotApprovedError(ConfigurationError):
    """Reference dataset is not approved for benchmark comparison."""


@dataclass(frozen=True)
class RegistryFile:
    path: str
    sha256: str


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    benchmark: str
    files: tuple[RegistryFile, ...]
    provenance: str
    approval_status: str


@dataclass(frozen=True)
class Registry:
    datasets: dict[str, Dataset]
    root: Path


def registry_dir(path: str | Path | None = None) -> Path:
    """Resolve the references directory: explicit > env > package default."""
    if path is not None:
        return Path(path)
    env = os.environ.get(REGISTRY_ENV_VAR)
    if env:
        return Path(env)
    package = Path(cfd_search.__file__).resolve().parent
    return package.parent / "benchmarks" / "references"


def load_registry(path: str | Path | None = None) -> Registry:
    """Load and fully validate a registry (IDs, files, provenance, hashes)."""
    refdir = registry_dir(path)
    reg_file = refdir / "registry.json"
    if not reg_file.is_file():
        raise ConfigurationError(f"registry file missing: {reg_file}")
    try:
        obj = json.loads(reg_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"registry is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ConfigurationError("registry schema_version must be '1.1.0'")
    entries = obj.get("datasets")
    if not isinstance(entries, list) or not entries:
        raise ConfigurationError("registry has no datasets")
    root = refdir.parent.parent
    datasets: dict[str, Dataset] = {}
    for entry in entries:
        dataset = _validate_entry(entry, root)
        if dataset.dataset_id in datasets:
            raise ConfigurationError(f"duplicate dataset_id {dataset.dataset_id!r}")
        datasets[dataset.dataset_id] = dataset
    return Registry(datasets=datasets, root=root)


def _validate_entry(entry: Any, root: Path) -> Dataset:
    if not isinstance(entry, dict):
        raise ConfigurationError("registry dataset entry must be an object")
    dataset_id = entry.get("dataset_id")
    if not dataset_id or not isinstance(dataset_id, str):
        raise ConfigurationError("registry dataset_id must be a nonempty string")
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        raise ConfigurationError(f"dataset {dataset_id}: no files listed")
    resolved: list[RegistryFile] = []
    for item in files:
        if not isinstance(item, dict):
            raise ConfigurationError(f"dataset {dataset_id}: file entry must be an object")
        rel = item.get("path")
        want = item.get("sha256")
        if not rel or not isinstance(rel, str):
            raise ConfigurationError(f"dataset {dataset_id}: file path missing")
        if not want or not isinstance(want, str):
            raise ConfigurationError(f"dataset {dataset_id}: file hash missing")
        full = root / rel
        if not full.is_file():
            raise ConfigurationError(f"registry file missing: {full}")
        digest = hashlib.sha256(full.read_bytes()).hexdigest()
        if digest.upper() != want.upper():
            raise ConfigurationError(f"registry hash mismatch: {full}")
        resolved.append(RegistryFile(path=rel, sha256=want))
    provenance = entry.get("provenance")
    if not provenance or not isinstance(provenance, str):
        raise ConfigurationError(f"dataset {dataset_id}: provenance missing")
    benchmark = entry.get("benchmark")
    if not benchmark or not isinstance(benchmark, str):
        raise ConfigurationError(f"dataset {dataset_id}: benchmark missing")
    status = entry.get("approval_status")
    if not status or not isinstance(status, str):
        raise ConfigurationError(f"dataset {dataset_id}: approval_status missing")
    return Dataset(
        dataset_id=dataset_id,
        benchmark=benchmark,
        files=tuple(resolved),
        provenance=provenance,
        approval_status=status,
    )


def get_approved_dataset(
    dataset_id: str, path: str | Path | None = None
) -> tuple[Dataset, dict[str, Any]]:
    """Load, validate, approval-gate, and parse a reference dataset.

    Raises before any solve on invalid registries or unapproved data.
    Profile files map ``u``/``v`` to ``(stations, values)`` in file
    order; series files map ``t``/``KE``/``dissipation`` to columns.
    """
    registry = load_registry(path)
    dataset = registry.datasets.get(dataset_id)
    if dataset is None:
        raise ConfigurationError(f"unknown dataset_id {dataset_id!r}")
    if dataset.approval_status != "approved":
        raise DatasetNotApprovedError(
            f"dataset {dataset_id} not approved (status={dataset.approval_status}); "
            "benchmark blocked until registry approval"
        )
    parsed: dict[str, Any] = {}
    for item in dataset.files:
        full = registry.root / item.path
        for key, value in _parse_dataset_file(full).items():
            if key in parsed:
                raise ConfigurationError(f"dataset {dataset_id}: duplicate key {key!r}")
            parsed[key] = value
    has_profiles = "u" in parsed and "v" in parsed
    has_series = "t" in parsed and "KE" in parsed and "dissipation" in parsed
    if not has_profiles and not has_series:
        raise ConfigurationError(f"dataset {dataset_id}: need u/v profiles or t/KE series")
    return dataset, parsed


def _data_rows(path: Path) -> tuple[list[str] | None, list[list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(line for line in handle if not line.lstrip().startswith("#"))
        header = next(reader, None)
        return header, [record for record in reader]


def _parse_dataset_file(path: Path) -> dict[str, Any]:
    header, rows = _data_rows(path)
    if header == ["profile", "station", "value"]:
        return _parse_profiles(path, rows)
    if header == ["t", "KE", "dissipation"]:
        return _parse_series(path, rows)
    raise ConfigurationError(f"dataset file {path}: bad header {header}")


def _parse_profiles(
    path: Path, rows: list[list[str]]
) -> dict[str, tuple[list[float], list[float]]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for record in rows:
        if len(record) != 3:
            raise ConfigurationError(f"dataset file {path}: bad row {record}")
        profile, station, value = record
        grouped.setdefault(profile, []).append((float(station), float(value)))
    parsed = {}
    for profile, pairs in grouped.items():
        if not pairs:
            raise ConfigurationError(f"dataset file {path}: empty profile {profile!r}")
        stations = [station for station, _ in pairs]
        if any(b <= a for a, b in zip(stations, stations[1:])):
            raise ConfigurationError(f"dataset file {path}: stations not ascending")
        parsed[profile] = (stations, [value for _, value in pairs])
    return parsed


def _parse_series(path: Path, rows: list[list[str]]) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {"t": [], "KE": [], "dissipation": []}
    for record in rows:
        if len(record) != 3:
            raise ConfigurationError(f"dataset file {path}: bad row {record}")
        stamp, ke, dissipation = (float(entry) for entry in record)
        cols["t"].append(stamp)
        cols["KE"].append(ke)
        cols["dissipation"].append(dissipation)
    if not cols["t"]:
        raise ConfigurationError(f"dataset file {path}: empty series")
    if any(b <= a for a, b in zip(cols["t"], cols["t"][1:])):
        raise ConfigurationError(f"dataset file {path}: t not ascending")
    return cols
