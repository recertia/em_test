"""SYS-SBX-03/04 Docker cycle + inspection (S8.4, needs daemon).

One module-scoped container: SBX-03 proves unattended completion, SBX-04
inspects its settings and the lock-file digests. Rebuilding the image
changes its Id: update ``sandbox/image.lock.json`` (built digest + date)
before re-running, the same as any golden.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from cfd_search.serialize import canonical
from cfd_search.serialize.config import validate_config
from cfd_search.tests.helpers import make_wall_box_config

pytestmark = pytest.mark.docker

REPO = Path(__file__).resolve().parents[2]
IMAGE = "cfd-validator:m3"
BASE_IMAGE = "python:3.12-slim-bookworm"


def _cavity_baseline() -> dict[str, Any]:
    cfg = make_wall_box_config()
    cfg["domain"]["cells"] = [32, 32, 32]
    cfg["domain"]["bounds"] = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    cfg["materials"] = {"rho": 1.0, "mu": 0.001}
    cfg["boundary_conditions"]["y_max"] = {
        "type": "moving_wall",
        "normal_value": 0.0,
        "tangential_values": [1.0, 0.0],
        "pressure_type": "neumann",
        "pressure_value": 0.0,
    }
    cfg["time"]["t_end"] = 0.5
    cfg["time"]["cfl_target"] = 0.5
    cfg["limits"] = {"max_cells": 32**3, "memory_budget_bytes": 240 * 32**3}
    validate_config(cfg)
    return cfg


def _run_docker(args: list[str], timeout_s: float = 600.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout_s)


def _ensure_image() -> None:
    probed = _run_docker(["inspect", IMAGE, "--format", "{{.Id}}"])
    if probed.returncode != 0:
        built = _run_docker(["build", "-f", "sandbox/Dockerfile", "-t", IMAGE, "."])
        assert built.returncode == 0, built.stderr[-2000:]
    pulled = _run_docker(["pull", BASE_IMAGE])
    assert pulled.returncode == 0, pulled.stderr[-2000:]


def _host_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


@pytest.fixture(scope="module")
def cycle_container(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[dict[str, Any], None, None]:
    _ensure_image()
    # NOTE: inputs live in a stable side dir, not pytest tmp: the Docker
    # Desktop file-sharing proxy denies binds of fresh pytest tmp trees.
    work = Path(_host_path(REPO.parent / "tmp") + f"/sbx3-{uuid.uuid4().hex[:8]}")
    work.mkdir(parents=True, exist_ok=True)
    inputs = work / "input"
    inputs.mkdir(exist_ok=True)
    baseline = _cavity_baseline()
    raw = canonical.canonical_bytes(baseline)
    (inputs / "baseline.json").write_bytes(raw)
    digest = canonical.sha256_hex(raw)
    (inputs / "mutation.json").write_text(
        json.dumps(
            {
                "schema_version": "1.1.0",
                "mutation_id": "sbx3-mu",
                "changes": {"material": {"mu": 0.0012}},
            }
        ),
        encoding="utf-8",
    )
    name = f"sbx-m3-{uuid.uuid4().hex[:12]}"
    ran = _run_docker(
        [
            "run",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/output",
            "-v",
            f"{_host_path(inputs)}:/input:ro",
            "--cpus",
            "4",
            "--memory",
            "8g",
            "--pids-limit",
            "256",
            "--user",
            "10001:10001",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            IMAGE,
            "cycle",
            "--baseline",
            "/input/baseline.json",
            "--mutation",
            "/input/mutation.json",
            "--expected-sha256",
            digest,
            "--schemas",
            "/work/schemas",
            "--output",
            "/output",
        ]
    )
    yield {
        "name": name,
        "exit_code": ran.returncode,
        "stdout": ran.stdout,
        "stderr": ran.stderr[-2000:],
        "baseline_hash": digest,
    }
    _run_docker(["rm", "-f", name])
    shutil.rmtree(work, ignore_errors=True)


def test_sbx03_docker_cavity_cycle_completes_unattended(
    cycle_container: dict[str, Any],
) -> None:
    # NOTE: /output is tmpfs, which `docker cp` cannot read by design, so
    # the cycle reports over stdout; file-level artefacts are proven by
    # the local cycle test (same code bytes run in both places).
    assert cycle_container["exit_code"] == 0, cycle_container["stderr"]
    summary = json.loads(cycle_container["stdout"])
    assert summary["cycle_outcome"] == "completed"
    assert summary["run_outcome"] == "completed"
    assert summary["mutation_verdict"] == {"accepted": True, "reason": None, "detail": None}
    assert summary["acceptance"] == {"accepted": True, "reason": None, "detail": None}


def test_sbx04_container_matches_s84_and_digests_real(
    cycle_container: dict[str, Any],
) -> None:
    inspected = _run_docker(["inspect", cycle_container["name"]])
    assert inspected.returncode == 0
    container = json.loads(inspected.stdout)[0]
    host_cfg = container["HostConfig"]
    assert host_cfg["NetworkMode"] == "none"
    assert host_cfg["ReadonlyRootfs"] is True
    assert "/tmp" in host_cfg["Tmpfs"] and "/output" in host_cfg["Tmpfs"]
    assert any(bind.endswith(":/input:ro") for bind in host_cfg["Binds"])
    assert host_cfg["Memory"] == 8 * 2**30
    assert host_cfg["NanoCpus"] == 4_000_000_000
    assert host_cfg["PidsLimit"] == 256
    assert host_cfg["CapDrop"] == ["ALL"]
    assert any("no-new-privileges" in opt for opt in host_cfg["SecurityOpt"])
    assert container["Config"]["User"] == "10001:10001"
    env_names = {entry.split("=", 1)[0] for entry in container["Config"]["Env"]}
    assert env_names <= {
        "PATH",
        "HOSTNAME",
        "LANG",
        "GPG_KEY",
        "PYTHON_VERSION",
        "PYTHON_SHA256",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "PIP_NO_CACHE_DIR",
        "PYTHONPATH",
    }
    image = json.loads(_run_docker(["inspect", IMAGE]).stdout)[0]
    assert image["Config"]["Entrypoint"] == ["python", "-m", "cfd_search.ai.validator"]
    assert image["Config"]["User"] == "10001:10001"
    lock = json.loads((REPO / "sandbox" / "image.lock.json").read_text(encoding="utf-8"))
    assert lock["base_image"] == BASE_IMAGE
    assert lock["built_image_digest"] == image["Id"]
    base = json.loads(_run_docker(["inspect", BASE_IMAGE]).stdout)[0]
    assert any(entry.endswith(lock["base_digest"]) for entry in base.get("RepoDigests", []))
