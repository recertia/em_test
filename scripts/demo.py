"""End-to-end capability demo (fast, no Docker, no network).

Runs entirely from the command line::

    uv run python scripts/demo.py

Stages: core solver accuracy, Taylor-Green decay, Tier C cylinder
with force sampling, snapshots/checkpoints/restart/features, AI
mutations, control API probes, and the benchmark registry. All
artefacts go to a temporary directory; the script exits 0 only if
every stage passes its checks.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent

from cfd_search import runner  # noqa: E402
from cfd_search.ai import control, mutations  # noqa: E402
from cfd_search.benchmarks import cylinder, mms, tgv  # noqa: E402
from cfd_search.serialize import (  # noqa: E402
    canonical,
    features,  # noqa: E402
    hdf5,
)
from cfd_search.serialize import checkpoint as ckpt  # noqa: E402
from cfd_search.serialize.config import validate_config  # noqa: E402
from cfd_search.solver import divgrad, invariants, schemes  # noqa: E402

STAGES: list[tuple[str, str, float]] = []


def _banner(title: str) -> None:
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}", flush=True)


def _record(name: str, detail: str, seconds: float) -> None:
    STAGES.append((name, detail, seconds))
    print(f"  -> {detail} ({seconds:.1f}s)", flush=True)


def _load_golden(name: str) -> dict[str, Any]:
    raw = (REPO / "configs" / "golden" / name).read_text(encoding="utf-8")
    return json.loads(raw)  # type: ignore[no-any-return]


def stage_mms_accuracy() -> None:
    _banner("[1/7] Core solver - MMS accuracy vs analytic field")
    start = time.perf_counter()
    cfg = _load_golden("g01_mms_16_ab2-cn.json")
    result = runner.run(cfg)
    assert result.outcome == "completed", result.outcome
    grid = validate_config(cfg).grid
    au, av, aw = mms.b1_velocity_faces(grid, 1.0)
    ana = np.stack(divgrad.to_cell_centres(au, av, aw, grid))
    num = np.stack(divgrad.to_cell_centres(result.state.u, result.state.v, result.state.w, grid))
    err = float(np.linalg.norm((num - ana).ravel()) / np.linalg.norm(ana.ravel()))
    assert err < 0.05, err
    _record(
        "MMS-16 ab2-cn",
        f"rel-L2 error {err:.3e} after {result.steps_taken} steps",
        time.perf_counter() - start,
    )


def stage_tgv_decay() -> None:
    _banner("[2/7] Benchmarks - Taylor-Green decay")
    start = time.perf_counter()
    cfg = tgv.build_config(32, t_end=0.5)
    validated = validate_config(cfg)
    result = runner.run(validated)
    assert result.outcome == "completed", result.outcome
    state0 = runner.build_initial_state(validated)
    e0 = invariants.specific_ke(state0.u, state0.v, state0.w, validated.grid)
    e1 = invariants.specific_ke(result.state.u, result.state.v, result.state.w, validated.grid)
    assert e1 < e0, (e0, e1)
    _record("TGV-32 decay", f"KE {e0:.4f} -> {e1:.4f} over t=0.5", time.perf_counter() - start)


def stage_cylinder() -> None:
    _banner("[3/7] Solids - Tier C cylinder with force sampling")
    start = time.perf_counter()
    seed = cylinder.run_seed(0, t_end=0.2, n_per_d=4, tier="C", run_id="demo-cyl")
    assert seed.outcome == "completed", seed.outcome
    assert len(seed.cds) == len(seed.times) and len(seed.cds) > 2
    _record(
        "Tier C cylinder D/4",
        f"{seed.steps} steps, Cd {seed.cds[-1]:.3f}, Cl {seed.cls[-1]:.4f}",
        time.perf_counter() - start,
    )


def stage_serialization(tmp: Path) -> None:
    _banner("[4/7] Serialization - snapshot, checkpoint, restart, features")
    start = time.perf_counter()
    cfg = _load_golden("g01_mms_8_ab2-cn.json")
    cfg["outputs"]["directory"] = str(tmp / "outputs")
    cfg["checkpoint"]["directory"] = str(tmp / "checkpoints")
    cfg["time"]["t_end"] = 0.05
    validated = validate_config(cfg)
    result = runner.run(validated)
    assert result.outcome == "completed", result.outcome
    grid = validated.grid
    snap = tmp / "snap.h5"
    hdf5.write_snapshot(
        snap, result.state, grid, run_id="demo", geometry_tier="none", pressure_kind="kinematic"
    )
    back, meta = hdf5.read_snapshot(snap)
    assert back.step == result.state.step and meta["run_id"] == "demo"
    ckpt_dir = ckpt.write_checkpoint(tmp / "ckpts", result.state, grid, cfg, run_id="demo")
    restored = ckpt.load_checkpoint(ckpt_dir)
    assert restored.state.step == result.state.step
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["time"]["t_end"] = 0.1
    cfg2["run_id"] = "demo-child"
    resumed = runner.restart_run(cfg2, restored.state)
    assert resumed.outcome == "completed", resumed.outcome
    force = schemes.resolve_force(cfg["body_force"])
    report = features.build_report(
        resumed.state,
        grid,
        validated.bcs,
        run_id="demo",
        force=force,
        nu=0.1,
        rho=1.0,
        mu=0.1,
        q_threshold=1.0,
        geometry_tier="none",
    )
    _record(
        "Serialize/restart",
        f"snapshot+ckpt round-trip ok, restart to t={resumed.state.t:.2f}, "
        f"{len(report['vortices'])} vortices, KE={report['integrals']['ke']['value']:.4f} J",
        time.perf_counter() - start,
    )


def stage_mutations() -> None:
    _banner("[5/7] AI loop - mutation validation, queue, lineage")
    start = time.perf_counter()
    base = _load_golden("g01_mms_8_ab2-cn.json")
    mutation = {
        "schema_version": "1.1.0",
        "mutation_id": "demo-m1",
        "changes": {"material": {"mu": 0.11}, "time": {"cfl_target": 0.4}},
    }
    events: list[dict[str, Any]] = []
    queue = mutations.MutationQueue(run_id="demo")
    verdict = queue.submit(mutation, base, event_sink=events.append)
    assert verdict.accepted, verdict.reason
    out = queue.apply_next(base, event_sink=events.append)
    assert out is not None
    record, applied = out
    assert applied["materials"]["mu"] == 0.11
    parent = canonical.sha256_hex(canonical.canonical_bytes(base))
    assert record.parent_hash == parent
    bad = queue.submit(
        {
            "schema_version": "1.1.0",
            "mutation_id": "demo-bad",
            "changes": {"material": {"mu": -1.0}},
        },
        base,
        event_sink=events.append,
    )
    assert not bad.accepted and bad.reason == "material_mu_nonpositive"
    kinds = [e["event"] for e in events]
    assert {
        "mutation_received",
        "mutation_validated",
        "mutation_queued",
        "mutation_applied",
        "mutation_rejected",
    } <= set(kinds)
    _record(
        "Mutations",
        f"applied {record.mutation_id}, lineage ok, invalid rejected ({bad.reason})",
        time.perf_counter() - start,
    )


def stage_control() -> None:
    _banner("[6/7] AI loop - control API probe + snapshot (in-process)")
    start = time.perf_counter()
    cfg = _load_golden("g01_mms_8_ab2-cn.json")
    result = runner.run(cfg)
    assert result.outcome == "completed", result.outcome
    grid = validate_config(cfg).grid
    ctx = control.SolverContext(
        state=result.state,
        grid=grid,
        abort_event=threading.Event(),
        probes=[],
        u_ref=result.u_ref,
        l_ref=result.l_ref,
    )
    probe = control.serve_request(
        {
            "schema_version": "1.1.0",
            "request_id": str(uuid.uuid4()),
            "operation": "probe_request",
            "params": {"location": {"i": 0, "j": 0, "k": 0}},
        },
        ctx,
    )
    assert probe["status"] == "completed", probe
    snap = control.serve_request(
        {
            "schema_version": "1.1.0",
            "request_id": str(uuid.uuid4()),
            "operation": "snapshot_request",
            "params": {},
        },
        ctx,
    )
    assert snap["status"] == "completed", snap
    payload = snap["payload"]
    _record(
        "Control API",
        f"probe u={probe['payload']['u']:.4f}, snapshot KE={payload['ke']:.4f}, "
        f"div={payload['div_abs_max']:.2e}",
        time.perf_counter() - start,
    )


def stage_registry() -> None:
    _banner("[7/7] Reference governance - benchmark registry")
    start = time.perf_counter()
    from cfd_search.benchmarks import references

    reg = references.load_registry()
    rows = [f"{ds_id}={reg.datasets[ds_id].approval_status}" for ds_id in sorted(reg.datasets)]
    assert reg.datasets["GHIA1982_RE1000_CENTERLINES"].approval_status == "approved"
    assert reg.datasets["TAYLOR_GREEN_RE100_REFERENCE"].approval_status == "approved"
    _record("Registry", "hash-verified: " + ", ".join(rows), time.perf_counter() - start)


def main() -> int:
    overall = time.perf_counter()
    print("cfd-search capability demo", flush=True)
    with tempfile.TemporaryDirectory(prefix="cfd_demo_") as tmp:
        stage_mms_accuracy()
        stage_tgv_decay()
        stage_cylinder()
        stage_serialization(Path(tmp))
        stage_mutations()
        stage_control()
        stage_registry()
    total = time.perf_counter() - overall
    print(f"\n{'=' * 64}\nDEMO PASS - {len(STAGES)} stages in {total:.1f}s", flush=True)
    for name, detail, seconds in STAGES:
        print(f"  [{seconds:6.1f}s] {name}: {detail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
