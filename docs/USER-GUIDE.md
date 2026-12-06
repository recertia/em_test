# cfd-search user guide — operating the application

Pure-Python incompressible CFD design-search pipeline (SPEC-CFD-2.6).
This guide covers installation, running simulations, configuration,
checkpoints, exports, benchmarks, the AI loop, containers, testing,
and troubleshooting. Normative rules live in `docs/SPEC.md`; phase
history lives in `docs/M0…M5-REPORT.md` and `docs/STATUS-REPORT.md`.

## 1. Installation

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), network
access for the first sync, and (for the Docker tier) a Docker daemon.

```powershell
cd D:\musetest
uv sync --extra test --extra dev
```

This creates `.venv` (pinned by `uv.lock`, the approved lock
artefact). Optional extras: `export` (trimesh, STL), `amg` (PyAMG
cross-check), `viz` (pyvista). The solver never requires them:

```powershell
uv run python -c "import cfd_search.runner; print('ok')"
```

Verify the install (PR tier, ~2 min):

```powershell
uv run pytest cfd_search/tests -m "not nightly and not docker" -q
uv run ruff check .
uv run ruff format --check .
uv run mypy cfd_search
```

## 2. Quickstart

Run a golden case end to end (8³ MMS box, seconds):

```powershell
uv run python -m cfd_search run configs/golden/g01_mms_8_ab2-cn.json
```

Expected output (values vary):

```
mms-8 completed steps=2 t=0.05 steady=False events=9
```

Outputs land under the config's `outputs.directory`
(`outputs/...`), checkpoints under `checkpoint.directory`. The run
refuses to start if the outputs directory already exists
(`overwrite_policy: reject`) — delete it or point the config
elsewhere. See §7 for the output layout.

For a guided tour of every capability (solver accuracy, benchmarks,
Tier C solids with force sampling, serialization/restart, AI
mutations, control API, registry) in under 10 seconds, run the
command-line demo:

```powershell
uv run python scripts/demo.py
```

For the physics deep-dive (MMS convergence order, convection energy
conservation, Taylor-Green energy budget, turbulence spectrum,
vortex census, wall shear vs analytic):

```powershell
uv run python scripts/demo_physics.py
```

## 3. Command line reference

```powershell
uv run python -m cfd_search run <config.json> [--restart <ckpt-dir>]
uv run python -m cfd_search export-stl <fields-or-checkpoint> <out.stl>
```

Exit codes: `0` completed (or STL written), `1` run failed
(`failed_pressure`, `diverged`, `crashed`, `cancelled`) with
`failure_detail=` printed, `2` usage/config rejection
(`rejected_configuration: ...`). There is deliberately no
`--force`/`--skip-checks` flag: rejected configurations stop here.

`--restart` resumes from a checkpoint directory
(`checkpoints/step_NNNNNN/`); see §8 for the precedence rules.
`export-stl` accepts a snapshot `fields.h5` file or a checkpoint
directory; Tier B/C masks come from the checkpoint's stored
`solid_mask`, and Tier C sidecars are labelled
`surface_representation: stair_step`.

## 4. Configuration guide

Configs are JSON validated against `schemas/config.schema.json`
(`schema_version` must be `"1.1.0"`); unknown top-level fields
reject. Start from `configs/golden/` (`g01` MMS, `g02` Poiseuille,
`g03` quasi-2D cavity) and the `g04_*` invalid set, which documents
ten rejection cases. Required blocks:

- `domain`: `bounds` `[[x0,x1],[y0,y1],[z0,z1]]`, `cells`
  `[Nx,Ny,Nz]` (each ≥ 4). Spacings are derived; supplying
  `dx`/`dy`/`dz` rejects.
- `materials`: `rho > 0`, `mu > 0`. Supplying `nu` anywhere rejects;
  `nu = mu/rho` is always derived.
- `boundary_conditions`: per-face `{type, normal_value,
  tangential_values, pressure_type, pressure_value}`. Face types:
  `periodic` (both faces of an axis), `no_slip`, `moving_wall`,
  `prescribed_velocity`, `slip`, `uniform_inflow`, `convective_outflow`,
  `pressure_outlet`. Inflow without an outflow/outlet rejects;
  nonzero `pressure_value` is allowed on `pressure_outlet` only.
- `geometry`: `{tier, sdf, parameters}`. Tier `none` (no SDF);
  tiers `B`/`C` require an SDF tree (`sphere`, `box`, `plane`,
  `finite_cylinder`, `union`/`intersection`/`difference`) with
  `{"parameter": name}` leaves declared in `parameters`. Tier `A`
  solids are declared via boundary conditions, not SDF.
- `initial_condition`: velocity `zero` | `uniform` (+`vector`) |
  `named_analytic` (`mms_b1/b2/b4`, `cylinder_base/perturbed`
  — cylinder ICs need tier B/C and `projected_initial` pressure);
  pressure `zero` | `projected_initial`.
- `body_force`: `none` | `constant` (+`vector_acceleration`) |
  `manufactured` (+`manufactured_id`, MMS/benchmark cases only).
- `time`: `scheme` (`ab2-cn` production, `explicit-ref`
  verification-only), `run_mode` (`unsteady` | `steady` + `steady`
  block), `t_end`, `dt_mode` (`computed` + `cfl_target ∈ (0,1]`
  | `fixed` + `dt_fixed`, which must pass the initial CFL check or
  the config rejects), `max_steps`.
- `pressure`: `method` (`auto` | `direct` | `pcg`). `rtol`/`max_iter`
  must equal the frozen 1e-10/2000 unless `sensitivity_run` is
  true (then they are labelled non-production). `direct` with a
  Dirichlet pressure axis, any solid, outflow, or face-varying
  normal BC rejects — it is never rerouted to PCG.
- `checkpoint`, `outputs` (snapshot/feature intervals, `0` = final
  only; `stl: {enabled, path?}`), `features` (`q_threshold`,
  `report_wall_shear`), `probes` (`[{name, indices}]`),
  `random` (`seed`), `characteristics` (velocity scales / KE bound;
  missing scales reject), `limits` (`max_cells`,
  `memory_budget_bytes`, both required — estimate is
  240 bytes/cell, refused pre-allocation), and
  `baseline_mutation_policy` (nullable inflow/outlet ranges).

Common rejections to check first: unknown top-level field, missing
`memory_budget_bytes`, `mu`/`rho` ≤ 0, `cfl_target` outside (0,1],
inflow without outlet, `BDF2` scheme, restart+mutation combined.

## 5. Running simulations

`run` validates, builds the initial state, selects dt (`computed`
from `cfl_target`/S_conv, `fixed` only if it passes), then steps to
`t_end`. During the run: pre-step CFL check (violation aborts the
segment, halves dt, restores the segment start; more than 3 halvings
diverges as `cfl_halving_exhausted`); exactly one shortened landing
step to hit `t_end`; per-step hard gates in S6 order (finite →
divergence < 1e-6 → faces < 1e-12 → KE ≤ 1.5·KE_bound). Outcomes:
`completed` | `failed_pressure` | `diverged` | `crashed` |
`cancelled` | `rejected_configuration`. Steady mode additionally
needs `residual < residual_tolerance` for `sustain_steps`.

Library use (same machinery the CLI drives):

```python
from cfd_search.serialize.config import validate_config
from cfd_search import runner

validated = validate_config(json.load(open("configs/golden/g01_mms_8_ab2-cn.json")))
result = runner.run(validated)
print(result.outcome, result.steps_taken, result.state.t)
```

## 6. Outputs

Each run writes (all paths from the config):

- `outputs/<run>/fields/step_%06d.h5` — HDF5 snapshots:
  `/fields/{u,v,w,p}` (p is kinematic `phi`, `m²/s²`),
  `/grid/{x,y,z}_{centres,faces}`; attrs carry `schema_version`,
  `geometry_tier`, `run_id`, `step`, `sim_time`.
- `outputs/<run>/features/step_%06d.json` — feature reports
  (schema-frozen): vortices, wall shear (each with its tier),
  integrals, residuals, every quantity with units.
- `outputs/<run>/run.jsonl` — one JSON object per line; every
  record has `timestamp`, `level`, `event`, `run_id`,
  `sequence_no` (1..N); stepping records add `step`, `sim_time`,
  and applicable hashes. Event names are the frozen S7.6 set
  (`FROZEN_EVENTS` in `cfd_search/serialize/jsonlog.py`).
- `outputs/<run>/manifest.json` + `baseline/` — run manifest
  (scheme, solver detail, scales, hashes, outcome) and the
  immutable baseline config + `.sha256` (re-hashed before every
  mutated run; mismatch fails closed).
- `checkpoints/step_%06d/{fields.h5,grid_spec.json,state.json,
  manifest.json}` — atomic checkpoints; `fields.h5` adds
  `/checkpoint/{conv_history_*, conv_history_valid, phi,
  solid_mask}` (Tier B/C).

Read snapshots back in Python with
`cfd_search.serialize.hdf5.read_snapshot(path)` → `(SimState,
meta)`; Tier B/C masks with
`cfd_search.serialize.checkpoint.read_solid_mask(fields_h5)`.

## 7. Checkpoints and restart

```powershell
uv run python -m cfd_search run config.json --restart checkpoints/step_000100
```

Restart precedence (S7.5): the checkpoint's grid_spec/state are
authoritative for domain, materials, BCs, geometry, scheme,
pressure, RNG lineage, and baseline. The CLI config may change ONLY
`t_end` (must exceed checkpoint `sim_time`), checkpoint interval,
output directory/intervals, and `run_id` (new child run); anything
else mismatched rejects, and restart+mutation combined rejects.
AB2 history resumes only if the checkpoint stored it valid,
otherwise the run bootstraps (logged); a scheme change rejects.
A directory without a valid manifest (parseable, schema + config
hash match) counts as absent; `*.tmp` crash leftovers are ignored.

## 8. STL export

```powershell
uv run python -m cfd_search export-stl checkpoints/step_000100 surf.stl
uv run python -m cfd_search export-stl outputs/run/fields/step_000010.h5 surf.stl
```

Needs the `export` extra (`pip install cfd-search[export]`), else an
explicit error naming trimesh — never a failed run. Checkpoint input
contributes the stored Tier B/C stair-step mask; snapshot input has
no mask (tier none). Output is binary STL plus
`<out.stl>.sidecar.json` (triangle count, area, `geometry_tier`,
`surface_representation: stair_step`, trimesh version). Empty masks
yield a valid 0-triangle STL. The solver never imports trimesh
(enforced by test).

## 9. Benchmarks

Builders in `cfd_search/benchmarks/` produce ready configs:

| Case | Builder | Gate (frozen) |
|---|---|---|
| Poiseuille | `poiseuille` / golden `g02` | rel L2 < 1e-3 @Ny=64 |
| Quasi-2D cavity | `quasi2d` / golden `g03` | Ghia RMS ≤ 3% per profile |
| Taylor-Green | `tgv.build_config(n, t_end)` | 64³ KE within 3% at t=5,10 + monotone decay |
| True-3D cavity | `cavity3d.build_config(n, t_end)` | 48³-vs-64³ self-agreement ≤ 5% (labelled fallback) |
| Cylinder Re=100 | `cylinder.build_config(...)` | 5-seed Cd 1.25–1.45, St 0.16–0.18 (not binding per ADR-011) |
| MMS ladders | golden `g01` + `test_mms_time` | spatial ≥ 1.8, temporal ≥ 1.7/0.9 |

External references live in `benchmarks/references/registry.json`
(S12 governance: SHA-256 verified pre-solve; missing/unapproved/
mismatch blocks the test before any solve). Current registry: Ghia
1982 centerlines APPROVED; Taylor-Green Re=100 computed fallback
APPROVED (ADR-012, labelled — never called external validation);
true-3D cavity absent (Release fallback recorded in
`docs/TRUE3D_FALLBACK.md`). Never edit a reference file in place;
cost pilots live in `cfd_search/tests/test_perf.py` (nightly).

## 10. Sensitivity runs

Set `sensitivity_run: true` to vary frozen knobs (currently
`pressure.rtol`/`max_iter` and `cfl_target`); every record and the
manifest carry the sensitivity/non-production label, and production
(`sensitivity_run: false`) rejects any deviation. The SENS-01 suite
(CFL × rtol × scheme on forced-PCG MMS32-B1) runs as:

```powershell
uv run pytest cfd_search/tests/test_sens.py -q -s   # nightly tier
```

or programmatically via
`cfd_search.benchmarks.sensitivity.run_suite()` → labelled JSON
document (config, outcome, steps, rel-L2 vs analytic, wall time).

## 11. AI loop: mutations

Mutations apply between runs only, validated pre-solve against
`schemas/mutation.schema.json`, queued sequentially (max 32
pending), and always judged against the immutable original baseline.
Body: `{schema_version, mutation_id, changes}` with `changes` drawn
from the whitelist — `material{mu,rho}` (±20% of the original
baseline, > 0), `boundary{inflow_velocity,outlet_pressure_pa}`
(only if the baseline declares the face and a policy range),
`grid_refinement{factors{x,y,z}}` (1.5/2.0, within caps),
`geometry_parameters{name:value}` (declared names, in bounds),
`time{scheme,cfl_target}`. Prohibited: SDF-tree replacement,
compounding, `mu`/`rho` ≤ 0, direct `nu`, undeclared boundary
changes, restart+mutation, malformed JSON, non-whitelist fields.
Rejections return data (`reason` + `detail`), never raise, and are
logged with `rejection_reason`.

```python
from cfd_search.ai import mutations

queue = mutations.MutationQueue(run_id="my-run")  # run_id enables S7.6 envelopes
verdict = queue.submit(mutation, baseline, event_sink=log.append)
if verdict.accepted:
    record, applied = queue.apply_next(baseline, event_sink=log.append)
    lineage = mutations.build_lineage(...)  # parent/resulting hash chain
```

Untrusted validation runs in a disposable child process (60 s wall
clock, bounded capture; timeout/crash rejects, host unaffected):

```powershell
uv run python -m cfd_search.ai.validator validate --baseline base.json `
  --mutation mut.json --expected-sha256 <hex> --schemas schemas/ [--restart-pending]
```

Post-run acceptance (`judge_acceptance`) requires `completed` plus
clean invariants — a planted invariant violation blocks acceptance
(AI-04). The full unattended cycle (validate → run → judge) is the
`cycle` subcommand (`--output` dir), which is also what runs inside
the sandbox container (SBX-03).

## 12. AI loop: control API and sandbox

The control API is in-process (never a network service): the solver
thread owns all state; callers enqueue immutable requests; the
solver polls them only at timestep boundaries. Operations:
`snapshot_request` (min/max vel, div, phi range, KE; field bytes
only if `include_fields` and ≤ 64 MiB), `probe_request`
(cell-centred value at 0-based `(i,j,k)` or named probe;
out-of-range rejects, never clips), `abort_request` (honoured
between steps with a final checkpoint flush). Wire it with
`ControlQueue` + `BoundaryControl`:

```python
import threading
from cfd_search.ai import control

bus = control.ControlQueue()
abort = threading.Event()
boundary = control.BoundaryControl(
    bus,
    abort_event=abort,
    probes=[],
    u_ref=u_ref,
    l_ref=l_ref,
    event_sink=log.append,
    run_id="my-run",
)
future = bus.submit(
    {
        "schema_version": "1.1.0",
        "request_id": uuid,
        "operation": "probe_request",
        "params": {"location": {"i": 0, "j": 0, "k": 0}},
    }
)
result = runner.run(cfg, boundary_hook=boundary.poll, should_abort=boundary.abort_hook)
reply = future.result(timeout=60)  # schema-validated response
```

Limits: 128 pending (overflow `control_queue_full`), request-id
dedup (≥ 1024 retained; duplicates return the cached response with
`status: duplicate`), nothing persisted across crashes, no implicit
replay.

Sandbox (SPEC S8.4): `sandbox/Dockerfile` builds `cfd-validator`
(base pinned by digest; fixed validator entrypoint, exec form, no
shell) with `sandbox/image.lock.json` recording the real base and
built digests — never invent digests; rebuilding changes the image
Id, so update the lock (SBX-04 fails loudly otherwise, like any
golden). Runtime confinement: `--network none`, read-only rootfs,
tmpfs `/tmp` + `/output` only writable, read-only `/input`, 4 CPU /
8 GiB / 256 pids, non-root, `--cap-drop ALL`, no-new-privileges,
fixed command, env allowlist. Note: `docker cp` cannot read tmpfs
mounts, so SBX-03 asserts the cycle over stdout.

## 13. Testing and CI

| Tier | Command | Budget |
|---|---|---|
| PR (default gate) | `pytest -m "not nightly and not docker"` + `ruff check` + `ruff format --check` + `mypy` | < 10 min |
| Nightly | `pytest -m "nightly and not docker"` | < 60 min |
| Docker | `pytest -m docker` (needs daemon) | — |
| Release-only | `CFDRUN_GEOM03=1 pytest test_geom_campaign.py::test_geom03…` | 8 h budget |

`.github/workflows/ci.yml` runs `gates` + `docker` on push/PR,
`nightly` on schedule/manual dispatch, and `linux-ref`, which
builds `sandbox/Dockerfile.ci` and runs the PR suite inside it —
the Linux reference leg (first non-Windows evidence). Reproduce
locally with `docker build -f sandbox/Dockerfile.ci -t cfd-ci:local
. && docker run --rm cfd-ci:local`. Full Release steps, timing
table, and the S2 list live in `docs/RELEASE.md` (PERF-02).

## 14. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `rejected_configuration` at startup | Invalid config (see §4 list) | Read the reason; diff against a golden config |
| `outputs directory … exists` | Previous run outputs | Remove dir or retarget `outputs.directory` |
| `failed_pressure` / `pressure_nonconvergence` | PCG/Helmholtz exceeded frozen tolerance | Investigate (mesh/BC sanity); never loosen tolerance on production |
| `diverged/cfl_halving_exhausted` | Sustained CFL violation | Smaller `cfl_target`, finer mesh, or check for instability/BC error |
| `diverged/steady_not_converged` | Steady tolerance/sustain too strict or `max_steps` hit | Loosen steady block or extend budget deliberately |
| `diverged` + `invariant_violation` | NaN/div/faces/KE gate tripped | Inspect `run.jsonl` (`check`, `detail`, `value`) |
| Baseline hash mismatch | Edited/moved `baseline/` | Restore from the run outputs; never hand-edit baselines |
| Checkpoint `S1` errors | Corrupt/tampered checkpoint files | Re-run from an earlier valid checkpoint |
| `mutation_queue_full` / `control_queue_full` | Queue overflow | Drain/submit fewer; overflow always rejects, never drops silently |
| `validation_timeout` / `validator_crash` | Bad/slow mutation payload | Rejection is the safe outcome; inspect tails |
| SBX/docker failures | Daemon down or stale lock digests | Start daemon; rebuild image and update `image.lock.json` |
| `outlet_pressure_requires_m4`-style errors | Pre-M4 terminology | Obsolete: M4 accepts in-range nonzero outlet pressure |

## 15. FAQ

- *Where do I start?* §2 quickstart, then a golden config closest to
  your case, then §4 for the field you need to change.
- *Which scheme?* `ab2-cn` for production; `explicit-ref` is
  verification-only.
- *Direct or PCG pressure?* Leave `method: auto` unless you are
  testing solver selection itself.
- *Can I change the mesh mid-study?* Only via a validated
  `grid_refinement` mutation (1.5/2.0, within caps) or a new config;
  never by editing artefacts.
- *How do I cite results?* Run id + config hash + seed (+ image/lock
  digests for sandboxed runs) from the manifest; reference dataset
  IDs + hashes from `benchmarks/references/registry.json`.
- *Something contradicts this guide?* `docs/SPEC.md` wins; file-checked
  behaviour wins over comments. Report the gap.
