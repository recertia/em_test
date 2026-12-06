# Release procedure (M5, PERF-02)

Reference runner: 4 vCPU, 8 GB, Linux x86-64, Python 3.12 (SPEC S10);
actual hardware goes in each run manifest. Budget: < 8 h wall time
for the whole Release; anything unexecutable in budget is a blocked
S2 item, never a pass.

## Gate tiers

- PR (< 10 min): unit, identities, operator MMS, projection, smoke:
  `uv run pytest cfd_search/tests -m "not nightly and not docker" -q`
  plus `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run mypy cfd_search`.
- Nightly (< 60 min): `uv run pytest cfd_search/tests -m "nightly and
  not docker" -q` (benchmarks, pilots, sensitivity, Tier B/C
  diagnostics).
- Docker: `uv run pytest cfd_search/tests -m docker -q` (needs a
  daemon; builds/verifies `cfd-validator` via `sandbox/Dockerfile`
  against `sandbox/image.lock.json`).
- Release-only (env-gated, excluded from every tier above):
  `CFDRUN_GEOM03=1 uv run pytest
  cfd_search/tests/test_geom_campaign.py::test_geom03_five_seed_cd_st`.

## Release steps

1. Fresh checkout at the release commit; record `git rev-parse HEAD`.
2. `uv sync --frozen --extra test --extra dev` (pinned `uv.lock`).
3. Run the PR tier + `ruff check` + `ruff format --check` + `mypy`.
   All must be green; anything red blocks the Release.
4. Run the nightly tier. All must be green (GEOM-03 skips without
   `CFDRUN_GEOM03=1`; see step 6).
5. Run the docker tier against a live daemon.
6. GEOM-03 only if binding (ADR-011 rules it not binding at 1364 h
   projected vs 8 h budget): with `CFDRUN_GEOM03=1`, run the 5-seed
   campaign; gate on 5-seed mean Cd 1.25–1.45, St 0.16–0.18, >= 10
   Cl cycles per seed; flag std(St) > 0.01.
7. Sensitivity: `uv run pytest cfd_search/tests/test_sens.py -q`
   (runs inside the nightly tier; JSON record kept with the Release).
8. Compile this file's timing table + the S2/blocked list (PERF-02).

## Timing table (M5 Release evidence, Windows dev box 2026-11-22)

| Tier | Command | Result | Wall |
|---|---|---|---|
| PR | `pytest -m "not nightly and not docker"` | 371 passed | ~60 s |
| PR gates | `ruff check`, `ruff format --check`, `mypy` | clean (105/87 files) | ~40 s |
| Nightly | `pytest -m "nightly and not docker"` (14 M4 + SENS-01 + TGV-blocked) | 16/16 green (+1 skip by design) | 1:21 observed (docker job overlapped; clean sum ~52 min) |
| Docker | `pytest -m docker` (SBX-03/04, live daemon) | 2/2 green | ~56 s |
| Linux ref | PR suite in `cfd-ci:local` | 371 passed | 105 s |
| Release-only | GEOM-03 5-seed campaign | blocked S2 (ADR-011) | 1364 h proj. |
| **Release total (excl. GEOM-03)** | | **green** | **~54 min < 8 h** |

## S2 / blocked items (PERF-02)

- GEOM-03 execution: blocked S2 per approved ADR-011 (1364 h vs 8 h).
- TGV leg: BOUND by accepted ADR-012 — `test_tgv_gate` passes
  (err5 = 0.10%, err10 = 0.56%, monotone), fallback label retained
  on all gate reports.
