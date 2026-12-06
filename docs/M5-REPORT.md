# M5 Hardening — completion report (2026-11-22)

Scope: sensitivity suite, full Release run, container CI (S10, S16
non-functional). Exit: Release green or ADR-approved blocked items.

## Artefacts

- `cfd_search/benchmarks/sensitivity.py` + `test_sens.py` (SENS-01):
  CFL x rtol x scheme sweep on forced-PCG MMS32-B1, JSON labelled
  sensitivity/non-production.
- Pressure rtol/max_iter plumbing (config → StepContext → PCG);
  frozen defaults unchanged for production.
- `test_repro.py` (REPRO-01): CLI subprocess x2 bitwise-to-1e-12.
- `test_obs.py` (OBS-01/02): envelope fields, frozen-event subset,
  lineage hash chain; `FROZEN_EVENTS` + `envelope()` in
  `cfd_search/serialize/jsonlog.py`; run binding for control
  (`BoundaryControl(run_id=...)`) and queue (`bind_run`).
- `test_perf01_estimate_formula` (PERF-01): 240 B/cell + refusals.
- `sandbox/Dockerfile.ci` + `.github/workflows/ci.yml` (gates,
  docker, linux-ref, nightly jobs).
- `docs/RELEASE.md`: tier commands, Release steps, timing table, S2
  list (PERF-02).
- TGV decision ADR (proposed) + gate test (presence depends on the
  RS decision; see below).

## Verification

- Full suite: 371 PR green (361 M4 + 10 M5: OBS x6, REPRO, PERF-01,
  rtol validation + plumbing); nightly 16/16 (14 M4 + SENS-01 + TGV
  gate, bound by accepted ADR-012); docker SBX-03/04 green;
  `ruff check` + `ruff format --check` + strict `mypy` clean.
- SENS-01: 18/18 completed, all labelled sensitivity/non-production.
  ab2-cn rel_l2 grows 2.83e-3 → 3.25e-3 over CFL 0.3 → 0.7 (real
  temporal sensitivity); rtol leg flat in rel_l2 (tolerance below
  truncation) with wall cost scaling (loose→strict); explicit-ref
  pinned at 18 steps by the 0.9·dt_diffusion cap at all SPEC CFLs.
- Linux reference (PR tier): 371 passed in `cfd-ci:local`
  (Linux x86-64, pinned deps) — first non-Windows evidence.
- TGV fallback: E(0) exact, monotone, budget closes; independent
  128^3 reproduction bitwise (KE5/KE10 rel_diff 0.0, rows to 5e-16);
  solver dry-run err5 = 0.10%, err10 = 0.56%, monotone — passes the
  S13 band decisively (ADR-012 accepted; binding gate green).

## Decisions and findings

- OBS envelope is opt-in bound (`run_id=None` keeps M3 raw records):
  existing AI/mutation contracts byte-identical, production sinks
  get S7.6 envelopes. `FROZEN_EVENTS` pins the 30 S7.6 names plus
  additive `log`/`mutation_lineage`.
- The TGV monotone gate must be measured on the accepted trajectory
  (halving restores rewind time; a naive sample comparison flags a
  +19% artifact at the rewind point).
- PROVENANCE_TGV.md was briefly reformatted by whole-tree
  `ruff format`, breaking its S6 script hash; reverted, hash
  re-verified exact, and the file is now format-excluded with a
  comment (evidence must stay byte-stable).

## Assumptions and residual risks

- No GitHub Actions runner here: the CI workflow is authored but
  only its container leg is executed locally (Linux suite green);
  the ubuntu jobs run on first push.
- Release timing table: see `docs/RELEASE.md` (PERF-02).
