# CFD-Search — Status, Findings, Backlog (2026-11-22)

## 1. Current status

| Milestone | State | Evidence |
|---|---|---|
| M0 Core solver | Done | 149/149 tests green |
| M1 Schemes/runner/bench | Done, reconciled | SPEC-CFD-2.6 + ADR-008; suite green |
| Backlog batch (DOC-01, ADR-001–004, extract+generator, registry) | Done | 117-record extract; Ghia registry approved by RS |
| M2 Serialization | Done | 283/283 green; report in `docs/M2-REPORT.md` |
| M3 AI loop | Done | 326/326 green (314 + 12 nightly); `ruff check` + strict mypy clean (74 files); report in `docs/M3-REPORT.md` |
| M4 Solids | Done | Tier B/C + cylinder impl; GEOM-04 pilot 1364 h vs 8 h → GEOM-03 not binding (ADR-011 approved); report in `docs/M4-REPORT.md` |
| M5 Hardening | Done | Sensitivity + Release + container CI; suite 389 green + 1 skip; report in `docs/M5-REPORT.md` |

Reference data: Ghia-1982 centerlines APPROVED (hashed, RS-signed);
Taylor-Green Re=100 computed fallback PROPOSED (unapproved); true-3D
cavity ABSENT with a recorded Release fallback (self-agreement ≤5%).

Validator image `cfd-validator:m3`: base
`sha256:935c3c5b…c9fc03df`, built `sha256:cb9db7d9…09ee780`
(`sandbox/image.lock.json`); SBX-03/04 pass against the live daemon.

Working tree `D:\musetest` is the deliverable; all claims above were
verified on trees hash-diffed to 0 diffs.

M4 verification (2026-11-22, this tree): 361 PR green; nightly 14/14
green (12 pre-existing + GEOM-02/GEOM-04; GEOM-03 skipped by design,
not binding); docker SBX-03/04 green; `ruff check` + `ruff format
--check` (102 files) + strict mypy (83 files) clean.

M5 verification (2026-11-22, this tree): 371 PR green; nightly 16/16
(+1 skip by design); docker SBX-03/04 green; `ruff check` +
`ruff format --check` (112 files) + strict mypy (88 files) clean;
Linux container PR run 371 green; SENS-01 18/18 labelled.

## 2. Notable findings

1. S9 feature formulas (M2): review caught deviations from the pinned
   Tier-A/Q definitions; fixed to the 3-point wall stencil, Q-weighted
   centroids, and `dV^(2/3)` circulation. GEOM-05 passes at ~2.1%.
2. M1 reconciliation (ADR-008/SPEC-2.6): four infeasible gates were
   reconciled by re-scoping (MMS-04 increments, BENCH-01 @Ny=64,
   GEOM-05 3%, BENCH-02 RMS) instead of weakening code.
3. Outlet pressure is M4-only: the M0 solver rules are
   homogeneous-only, so nonzero outlet-pressure mutations reject with
   `outlet_pressure_requires_m4` (fail closed, clear reason).
   (Lifted in M4: in-range nonzero outlet pressure accepted.)
4. Base image tag moved mid-M3; Dockerfile + lock re-pinned to the
   current digest and rebuilt (SBX-04 caught the stale pair).
5. `docker cp` cannot read tmpfs mounts, so SBX-03 asserts over stdout;
   file artefacts are proven by the local cycle test on identical code.
6. Registry: 14 true-3D candidates exhausted (figures-only,
   single-source, or out-of-regime); nothing fabricated. Full record in
   `docs/provenance/PROVENANCE_CAVITY3D.md`.
7. The nightly BENCH-02 failure during M3 was a stale staging registry
   copy; the approval gate blocked pre-solve exactly as designed.
8. M4 SPEC gap (ADR-010, approved): the literal S15.3 text (update +
   post-correction shift only) provably keeps uniform div = net/V and
   fails the S6 gate (step-1 div 2.8e-4 vs 1e-6); M4 adds the standard
   pre-projection outlet flux adjustment (S15.3 formula, post-shift,
   and gate untouched; no-op without outlets).
9. GEOM-04 pilot: 0.017 steps/s on the 420x200x8 Tier C grid →
   1364 h 5-seed projection vs 8 h Release (170x over), so GEOM-03
   is not binding; M4 blocked S2 per approved ADR-011. The
   5-seed Cd/St gate is implemented and preserved Release-only.
10. Perturbation seams: an un-averaged periodic seam breaks S4.5
    telescoping (B_c mismatch); the S15.3 perturbation now averages
    seams, and the S15.3 init enforces faces pre-projection.
11. `ruff format` drift (4 M2 files + new M4 files) eliminated:
    `ruff format --check` is clean on all 102 files.
12. ADR-001/002 sanity review completed 2026-11-22: every SPEC line
    citation re-verified against the current SPEC.md; git history
    confirms no SPEC-2.0 text exists (oldest is 2.5); code references
    (grid/divgrad/laplacian/projection, Poisson strategy, frozen
    tolerances) cross-checked against the implementation. Residual
    observation (not a blocker): the S4.4 PyAMG-agreement clause has
    no automated test (only the direct-vs-PCG POIS-03 gate exists).
13. TGV fallback accepted (ADR-012): verbatim script hash verified,
    independent 128^3 run bitwise identical, solver gate passes at
    0.10%/0.56% monotone — comfortably inside the 3% S13 band.

## 3. Remaining backlog

- None. Backlog empty: ADR-012 accepted (TGV leg binds and passes),
  ADR-001/002 sanity review completed (see finding 12).

## 4. Blockers

- BLOCKER (M5 Release, TGV leg): nothing may gate on the TGV reference
  until the RS ADR lands; without it the TGV leg ships as a labelled
  fallback or stays red.
- No blockers. M5 exit ratified: Release green (389 green + 1 skip
  by design) with GEOM-03 covered by approved ADR-011 and the TGV
  leg bound by approved-and-accepted ADR-012.
- Cavity3D external reference: still unsourceable, but NOT blocking —
  the Release fallback (48³-vs-64³ self-agreement) is defined and
  recorded in `docs/TRUE3D_FALLBACK.md`.
- Docker daemon: reachable from this session; SBX-03/04 run green.
  Other environments need a daemon or `-m 'not docker'`.
