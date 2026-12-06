# ADR-002 — Pressure solution strategy (auto/direct/PCG)

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20.
Amends: Pre-2.0 draft baseline (initial issue; inferred, see below).
Incorporated in: SPEC-CFD-2.0 (inferred, see below).
Superseded by: none.

## Context

The pressure Poisson solve needed a frozen strategy: which
solvers are production, how they are selected, and how the
pressure nullspace is handled per component. S20 ("AMG ->
direct+PCG/PyAMG -> POIS-01..05", lines 621-622) records the
outcome: separable direct plus matrix-free PCG as the production
solvers, with PyAMG as an optional cross-check only.
Reconstruction note: no per-ADR summary for ADR-002 survives in
SPEC-CFD-2.6 (Annex C/D/F/H/I summaries, lines 675-686, start at
ADR-003), and no archived SPEC-CFD-2.0 text exists in the staging
checkout, so the Amends/Incorporated mapping is inferred from S4,
Annex A, and S20 as cited below.

## Evidence

- S4.2 (lines 116-120): `method in {auto,direct,pcg}`; auto
  selects direct iff the mask is empty and every axis is
  direct-eligible, else PCG; invalid direct is rejected, never
  rerouted (Dirichlet/mixed axis, any solid, outflow,
  face-varying normal BC).
- S4.3 (lines 121-122): direct is FFT (periodic) and orthonormal
  DCT-II/III (Neumann-Neumann) only; eigenvalues must equal the
  assembled Laplacian (SYS-OP-02/05).
- S4.4 (lines 123-130): PCG is matrix-free 7-point with Jacobi
  preconditioner, Annex A ghost rules, true residual;
  `pressure_rtol=1e-10`, `pressure_max_iter=2000`, both FROZEN
  (production overrides rejected; deviations only when
  `sensitivity_run=true`, labelled non-production); PyAMG
  ([amg] extra only) must agree with PCG to solver tolerance.
- S4.5 (lines 131-138): per-component compatibility via B_c with
  the 1e-10 attributability test and `pressure_rhs_projected`
  logging, else explicit failure; mean(phi)=0 gauge on
  no-Dirichlet components only.
- Annex A (lines 631-640): stencil row, ghost rules, and the
  eigenvalue table (FFT/DCT direct-eligible; Dirichlet-involving
  axes PCG-only).
- Code: `cfd_search/solver/poisson.py` (`PRESSURE_RTOL=1e-10`,
  `PRESSURE_MAX_ITER=2000`, `is_separable`, `SolveInfo` with
  solver+transforms+preconditioner records);
  `cfd_search/solver/transforms.py` (Annex A eigen-decompositions);
  tests `cfd_search/tests/test_poisson.py`,
  `cfd_search/tests/test_op_transforms.py`.

## Decision

Production pressure solution is direct (FFT/DCT-II/III) on
separable problems and matrix-free PCG with Jacobi preconditioning
otherwise, selected by the S4.2 auto rule with explicit rejection
of invalid direct requests. PyAMG is an optional cross-check, not
a production path. Compatibility and gauge follow S4.5 per
connected component.

## Consequences

- POIS-01..05 gate S16 (SPEC.md lines 534-538): enclosed-box
  gauge, incompatible-RHS detection, direct-vs-PCG agreement to
  1e-10, forced-non-convergence step rejection with checkpoint
  intact, per-component Tier B gauge/compat.
- Solver, transforms, and preconditioner are recorded in the run
  manifest (S4.2/S7.2).
- Non-convergence rejects the step (`failed_pressure`) and keeps
  the last valid checkpoint; it never silently degrades.

## Baseline record

- Reconstructed against docs/SPEC.md (SPEC-CFD-2.6); the original
  SPEC-CFD-2.0 baseline text and its SHA-256 are not present in
  the repo (verified 2026-11-22 against full git history: 3 commits
  touch SPEC.md/SPEC.txt and the oldest is already SPEC-CFD-2.5),
  so no historical hash can be recorded here. All SPEC line
  citations above re-verified against the current SPEC.md.
- git commit: pending RS (working tree uncommitted).
