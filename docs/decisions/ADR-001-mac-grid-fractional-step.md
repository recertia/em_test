# ADR-001 — MAC staggered grid and fractional-step baseline

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20.
Amends: Pre-2.0 draft baseline (initial issue; inferred, see below).
Incorporated in: SPEC-CFD-2.0 (inferred, see below).
Superseded by: none.

## Context

The pre-2.0 draft left the spatial discretization open between a
collocated Rhie-Chow arrangement and a staggered MAC arrangement.
SPEC-CFD-2.6 S1.2 (Out: Rhie-Chow, line 32) and S20
("Rhie-Chow/MAC -> removed -> OP-01/02", line 621) record that
Rhie-Chow was removed in favour of MAC. Reconstruction note: no
per-ADR summary for ADR-001 survives in SPEC-CFD-2.6 (Annex
C/D/F/H/I summaries, lines 675-686, start at ADR-003), and no
archived SPEC-CFD-2.0 text exists in the staging checkout, so the
Amends/Incorporated mapping and the "considered then removed"
reading are inferred from S1.2, S3.1, and S20 as cited below.

## Evidence

- S3.1 (SPEC.md lines 54-64) pins the MAC layout: phi/rho/mu/mask
  at cell centres `(Nz,Ny,Nx)`, u/v/w at faces
  `(Nz,Ny,Nx+1)/(Nz,Ny+1,Nx)/(Nz+1,Ny,Nx)`, C-order `(z,y,x)`.
- No stored ghost cells ("ghost" = operator rule only, S3.1 line
  60); 7-point Laplacian on fluid-active cells; 2nd-order central
  differences; staggering controls checkerboarding (lines 60-62).
- Operator identities gated at 1e-11 abs: div(grad)=assembled
  Laplacian, curl(grad)=0, and the adjointness identity
  `<div u,phi>+<u,grad phi>=boundary-face sum` (lines 63-64).
- S1.2 scope (line 28): fractional-step Navier-Stokes; S1.2 Out
  (line 32): Rhie-Chow excluded.
- S2 (lines 41-51): pure-Python, all-float64 project arithmetic,
  optional extras never importable-required by `cfd_search.solver`.
- Code: `cfd_search/solver/grid.py` (`Grid`, `shape_u/v/w`,
  no-ghost-cell model); `cfd_search/solver/divgrad.py` (S3.1
  operators); `cfd_search/solver/laplacian.py` (assembled 7-point
  operator); `cfd_search/solver/projection.py` (fractional-step
  `correction_potential`/`apply_correction`/`project`); tests
  `cfd_search/tests/test_grid.py`,
  `cfd_search/tests/test_op_identities.py`.

## Decision

Discretize on the S3.1 staggered MAC grid with fractional-step
projection. Rhie-Chow collocated discretization is removed from
scope. The S3.1 operator identities hold to 1e-11 absolute on
every supported grid (SYS-OP-01/02).

## Consequences

- OP-01 (div-grad/curl-grad/adjointness) and OP-02 (direct vs
  assembled Laplacian) gate S16 at 1e-11 (SPEC.md lines 529-530).
- Checkerboarding is controlled by staggering, not by added
  stabilization; no Rhie-Chow interpolation exists anywhere.
- Stored-field shapes and `(k,j,i)` indexing are frozen for all
  downstream operators, solvers, and serialization.

## Baseline record

- Reconstructed against docs/SPEC.md (SPEC-CFD-2.6); the original
  SPEC-CFD-2.0 baseline text and its SHA-256 are not present in
  the repo (verified 2026-11-22 against full git history: 3 commits
  touch SPEC.md/SPEC.txt and the oldest is already SPEC-CFD-2.5),
  so no historical hash can be recorded here. All SPEC line
  citations above re-verified against the current SPEC.md.
- git commit: pending RS (working tree uncommitted).
