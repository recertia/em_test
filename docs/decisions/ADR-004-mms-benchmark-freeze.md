# ADR-004 — MMS eigenvalue fix and benchmark sheet freeze

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20.
Amends: SPEC-CFD-2.1 S14/Annex B, S15.1, S15.3 (MMS, benchmarks).
Incorporated in: SPEC-CFD-2.2.
Superseded by: none.

## Context

The MMS definitions carried a wrong eigenvalue/decay and the
benchmark sheets were not frozen, blocking M0 entry (M0 entry:
separate RS instruction, S11 line 423). ADR-004 fixed MMS and
froze the Poiseuille/cylinder sheets plus remaining pre-M0 gaps
per the Annex D summary (SPEC.md lines 677-678): "MMS -3 fix,
Poiseuille/cylinder freezing, pre-M0 gaps". Reconstruction note:
the pre-M0 gap list itself is unsourced — no enumeration
survives in SPEC-CFD-2.6 — so only the MMS and sheet items below
are evidenced; the gap-list closure is recorded as inferred.

## Evidence

- MMS -3 fix: S14/Annex B (lines 472-484) pins B1
  u0=(sin x cos y cos z, -cos x sin y cos z, 0) with eigenvalue
  -3, exact u=exp(-3 nu t)u0, nu=0.1, measured at t=1; S20
  (line 626) records "MMS eigenvalue -> -3, exp(-3 nu t) ->
  MMS-01". Code: `cfd_search/benchmarks/mms.py` (`NU_MMS=0.1`,
  line 10; `exp(-3.0*NU_MMS*t)` decay, lines 24 and 37;
  `b1_scalar_mode` analytic Laplacian `-3.0*phi`, lines 45-49;
  `b2_velocity_faces` docstring cites the "ADR-004 fix",
  line 55). S14 also pins the sympy-regeneration rule
  (derivatives/eigenvalues/sources to 1e-12, continuous residual
  <1e-10 at 100 PCG64(12345) points, lines 472-474).
- Poiseuille freezing: S15.1 (lines 487-492) pins the exact
  sheet (x[0,1]/z[0,1] periodic Nx=Nz=8, y[-1,1] walls, H=1,
  Umax=1, Re_H=100, G=0.02, Ny=16/32/64, steady 1e-8 x100).
  Code: `cfd_search/benchmarks/poiseuille.py`
  `analytic_faces` (`umax=1.0, h=1.0` defaults, lines 12-17);
  gate test `cfd_search/tests/test_bench_poiseuille.py`.
  (Gate grid later moved Ny=32->64 by ADR-008; the sheet
  geometry itself is unchanged.)
- Cylinder freezing: S15.3 (lines 501-526) pins the exact Tier C
  sheet (D=1, axis || z, x[-5,16]/y[-5,5]/Lz=1 faces, Re_D=100,
  t_end=160, D/20 base grid + D/28 sensitivity, PCG64 seeds
  {0..4} perturbation, convective outlet update, SDF surface
  reconstruction, Cd/St bands in S13 lines 466-467). No M4
  cylinder code exists yet (`cfd_search/benchmarks/` has no
  cylinder module): sheet frozen, implementation pending.
- Pre-M0 gaps: closure recorded only via the Annex D summary
  phrase "pre-M0 gaps" (line 678) and M0's gated entry/exit
  (S11 lines 423-425); itemized list unsourced (see Context).

## Decision

Correct the MMS B1 eigenvalue to -3 with `exp(-3 nu t)` decay
and freeze the Poiseuille (S15.1) and cylinder (S15.3) benchmark
sheets with the S14 regeneration rules, closing the remaining
pre-M0 gaps so M0 could start.

## Consequences

- MMS-01..04 run on spatial grids 8^3/16^3/32^3 with the S13
  order gates (finest pair >=1.8 spatial; >=1.7 ab2-cn,
  >=0.9 explicit-ref temporal; SPEC.md lines 462, 475-478).
- BENCH-01..06 and GEOM-03/04 gate S16 against the frozen
  sheets (SPEC.md lines 543-544, 573-575).
- No gate loosened: ADR-001..007 loosened no gate (SPEC.md
  line 686).

## Baseline record

- Reconstructed against docs/SPEC.md (SPEC-CFD-2.6); the original
  SPEC-CFD-2.2 baseline text and its SHA-256 are not present in
  the staging checkout (no archived SPEC versions; git unavailable
  to this worker), so no historical hash can be recorded here.
- git commit: pending RS (working tree uncommitted).
