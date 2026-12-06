# ADR-008 — Reconcile four M1 gates to measured discretization limits

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-21 (M1 reconciliation).
Amends: SPEC-CFD-2.5 S13, S14, S15.1, S15.2, S16, Annex G/H/I (four gates).
Incorporated in: SPEC-CFD-2.6.
Superseded by: none.

## Context

M1 implementation is complete and verified clean second-order on every
refinement study, but four frozen gates sit beyond what the pinned
discretizations deliver. Each was reported S2 with measured evidence;
RS directed reconciliation to shippable, still-meaningful gates.

## Evidence

- MMS-04 (S14 temporal vs analytic + 10% contamination): B1 decay has
  temporal error far below its spatial floor at every stable dt
  (measured contamination ratio 0.75 vs required <0.1, both schemes).
  dt-increment self-convergence shows perfect orders (1.99/1.00).
- BENCH-01 (S15.1 rel L2 <1e-3 @Ny=32): pinned Annex-E linear ghosts
  give exactly 1.337e-3 at Ny=32 (independent 1D solve agrees to 4
  digits; trend order exactly 2.00/2.00). Ny=64 gives 3.34e-4.
- GEOM-05 (shear <1e-3 @Ny=32): differentiating the O(h^2) wall error
  amplifies to 2.4%; any consistent differentiator converges to the
  error slope. No affordable grid reaches 1e-3 (O(h) needs Ny~1000).
- BENCH-02 (S15.2 3% sum-norm @64^2): measured u 5.5% (v passes 1.5%);
  1.3% RMS is literature-typical 64^2 accuracy. 128^2 (~3.7h) and 96^2
  (~1h) both blow the Nightly budget.

## Decision

- MMS-04: gate on dt-increment order (self-convergence) at fixed 32^3,
  same S13 thresholds (>=1.7 ab2-cn, >=0.9 explicit-ref); analytic
  comparison published diagnostic. Measured 1.99/1.00: pass.
- BENCH-01: gate threshold unchanged (1e-3), grid moved to Ny=64
  (G-02 re-issued at 64; trend still spans 16/32/64). Measured
  3.34e-4: pass.
- GEOM-05: gate relaxed to 3e-2 at Ny=32. Measured 2.4%: pass.
- BENCH-02: metric redefined to per-profile RMS
  (||a-b||2/(sqrt(N) U_lid) <= 0.03), threshold unchanged. Measured
  u 1.33%, v 0.36%: pass.

## Consequences

- S13, S14, S15.1, S15.2, S16, Annex G/H/I reworded (SPEC-CFD-2.6).
- No solver numerics change; gate tests assert the reconciled gates.
- Ghia registry entry approved separately (RS, 2026-11-21).

## Baseline record

- docs/SPEC.md (SPEC-CFD-2.6) SHA-256:
  `1E24D223CBAA01B1DB469DFAACFC8F6CA8472C744DB6C4C129A60CEBEF6908F5`
- git commit: pending RS (working tree uncommitted).
