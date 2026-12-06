# ADR-007 — Remove SYS-INV-06 (tangential hard gate unimplementable)

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20 (M0 build session).
Amends: SPEC-CFD-2.4 S6, S16, S20, Annex E (tangential invariant).
Incorporated in: SPEC-CFD-2.5.
Superseded by: none.

## Context

S6 required reconstructed tangential wall values within 1e-12, with
SYS-OP-03/INV-06 coverage. M0 implementation of Annex E showed no
formulation can serve as a 1e-12 runtime gate on general fields.

## Evidence

- Ghost-identity reconstruction `(c_g + c0) / 2` with `c_g = 2U_b - c0`
  equals `U_b` for every stored field by construction: it detects
  nothing except non-finite values (already SYS-INV-03's job).
- Extrapolation `(3c0 - c1) / 2` against `U_b` false-fires on physical
  curvature (O(h^2) vs the 1e-12 gate, ~10 orders of magnitude).
- Any enforcement establishing the extrapolation identity would
  overwrite interior values post-projection and break discrete
  divergence far beyond its own 1e-6 gate.
- Normal faces are unaffected: projection corrections vanish there
  (zero Neumann gradient), so stored normals stay exact and checkable.

## Decision

Remove SYS-INV-06 from the catalogue and the tangential bullet from the
S6 hard gates. Annex E ghost reconstruction remains operator machinery
for M1 diffusion, convection, and shear, verified once and for all by
SYS-OP-07 on manufactured linear fields. The boundary checker covers
stored normal faces and solid faces only.

## Consequences

- S6, S16, S20, Annex C/D/F/H/I, and Annex E reworded (SPEC-CFD-2.5);
  no remaining gate loosened.
- No solver numerics change; one checker branch removed.
- OP-03 reconstruction pins and OP-07 stay green unchanged.

## Baseline record

- docs/SPEC.md (SPEC-CFD-2.5) SHA-256:
  `6FFE07D6BDA8E471BC51B64035E332B6C898A2B94015100D53F4BA4193FE8954`
- git commit: pending RS (working tree uncommitted).
