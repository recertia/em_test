# ADR-006 — Skew-symmetry inner product corrected to face product

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20 (M0 build session).
Amends: SPEC-CFD-2.3 S5.3, S13 (convection skew-symmetry gate).
Incorporated in: SPEC-CFD-2.4.
Superseded by: none.

## Context

S5.3 (unchanged since 2.1) required `<u,C(u)> = 0` to 1e-11 "in the
cell-centred inner product of S6.1" on periodic divergence-free fields
(SYS-OP-06). M0 test-first implementation of the specified
momentum-conserving MAC operator failed this gate with an O(1) defect.

## Evidence

- Face inner product (full cell volume per face, half weight on domain
  boundary planes, the S3.1 adjointness product): skew 5e-16
  (roundoff). The operator is correct.
- Cell-centred product (S6.1 averaging of u and C(u)): skew 0.60
  (8^3) and 0.09 (non-cubic 6x10x12); h-independent at N=8/16/32
  (1.17, -0.89, -0.25 with O(1) fields).
- Structural cause: centre-averaging A replaces the summation-by-parts
  identity with (A^T A)-weighted skew-symmetry, which no local
  face-flux operator satisfies; satisfying it would need dense
  inverse-mass-weighted fluxes. Energy conservation therefore lives in
  the face inner product, where the conservative form holds exactly.
- S6.1 cell-centred velocity and KE definitions are unaffected; they
  serve invariants and features, not this gate.

## Decision

SYS-OP-06 is verified in the face inner product with half weight on
domain boundary planes. Gate value unchanged: absolute error <= 1e-11.

## Consequences

- S5.3 and S13 reworded (SPEC-CFD-2.4); no tolerance, scheme, or
  benchmark change.
- No solver code change: the M0 convection operator already satisfies
  the corrected gate (verified 5e-16).
- OP-06 test repointed at `divgrad.inner_product_faces`.

## Baseline record

- docs/SPEC.md (SPEC-CFD-2.4) SHA-256:
  `68C26EA29B6BA64F2363664AAD8B46CAC7B9FF69789917D98D3D2980BA9A2918`
- git commit: pending RS (working tree uncommitted).
