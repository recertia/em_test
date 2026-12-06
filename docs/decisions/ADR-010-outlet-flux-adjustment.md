# ADR-010 — Pre-projection outlet flux adjustment (M4)

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-22 (M4 close-out instruction).
Amends: SPEC-CFD-2.6 S5.2 (step order), S15.3 (outlet paragraph).
Incorporated in: pending SPEC revision. This ADR controls until then.
Superseded by: none.

## Context

S15.3 specifies a convective-outlet update plus a post-correction
uniform shift to zero net boundary flux, and S6 gates normalized
divergence below 1e-6 every step. The S15.3 update does not conserve
flux: each step's predictor carries net outflow of order 1e-4–1e-2,
and the seeded S15.3 perturbation alone carries random-walk net flux
(measured 7e-4 on the small grid).

## Evidence

With the SPEC text implemented literally (S15.3 update, projection
with S4.5 mean subtraction, post-correction shift only), the
projection keeps uniform div = net/V (the mean subtraction makes the
Neumann problem solvable but cannot remove the uniform component),
and the post-correction shift only re-concentrates it at the outlet.
Measured on the small cylinder grid (84x40x8, Tier B/C):

- init div uniform 3.4e-6 (no shift anywhere in the SPEC init path);
- step-1 S6 divergence gate 2.8e-4 (limit 1e-6) → diverged.

Both exceed the frozen gate with no adjustable tolerance in play.
The gate, the S15.3 formula, and the post-correction shift are
unchanged by this ADR.

## Decision

Zero the predictor's net boundary flux with the same uniform outlet
shift immediately before the projection (loop predictor stages and
the perturbed S15.3 init), in addition to the specified
post-correction shift (which then holds trivially). Concretely:

- schemes (explicit-ref predictor, ab2-cn/Helmholtz predictor incl.
  both bootstrap stages): enforce → S15.3 update → IB enforcement →
  outlet flux shift (logged `stage=predictor`) → projection.
- cylinder perturbed init: add perturbation → enforce → outlet flux
  shift (logged `stage=init`, ~3e-5 per face vs 1e-3 RMS noise) →
  project → reset inflow.
- The S15.3 formula, the post-correction shift (`stage=correction`),
  the B_c attribution check, and the 1e-6 div gate are untouched.
- Without outlet faces every added call is a no-op returning 0.0, so
  M0–M3 results are bit-identical.

This is the standard global-mass-conservation enforcement used by
fractional-step codes with convective outflow; the alternative
readings (tolerating uniform div, iterating shift+project, excluding
outlet cells from the gate) all weaken a frozen gate or add more
machinery for the same effect.

## Consequences

- M4 cylinder runs pass the S6 div gate with ~6 orders of margin
  (post-adjustment div at solver tolerance).
- Rejection of this ADR blocks M4 S2: no conforming implementation
  of the literal text can pass SYS-GEOM-02/03/04 div gates.
- Log records gain `stage=predictor|correction|init` on the
  `outlet_flux_shift` stdlib message (not a frozen S7.6 event).

## Baseline record

- Implementation tagged M4-ADR-PENDING at each added call site.
- Pilot/projection evidence: docs/M4-REPORT.md (GEOM-04).
