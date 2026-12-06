# ADR-012 — Taylor-Green Re=100 computed fallback (ACCEPTED)

Status: Approved (ACCEPT).
Approved by: Robert Schmidt (RS), 2026-11-22 (backlog completion
instruction; implements this ADR's ACCEPT recommendation).
Amends: SPEC-CFD-2.6 S11 (M1 exit), S12 (registry), S15.1 (TGV leg).
Incorporated in: pending SPEC revision. This ADR controls until then.
Superseded by: none.
Depends on: ADR-009 (whose TGV item stands until this ADR lands).

## Context

S12 requires a hashed, approved registry entry before any gated
external comparison; unsourceable references become S15 labelled
fallbacks. The TAYLOR_GREEN_RE100_REFERENCE entry is a computed
fallback (dealiased pseudo-spectral DNS, 128^3, RK4 dt=0.02) with
`approval_status: proposed` — no published Re=100 KE source was
found (see `benchmarks/references/PROVENANCE_TGV.md` S1). Nothing
may gate on it until this ADR lands.

## Evidence

- Registry file `benchmarks/references/tgv_re100_ke.csv` (101 rows,
  t = 0..10): hash-verified on load; E(0) = 0.125 to 1 ULP;
  monotone decay; dissipation positive; dE/dt vs eps closes to
  2e-4 (0.1-sampling truncation).
- Provenance verification trio (PROVENANCE_TGV.md S2-S5): 128-vs-96
  agreement 3e-9/7e-9 at t=5/10, skew-symmetric cross-check
  bitwise, dt-halving 1e-10, energy budget, spectrum tail.
- Independent reproduction (M5, this session): generator extracted
  from PROVENANCE_TGV.md S6 byte-verbatim (SHA-256 matches the
  recorded `08944DD9…334D7E`); fresh 128^3 run reproduces KE(5)
  and KE(10) bitwise (rel_diff 0.0) and all 101 rows to 5e-16
  (interp rounding only).
- Solver dry-run vs fallback (diagnostic, ungated, tmp-approved
  registry copy): TGV-64 passes err5 = 0.10%, err10 = 0.56%,
  monotone on the accepted trajectory — inside the 3% S13 band
  with wide margin. (Naive sample comparison flags a +19%
  artifact at a CFL-halving rewind; the gate measures the
  accepted trajectory — see M5-REPORT.)

Recommendation: ACCEPT — the fallback is exactly reproducible,
spectrally converged 6 orders inside the gate band, and the solver
passes it decisively. The fallback label still travels with every
gate report (never called external validation).

## Decision (requested)

- ACCEPT: flip the registry entry to `approved` (approver RS, date);
  the S13 TGV gate (64^3 KE within 3% at t=5,10 + monotone decay)
  becomes binding via the committed `test_tgv_gate` (nightly); the
  fallback label travels with every gate report (never called
  external validation).
- REJECT: the entry stays `proposed`; the TGV leg remains a labelled
  fallback and the gate test keeps asserting the blocked state.

## Consequences

- TBD by the decision above. No tolerance is changed either way.

## Baseline record

- Registry entry `TAYLOR_GREEN_RE100_REFERENCE`, file SHA-256
  `68244159…3740FEF6C` (see `benchmarks/references/registry.json`).
