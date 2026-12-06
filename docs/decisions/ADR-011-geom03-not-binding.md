# ADR-011 — GEOM-03 not binding: cylinder campaign over Release budget

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-22 (M4 close-out instruction).
Amends: SPEC-CFD-2.6 S11 (M4 exit), S15.3 (cylinder campaign).
Incorporated in: pending SPEC revision. This ADR controls until then.
Superseded by: none.
Depends on: ADR-010 (flux adjustment; the pilot ran with it).

## Context

S15.3 requires the GEOM-04 pilot FIRST with its 5-seed projection,
and rules that a projection over the Release budget blocks M4 S2
pending ADR, with the pilot never loosening gate, grid, or window.
The M4 exit is the pilot report plus GEOM-03 only if binding.

## Evidence

GEOM-04 pilot (full S15.3 grid 420x200x8, Tier C, ab2-cn, production
per-step cost incl. force sampling): 21 steps in 1245.4 s
(0.017 steps/s, median dt 0.00966) → ~16,564 steps/seed →
273 h/seed → 5-seed campaign 1364 h vs the 8 h Release budget
(170x over). A scratch probe agreed (0.013 steps/s). Even under
optimistic assumptions (CFL-full dt, doubled rate) the campaign
costs ~340 h (43x over). Full record: docs/M4-REPORT.md.

## Decision (requested)

1. GEOM-03 is declared NOT binding. M4 exits on the GEOM-04 pilot
   report plus the implemented Tier B/C machinery and diagnostics.
2. The cylinder Cd/St gate stays specified and implemented
   (`test_geom03_five_seed_cd_st`, Release-only via `CFDRUN_GEOM03=1`);
   it is not marked green and no tolerance or grid is changed.
3. M4 is recorded blocked S2 on GEOM-03 execution (this ADR), not on
   Tier B/C implementation, which is complete and verified short of
   the binding gate.
4. A future solver-acceleration ADR (preconditioning, compiled inner
   loops, or re-scoped campaign) may restore GEOM-03 as binding; the
   pilot must then be re-run, never scaled from these numbers.

## Consequences

- No solver numerics change; no gate/grid/window loosening.
- Tier C force accuracy (the SPEC's top M4 risk) stays unverified by
  the binding gate until the campaign can execute in budget.
- M5 entry (M4 pass) is unaffected for non-cylinder hardening; the
  Release suite carries GEOM-03 as a blocked S2 item.

## Baseline record

- Pilot evidence: docs/M4-REPORT.md (GEOM-04 section).
- git commit of this ADR: see the commit that adds this file.
