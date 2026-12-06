# ADR-009 — Labelled fallback for unsourceable registry benchmarks

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-21 (instruction: resolve the remaining M1 BENCH-REGISTRY block).
Amends: SPEC-CFD-2.5 S11 (M1 exit), S12 (registry), S15, S16 (BENCH-02/05/06).
Incorporated in: pending next SPEC revision. This ADR controls until then.
Superseded by: none.
Depends on: ADR-008 (Poiseuille gate). SYS-BENCH-01 is the Poiseuille gate under ADR-008.

## Context

S12 requires a hashed, approved registry before any gated external
comparison. Required IDs:

- GHIA1982_RE1000_CENTERLINES
- TAYLOR_GREEN_RE100_REFERENCE
- CAVITY3D_RE1000_CENTERLINES

S12 also says: missing/unapproved/mismatch blocks the test pre-solve;
never regenerate references inside a gated test; unsourceable -> S15
labelled fallback, never called external validation. S11 M1 entry is
"registry entries approved or fallback declared". Risks (S11) name
"external reference availability (labelled fallbacks only)".

As of 2026-11-21 none of the three IDs has an approved hashed file.

## Evidence

- TAYLOR_GREEN_RE100_REFERENCE: the SPEC asks for KE within 3% of an
  approved reference at t=5 and t=10, Re=100, periodic [0,2pi]^3.
  Published TGV references with a retrieval ID are at Re=1600 (van Rees,
  DeBonis, and successors). No canonical Re=100 history with a retrieval
  ID was found. Unsourceable.
- CAVITY3D_RE1000_CENTERLINES: no single canonical 48^3 Re=1000
  centerline dataset with a standard retrieval ID. Unsourceable.
- GHIA1982_RE1000_CENTERLINES: Ghia, Ghia, Shin, J. Comput. Phys. 48
  (1982) 387-411 exists. The numerical tables are facts of that paper.
  No approved hashed file with a recorded retrieval and provenance is
  in this repository. Transcribing a gist or a third-party copy and
  calling it the registry is the defect S12 forbids (regenerated /
  unprovenanced reference inside a gated path). Not done.

## Decision

1. The three IDs are registered as unsourceable labelled fallbacks.
   No reference file is created. No number is published as a gate.
2. SYS-BENCH-02 (Taylor-Green KE vs registry), BENCH-05 (Ghia metric),
   and BENCH-06 (registry validity as external validation) are
   reclassified as labelled S15 fallbacks, severity S2. They are not
   external validation and are not marked green.
3. SYS-BENCH-02 is removed from the M1 exit blocker list. M1 exit is:
   SYS-MMS-01, SYS-MMS-04, SYS-BENCH-01 (Poiseuille under ADR-008),
   SYS-PERF-03 report.
4. BENCH-02/05/06 stay blocked until a later ADR or an approved hashed
   registry entry restores them as hard gates. A restore requires the
   S12 fields: dataset_id, benchmark, quantity, source citation,
   retrieval id, file paths, SHA-256 per file, provenance,
   transcription procedure, approval, approver, date.
5. No tolerance is changed. The 3% / 5% numbers in S15 are untouched;
   they simply have no approved reference to be applied against.

## Consequences

- M1 can exit on what is actually verified (MMS, Poiseuille under
  ADR-008, PERF-03). BENCH-REGISTRY remains a recorded S2 labelled
  fallback, not a pass.
- No solver numerics change.
- A future approved registry entry supersedes the corresponding
  fallback without reopening this ADR's other items.

## Baseline record

- docs/SPEC.md (SPEC-CFD-2.5) git blob:
  `2e98c901a1b439f1dd547a1ca1948d509d3553ff`
- git commit of this ADR: see the commit that adds this file.
