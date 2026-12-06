# DOC-01 — Canonical vs annexes vs extract: no normative divergence

Date: 2026-11-21. Checked against docs/SPEC.md (SPEC-CFD-2.6).

## Method

1. `scripts/generate_derivatives.py --check` (pinned by
   `cfd_search/tests/test_docs.py`): SPEC.txt byte-identical to
   docs/SPEC.md; `docs/testing/SYSTEM_TEST_PLAN.extract.json`
   regenerated from the same bytes (source_sha256 recorded in-file).
2. Annex ADR summaries vs canonical sections (manual review this date).
3. Extract record spot-checks (automated in test_docs.py).

## Verdict

No normative divergence. Details:

- ADR-008 summary (Annex, line 685) matches the S13/S14/S15.1/S15.2
  edits: MMS-04 increments, BENCH-01 Ny=64, GEOM-05 3e-2, BENCH-02
  RMS. All four reconciled values present verbatim in the extract.
- ADR-006 summary matches S5.3 (face inner product, OP-06); ADR-007
  summary matches S6 (no tangential hard gate).
- ADR-001..004 standalone records: scopes and code pins verified;
  001/002 split, version mapping, historical hashes, and the ADR-004
  gap list are honestly marked inferred in-record (no archived
  SPEC-2.0/2.1/2.2 texts in checkout). RS sanity-read recommended.
- TGV/cavity3d drafts are not in the extract's scope (registry data,
  not SPEC text); the registry loader validates shape per file.
