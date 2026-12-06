# M2 Serialization — completion report (2026-11-22)

Scope: S7 (HDF5 snapshots, checkpoints/restart, JSONL log, manifest +
baseline writer, feature reports, STL export), S8 repo image
(`sandbox/Dockerfile` + `sandbox/image.lock.json`), S9 feature-formula
compliance, S15.2 true-3D fallback record.

## Artefacts

- `cfd_search/serialize/`: `jschema`, `canonical`, `hdf5`, `checkpoint`,
  `manifest`, `jsonlog`, `driver`, `features`, `stl`; runner hooks
  (`event_sink`, `snapshot_writer`, `checkpoint_writer`,
  `feature_writer`); CLI `--restart` / `export-stl`.
- `sandbox/Dockerfile` + `sandbox/image.lock.json`: base
  `python:3.12-slim-bookworm` pinned at
  `sha256:0f086103…abc61c4`; built-image digest left for the M3 build.
- `docs/TRUE3D_FALLBACK.md` + `docs/provenance/PROVENANCE_CAVITY3D.md`:
  true-3D external reference blocked after 14 exhausted candidates;
  Release gates on 48^3-vs-64^3 self-agreement (<=5%).
- S9 compliance: Tier-A 3-point wall shear
  `(-8*w + 9*c0 - c1)/(3*h)`, Q-weighted vortex centroids,
  circulation `sum|w|*dV^(2/3)` (fixes an S9 deviation found in review).

## Verification

- Full suite 283/283 green on a tree byte-identical to `D:\musetest`
  (hash-diffed, 0 diffs): 272 non-nightly + 11 nightly.
- D: in-situ run: 272/272 non-nightly green.
- Nightly evidence: GEOM-05 passes at ~2.1% (S9 stencil, reconciled 3%
  gate); BENCH-02 RMS gate passes vs the RS-approved Ghia registry
  (24:46 run); MMS-01/MMS-04, BENCH-05/06, PERF-03 pilots green.
- Gates: `ruff check` clean, `mypy --strict` clean (65 files).
  `ruff format` lists 4 pre-existing M2 style diffs (not a gate).

## Assumptions and residual risks

- Built-image digest and fixed validator entrypoint are M3's (SBX-03).
- TGV computed-fallback registry entry stays `proposed` until an RS ADR;
  nothing gates on it. ADR-009's Ghia item is superseded by the approved
  entry per its own terms; its TGV/cavity items stand.
- No CI; all evidence from the Windows dev box (Linux reference pending).
- M3 starts only on separate RS instruction (entry condition met:
  base digest recorded).
