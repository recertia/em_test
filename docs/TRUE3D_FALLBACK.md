# S15.2 true-3D reference: blocked, Release fallback defined

Status (2026-11-21): no triple-verifiable (station,value) profile source
exists for the S15.2 true-3D case (unit cube, all no-slip, lid u=1,
Re=1000, 48^3). Fourteen candidates exhausted (full record:
`docs/provenance/PROVENANCE_CAVITY3D.md`): Ku/Hirsh/Taylor, Wong&Baker,
Cortes&Miller, Sheu&Tsai, Babu&Korpela, Chiang/Hwang/Sheu,
Perumal&Dass, Shu/Wang/Chew are figures-only; Albensoeder&Kuhlmann
tables cover 2D validation/extrema/stability only; Lo et al. Table II
is single-source u-only; Kefayati reproduces digitized 3-digit values;
Feldman and Guermond&Minev are out-of-regime. Nothing fabricated,
nothing registered (registry entry stays absent, not proposed).

Release fallback (SPEC S12 labelled fallback, RS-directed 2026-11-21):
gate the S15.2 true-3D run on 48^3-vs-64^3 self-agreement (same profile
metric as BENCH-02, <=5%) instead of an external reference, and report
Albensoeder&Kuhlmann extrema as non-gating sanity values. No registry
or SPEC change is needed for this: S12 already permits labelled
fallbacks, and the fallback label travels with the Release report.
