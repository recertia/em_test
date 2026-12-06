# Build metrics — M4 + backlog session (2026-11-22)

Scope note: code/test deltas are measured against `bb50995` (M3 close);
that diff includes M3's uncommitted work present at session start, so
mixed files are reported separately from files authored in-session.
All suite, gate, and runtime numbers were observed in-session on the
closing tree (`ccde600`, clean, pushed to origin/main).

## 1. Scale of the build

| Metric | Value |
|---|---|
| Files changed vs `bb50995` | 79 (+7571 / −376 lines) |
| New files authored this session | 23 (~3,379 lines) |
| — solver + geometry (`sdf`, `tierc`, `outlet`) | 3 files, 673 lines |
| — benchmarks (`cylinder`, `sensitivity`) | 2 files, 920 lines |
| — tests (`geom_sdf/tierc/cyl/campaign`, `outlet`, `obs`, `repro`, `sens`, `tgv`) | 9 files, 1,075 lines |
| — docs (M4/M5-REPORT, RELEASE, LESSONS, ADR-010/011/012) | 7 files, 638 lines |
| — CI (`Dockerfile.ci`, `ci.yml`) | 2 files, 73 lines |
| Existing files modified (session work) | ~25 (solver, runner, serialize, AI, tests) |

## 2. Verification growth

| Tier | Session start | Session end |
|---|---|---|
| PR (`not nightly and not docker`) | 312 green | **371 green** (+59) |
| Nightly marked | 12 | 17 (+GEOM-02/03/04, SENS-01, TGV) |
| Nightly result | 12 green | **16 green + 1 skip by design** |
| Docker (SBX-03/04) | 2 green | **2 green** |
| Total collected | 326 | **390 (389 green + 1 skip)** |
| `mypy --strict` files | 74 | 88, clean |
| `ruff check` / `ruff format --check` | clean / 4-file drift | clean / 113 files clean |

## 3. Runtime evidence (wall time, Windows dev box unless noted)

| Run | Result |
|---|---|
| PR suite | 371 in ~2 min (105 s in Linux container) |
| Full nightly | 16 + 1 skip in 1:21 (docker job overlapped) |
| GEOM-04 pilot (21 steps, 420x200x8 Tier C) | 1245 s → 0.017 steps/s, dt 0.0097 |
| GEOM-03 projection from pilot | 1364 h vs 8 h budget → not binding |
| GEOM-02 Tier B diagnostic | 6 steps, tau = 0.2702 (labelled) |
| SENS-01 (18 configs) | 18/18, ~31 s final run |
| TGV gate (`test_tgv_gate`, bound) | 3:12, err5 = 0.10%, err10 = 0.56%, monotone |
| TGV 128³ reproduction | bitwise (KE5/KE10 rel_diff 0.0) |
| SBX docker tier | 2/2 in ~1–2 min |

## 4. Findings quality

| Metric | Value |
|---|---|
| SPEC defects found with measurements | 2 (S15.3/div-gate infeasibility; GEOM-03 budget) |
| ADRs authored / decided | 3 / 3 (ADR-010, ADR-011 approved; ADR-012 accepted) |
| Bugs caught by new tests | 6 (trilinear NaN, seam telescoping, init enforce order, SENS fixed-dt, rewind monotone artifact, vacuous REPRO) |
| Bugs caught by review of own tests | 3 (same list: REPRO, SENS, monotone) |
| Self-inflicted incidents / recovered | 2 / 2 (7-file truncation via git; provenance reformat via revert + exclude) |
| Frozen gates weakened | 0 |

## 5. Flow

| Metric | Value |
|---|---|
| Backlog items at start | M4 + 5 (M5, ADR-010/011, TGV, ADR-001/002 read, Linux ref) |
| Backlog items at end | **0** |
| Blockers at start | 3 (TGV leg, M4 sign-off x2) |
| Blockers at end | **0** |
| Commits capturing the work | 2 (`787419f`, `ccde600`, pushed) |
| Background compute runs | 9 (probe, pilots, nightlies, SENS x2, repro, dry-runs, container) |
