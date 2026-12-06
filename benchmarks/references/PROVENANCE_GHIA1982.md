# Provenance: GHIA1982_RE1000_CENTERLINES

Dataset: `ghia1982_re1000_centerlines.csv` (34 rows: 17 u + 17 v).
Benchmark: BENCH-02 (quasi-2D cavity, S15.2).

## Primary source

Ghia, Ghia & Shin (1982), "High-Re solutions for incompressible flow
using the Navier-Stokes equations and a multigrid method",
J. Comput. Phys. 48:387-411. DOI 10.1016/0021-9991(82)90058-4.
Tables I (u along x=0.5) and II (v along y=0.5), Re=1000, 129x129 grid.

Retrieved 2026-11-20 from
https://fluid.mech.kogakuin.ac.jp/~minnie/for_students/propdrag/Ghia_Ghia_Shin_1982.pdf
(25 pages; paper not redistributed; hash below).

## Transcription procedure

1. PDF text extracted with pypdf (25 pages, Tables I/II located).
2. Re=1000 columns read row by row against the printed station lists.
3. OCR glitches resolved by pattern (leading "-" rendered as a/A/4/XJ,
   "1" as I/l, stray spaces inside numbers removed). Every glitched
   token cross-checked against independent transcriptions (below).
4. Stations recorded as printed (4 decimals). Notes:
   - Table I prints grid point "31" beside y=0.2813; arithmetic
     ((pt-1)/128) and both independent sources confirm y=0.2813
     (pt 37), which is what is recorded. Point numbers are not shipped.
   - Table II's extracted header reads "u-Velocity" (OCR); position
     (Table II) and values identify it as the v table.

## Cross-verification (all digit-for-digit unless noted)

- latticebmjax `testcase_data/ghia_re1000.csv` (master, fetched
  2026-11-20 from github.com/veracfernanda/latticebmjax; PyPI wheel
  latticebmjax-1.0.1 hash recorded in registry.json): 34/34 agree.
- Novasolver lid-driven-cavity page (fetched 2026-11-20,
  novasolver.jp/en/vv/analytical/lid-driven-cavity.html): 17/17 u agree.
- Thesis table "Literature" column, Re=1000 (1library excerpt): 4/4
  spot values agree (0.65928, 0.57492, 0.51117, 0.46604).
- IncompressibleNavierStokes.jl docs Re1000 array: 2/2 spot values
  agree (-0.18109, -0.20196, bottom-up order).
- Extrema sanity: u_min -0.38289 at y=0.1719; v_min -0.51550 at
  x=0.9063; v_max 0.37095 at x=0.1563 (all confirmed by >=2 sources).

## Licence note

Reference numbers are published facts; only transcribed values are
shipped. No paper content is redistributed. Third-party pages/files
above were used for verification only and are not vendored.

## Artifact hashes (SHA-256)

- Paper PDF (1333628 bytes):
  `1D76E4636D24D0FAD41C7BDB5ED383E9B224B0BFE3AA0317CE7DFC50619F2D93`
- latticebmjax master `testcase_data/ghia_re1000.csv` bytes (1037 bytes):
  `3BB8056C451C1FCB5ED30326AD166B350460C3B7E18D66A7EBAA1606CC21C6DB`
- latticebmjax-1.0.1 wheel, PyPI (`pip hash`):
  `bdfee0ea95daa411845d9d37a2ca281bf894121a9b72d7a83a78c6e2969774a0`
- This registry CSV (`ghia1982_re1000_centerlines.csv`):
  `7CB7527A76B572442C5B74751CC8A8118DBBA45B549B18C9D2E63203740345DB`

## Approval

Status: approved by Robert Schmidt (RS), 2026-11-21.
