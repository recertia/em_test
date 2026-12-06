# Provenance: CAVITY3D_RE1000_CENTERLINES (DRAFT — NO DATA REGISTERED)

Dataset: true-3D lid-driven cubic cavity, unit cube, all no-slip walls,
lid (y=1) u=1, Re=1000. Target grid 48^3 (S15.2); metric: per-profile
RMS `||a-b||2/(sqrt(N) U_lid) <= 0.05`, same as BENCH-02 (S13, ADR-008).

Status: **BLOCKED — no triple-verifiable source exists.** No profile
numbers are registered by this draft. The sibling `registry_snippet.json`
carries `approval_status: "blocked"` with an empty file list, and the
sibling CSV is a zero-data-row placeholder. Per S12/S15, the true-3D
gate needs an RS-approved labelled fallback until a source is found.

Sourcing bar (task): every transcribed number triple-verified
digit-for-digit across >=3 independent sources, with URLs, retrieval
dates, and byte/hash facts. That bar is met by NO candidate below:
published 3D cavity profiles live in figures, not tables, and the few
profile tables found are single-source author data or digitizations.

Search performed 2026-11-21 (web index + one direct PDF retrieval).

## Candidates investigated

### 1. Ku, Hirsh & Taylor (1987) — figures only
H. C. Ku, R. S. Hirsh, T. D. Taylor, "A pseudospectral method for
solution of the three-dimensional incompressible Navier-Stokes
equations", J. Comput. Phys. 70:439-462 (1987).
Re=100/400/1000 profiles "given in Figs. 6, 9, and 12" (paper text).
Independent confirmation that no tables exist: Albensoeder &
Kuhlmann (J. Fluid Mech. 569:465, 2006) compare against Ku data
"extracted from their figures". NOT registrable (no published digits).

### 2. Wong & Baker (2002) — figures only
K. L. Wong, A. J. Baker, "A 3D incompressible Navier-Stokes
velocity-vorticity weak form finite element algorithm", Int. J. Numer.
Methods Fluids 38:99-123 (2002). DOI 10.1002/fld.204.
All literature comparisons found are figure overlays (no profile
tables located). Lo et al. (2005, Table I) cite Wong & Baker minima
second-hand (Re=1000: z=0.125, u=-0.2792) — presumably read from
their figures, not a published table. NOT registrable.

### 3. Cortes & Miller (1994) — figures only
A. B. Cortes, J. D. Miller, "Numerical experiments with the lid
driven cavity flow problem", Comput. Fluids 23(8):1005-1027 (1994).
DOI 10.1016/0045-7930(94)90002-7. Mostly 2D; 3D comparison in
figures ("In Fig. 3, the velocity profile v(x,0,0) ... is shown",
ScienceDirect excerpt). NOT registrable.

### 4. Chiang / Hwang / Sheu (1998) — figures only
T. P. Chiang, W. H. Sheu, R. R. Hwang, "Effect of Reynolds number on
the eddy structure in a lid-driven cavity", Int. J. Numer. Methods
Fluids 26:557-579 (1998). Transition/topology study; profiles in
figures. No tables found. NOT registrable.

### 5. Sheu & Tsai (2002) — figures only (retrieved, inspected)
T. W. H. Sheu, S. F. Tsai, "Flow topology in a steady
three-dimensional lid-driven cavity", Comput. Fluids 31:911-934
(2002). Retrieved 2026-11-21 from
http://homepage.ntu.edu.tw/~twhsheu/member/paper/77-2002.pdf
(808322 bytes, SHA-256
`7B68615A969BEB87BD07EEC870C7A2F76A75B2EB7FCA409AD710B2FD30C4252A`;
paper not redistributed; download deleted after inspection). Body
text uses custom-encoded subset fonts (stdlib extraction
inconclusive), but the paper's comparison with Babu & Korpela and
Kato et al. is "Fig. 3, which plots velocity profiles" (index
excerpt) — a topology paper with figure-only profiles. NOT
registrable.

### 6. Babu & Korpela (1994) — figures only (secondary evidence)
V. Babu, S. A. Korpela, "Numerical solution of the incompressible
three-dimensional Navier-Stokes equations", Comput. Fluids 23:675-691
(1994). DOI 10.1016/0045-7930(94)90009-4. 3D cavity is secondary
results ("Some results ... are also presented"); later papers
(Sheu & Tsai 2002, Fig. 3) compare against its profiles as figures.
No tables found. NOT registrable.

### 7. Perumal & Dass and related LBM studies — figures only
E.g. D. A. Perumal, "Lattice Boltzmann simulation of laminar flow in
a three-dimensional two-sided lid-driven cavity" (single-sided
validation at Re=100/400/1000 on 51^3): "Fig. 1 shows the variation
of u-velocity along the vertical centreline" — figures. Minima-only
tables appear in some LBM papers, never full profiles. NOT
registrable.

### 8. Albensoeder & Kuhlmann (2005) — extrema tables + figure profiles
S. Albensoeder, H. C. Kuhlmann, "Accurate three-dimensional
lid-driven-cavity flow", J. Comput. Phys. 206:536-558 (2005).
DOI 10.1016/j.jcp.2004.12.024. "Tabulated data are provided for the
most interesting flow properties" (abstract) — the tables cover 2D
validation (Botella comparison), velocity extrema + locations, grid
convergence, and stability monitoring points; the Re=1000 centerline
profiles themselves are figures ("Fig. 2. Normal velocities on the
centerlines (x, 0, 0) and (0, y, 0) ..."). Extrema cannot satisfy the
S13 profile metric. NOT registrable as profiles (usable later only
for spot sanity checks, unsourced for gating).

### 9. Lo, Murugesan & Young (2005) — profile table, SINGLE SOURCE
D. C. Lo, K. Murugesan, D. L. Young, "Numerical solution of
three-dimensional velocity-vorticity Navier-Stokes equations by
finite difference method", Int. J. Numer. Methods Fluids
47(12):1469-1487 (2005). Table II ("u-velocity along the vertical
centreline of the 3D-driven cavity") tabulates the authors' OWN
computed u-profiles at Re=100/400/1000/2000 (columns are Reynolds
numbers, no literature columns; e.g. z=0.68/0.72/0.76 rows observed
in index excerpts). No second publication of these numbers was
found; Table I minima cite Jiang et al. and Wong & Baker second-hand
(figures/text, not tables). Single-source author data: fails the
>=3-source bar. NOT registrable. (A v-profile table was not
confirmed; v appears in figures.)

### 10. Kefayati (2024) — reproduces Ku/Shu profiles, DIGITIZED
G. Kefayati, "Three-dimensional vorticity-velocity formulation in a
lattice Boltzmann method", Phys. Fluids 36(9):093121 (2024).
DOI 10.1063/5.0230926. Tables II-III reproduce u/v centerline
profiles with Ku et al. and Shu et al. columns — but at 3-digit
precision (-0.268, -0.2144, -0.0910, ...) vs 4-digit present data,
i.e. digitized from the originals' figures (Ku 1987 and Shu/Wang/
Chew 2003 published figures, not tables). Digitizations carry no
published digits to verify against. NOT registrable.

### 11. Shu, Wang & Chew (2003) — figures (inferred)
C. Shu, L. Wang, Y. T. Chew, "Numerical computation of
three-dimensional incompressible Navier-Stokes equations in
primitive variable form by DQ method", Int. J. Numer. Methods Fluids
43:345-368 (2003). DOI 10.1002/fld.566. "Benchmark solutions for the
velocity profiles" per abstract; only figure comparisons found in
citing literature, and Kefayati (2024) quotes Shu values at
digitized 3-digit precision. No published profile table. NOT
registrable.

### 12. Feldman (2015), Table 1 — single-source, wrong configuration
Y. Feldman, "Theoretical analysis of three-dimensional bifurcated
flow inside a diagonally lid-driven cavity", Theor. Comput. Fluid
Dyn. 29:245-261 (2015). DOI 10.1007/s00162-015-0351-z. Table 1
(velocity + pressure along cavity centerline at Re=1000) is the
author's own validation data in a diagonally-driven study: single
source and off-spec configuration. NOT registrable.

### 13. Guermond & Minev (2012), Table II — wrong regime
J.-L. Guermond, P. Minev, "Startup flow in a three-dimensional
lid-driven cavity ...", TAMU preprint. Table II tabulates velocity
components along lid-plane segments for STARTUP (unsteady) flow, not
steady Re=1000 centerlines. NOT registrable.

### 14. Open datasets / code repos — none qualifying
No GitHub CSV/DAT transcription of any 3D cavity profile set was
found (contrast: latticebmjax ships Ghia 2D). FlowBench 3D LDC
(HuggingFace BGLab/FlowBench, 1000 ML-oriented runs Re 10-1000)
and LagrangeBench are single-source generated datasets, not
published reference data. CFD-Wiki hosts a 3D cavity Matlab script
(Jiang/Lin/Povinelli method), not data. Experimental data (Prasad &
Koseff 1989; Koseff & Street) is figure-only. NOT registrable.

## Conclusion and recommendation

No (station,value) profile dataset for the S15.2 true-3D case meets
the >=3-independent-source digit-for-digit bar. Closest approaches:
Lo et al. (2005) Table II (full u-profiles, single source, v-table
unconfirmed) and Albensoeder & Kuhlmann (2005) extrema (multi-cited
but not profiles). Recommend: (a) keep this entry BLOCKED, (b) run
the S15.2 true-3D gate only as an RS-approved labelled fallback per
S12 (never "external validation"), (c) revisit if a tabulating
source appears — Lo Table II is the prime watch item (needs two
further independent transcriptions that do not currently exist).

## Retrieval facts (this draft)

- Sheu & Tsai (2002) PDF, NTU mirror (URL in §5): retrieved
  2026-11-21, 808322 bytes, SHA-256 as above. Deleted after use;
  not redistributed.
- All other evidence: web-index excerpts (titles, abstracts, table
  captions/rows) retrieved 2026-11-21; URLs recorded per candidate.
  No paper content is reproduced beyond short factual excerpts
  (values quoted only to identify tables, never as data).

## Licence note

Reference numbers are published facts; no paper content is
redistributed. No profile numbers are shipped by this draft at all.

## Approval

Status: blocked (unsourced). Approver/date: pending RS sign-off on
the fallback position, not on data.
