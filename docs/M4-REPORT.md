# M4 Solids — completion report (2026-11-22)

Scope: Tier B diagnostics, Tier C ghost-cell IB, cylinder (S15.3).
Exit: SYS-GEOM-04 pilot reported FIRST, then SYS-GEOM-03 if binding.

## Artefacts

- `cfd_search/geometry/sdf.py`: analytic SDF nodes (sphere, box,
  plane, finite_cylinder) + union/intersection/difference, parameter
  resolution, analytic gradients with 1e-14 tie → first-child
  non-smooth marking (GEOM-01).
- `cfd_search/geometry/mask.py`: `SolidGeometry` (Tier B cells,
  SDF-aware closed faces, cached components) + `tierb_from_sdf`;
  all operators accept `SolidMask | SolidGeometry`.
- `cfd_search/geometry/tierc.py`: ghost build (wall/image points,
  trilinear image weights with solid-corner dropping), velocity and
  scalar reconstruction, IB face values/masks (GEOM-06).
- `cfd_search/solver/outlet.py`: S15.3 convective update, convection
  speed, net-flux probe, outlet flux shift (open faces only).
- `cfd_search/benchmarks/cylinder.py`: S15.3 config builder (D/20 +
  D/28), `u_base`, seeded perturbation, initial state, marching-squares
  `SurfaceMesh`, traction integration, Cd/Cl/St analysis, seed campaign.
- Solver coupling: M4 enforcement (inflow set, outlets exempt),
  inhomogeneous Dirichlet outlet (gradient + Laplacian RHS + adjoint),
  outlet-aware B_c, Helmholtz outlet-Neumann rows + Tier B closure +
  Tier C known values, scheme outlet update + IB enforcement +
  pre/post flux adjustment, Tier C S6 IB exemption.
- Runner: tiers B/C enabled (A still rejected), mask/ghost/IB
  threading, cylinder IC dispatch, fluid-only s_conv/scales/gates.
- Serialization: real geometry tiers, checkpoint `solid_mask`,
  export-stl from stored masks + Tier C stair-step label, Tier B
  stair-step shear, Tier C interface shear, fluid-only integrals and
  balance residuals.
- Mutations: nonzero outlet pressure accepted in-range (M4).

## Verification

- Full suite: 361 PR green; nightly green incl. GEOM-02/GEOM-04
  (GEOM-03 skipped by design — not binding, see below);
  `ruff check` clean, `ruff format --check` clean on 102 files
  (incl. the M2 backlog drift), `mypy --strict` clean (83 files).
- GEOM-01: SDF/gradient analytic + numeric cross-checks.
- GEOM-02: full-grid Tier B diagnostic runs to completion;
  stair-step shear reported labelled (tau = 0.2702, diagnostic).
- GEOM-06: plane-wall linear field recovered to 1e-12 at full-stencil
  ghosts, O(h)-bounded elsewhere; curved-wall bounded; stencil
  failures raise explicitly.
- OP/POIS additions: inhomogeneous Dirichlet (constant + linear
  manufactured), adjoint identity with outlet data, outflow B_c,
  M4 Helmholtz (outlet/Tier B/Tier C/PCG-routing).

## GEOM-04 pilot (FIRST)

SYS-GEOM-04, full S15.3 grid (420x200x8), Tier C, ab2-cn, seed 0,
force sampling every step (production per-step cost):

- 21 steps, wall 1245.4 s → 0.017 steps/s, median dt 0.00966
  (early-transient CFL halvings observed; conservative for projection).
- Projection: ~16,564 steps/seed x 59.3 s = 273 h/seed;
  5-seed campaign = 1364 h vs Release budget 8 h (170x over).
- Scratch probe (t=0.05, 6 steps) agreed: 0.013 steps/s.
- Early force behavior sane: Cd spikes 1.9 → 3.4 (impulsive start),
  Cl ~ -0.001 (symmetric); pilot never loosens gate/grid/window.

## GEOM-03 (if binding): NOT BINDING — blocked S2

The pilot projection (1364 h) exceeds the Release budget (8 h) by two
orders of magnitude; even under optimistic assumptions (CFL-full dt,
2x rate) the campaign costs ~340 h (43x over). Per S15.3 the pilot
cannot loosen gate, grid, or window, so GEOM-03 is NOT binding and
M4 is blocked S2 per approved ADR-011.

- The committed `test_geom03_five_seed_cd_st` gate (5-seed Cd/St,
  >=10 cycles, std(St) flag) is implemented and preserved for the
  post-ADR Release; it skips without `CFDRUN_GEOM03=1`.
- Cd/St Tier C accuracy (the SPEC's top M4 risk) is therefore
  unverified by the binding gate; Tier C machinery is verified by
  GEOM-06, small-run completions, and pilot force sampling.

## Decisions and findings

- ADR-010 (approved): pre-projection outlet flux adjustment
  (`docs/decisions/ADR-010-outlet-flux-adjustment.md`). The literal
  S15.3 text (update + post-correction shift only) provably keeps
  uniform div = net/V and fails the S6 gate (measured step-1 div
  2.8e-4 vs 1e-6; init div 3.4e-6 with no shift in play). The
  adjustment zeroes predictor net flux before projection (standard
  global mass conservation); the S15.3 formula, post-shift, B_c
  check, and gate are untouched, and it no-ops without outlets
  (M0–M3 bit-identical). Rejection blocks M4 S2.
- Tier C pressure treatment stays Tier B (SPEC: nullspace unchanged);
  ghosts/IB values enter velocity stencils only.
- Perturbation details pinned where S15.3 is silent: Jacobi x0=b with
  reflect/periodic smoothing, centre-curl → faces, rescale faces to
  fluid RMS 1e-3, seam averaging (a split seam breaks S4.5
  telescoping — caught during M4).
- Surface LS fit is per-layer 2D (dz exceeds the stencil radius, so
  z-derivatives are structurally rank-deficient); Fz uses in-plane
  w-gradients only.

## Assumptions and residual risks

- No CI; all evidence from the Windows dev box (Linux reference
  pending). Release budget 8 h. (Closed in M5: CI workflow +
  Linux container suite run — see M5-REPORT.)
- ADV/NUM risk: Tier C force accuracy pre-pilot (SPEC's top M4 risk);
  GEOM-03 judges it. (GEOM-03 ruled not binding per approved
  ADR-011; accuracy verified short of the binding gate.)
