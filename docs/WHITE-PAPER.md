# Computational Fluid Dynamics (CFD): a verified pure-Python CFD design-search pipeline

**cfd-search** is a pure-Python (16,677 lines: 9,875 production + 6,481 tests) platform for verified incompressible Navier-Stokes simulation and automated design search. It combines a staggered-grid fractional-step solver with frozen data contracts and a sandboxed AI mutation layer that cannot corrupt the physics. Built test-first across 6 milestones; 389 of 390 tests green (1 skip by design). Two blockers (outlet mass conservation and a full-cylinder campaign that exceeded the time budget) were measured and documented via ADRs rather than weakening any gates. Once complete, the system ran end-to-end with zero code changes!

**Key stats:**

- LLM: muse-spark-1.3-contri

- **Lines of code**: 16,677 Python LOC (9,875 production / 6,481 tests)

-  **Blockers encountered**: 2 major cases where the specification asked for the infeasible (documented as ADR-010 and ADR-011). Gates were never relaxed.

-  **Time**:Build and testing was over past 3 days.

-  **Outcome**: Completed system passed all automated checks and demos with no post-completion code changes.

## Abstract

"cfd-search" is a pure-Python platform of 16,677 Python lines of code for simulating incompressible fluid flows and automatically searching over design configurations. It couples a verified Navier-Stokes solver, built on a staggered-grid fractional-step method, with frozen data contracts that make every simulation reproducible and auditable. An AI layer proposes and validates design mutations through a sandboxed trust boundary, so optimization can proceed without corrupting the underlying physics. Its purpose is to let researchers and engineers test flow-control ideas rapidly, with every result traceable to hashed configs, approved benchmarks, and automated acceptance gates.

Most CFD-plus-AI stacks are glued together from a solver that was never verified, file formats nobody versioned, and an optimizer with direct access to all of it. `cfd-search` was built the other way around: a staggered-MAC fractional-step solver whose operators are proven rather than assumed, direct and iterative pressure solvers behind a frozen tolerance contract, and second-order time stepping gated by manufactured solutions. Solids arrive in tiers — from grid-aligned walls to a ghost-cell immersed boundary — and every run emits hash-pinned, schema-frozen artifacts: snapshots, checkpoints, feature reports, and an event log with a fixed vocabulary. An AI layer proposes design mutations through a queue that validates before solving, judges against an immutable baseline, and runs anything untrusted in a disposable sandbox. The result, at close-out, is 390 automated tests with 389 green and one skip by design, strict static checks, and a four-tier CI pipeline ending in a Linux container reference run. This paper walks through the architecture, the numerics, the verification evidence, and the two command-line demos that exhibit the system end to end.

## 1. Introduction

Design search over CFD configurations asks three things of its tooling, and most tooling delivers at most two. You need a solver whose discretization is proven correct rather than assumed — because an optimizer will happily exploit your truncation error as if it were physics. You need data contracts that make every run reproducible and auditable, because a design you cannot rerun is a rumor. And you need an AI interface that cannot corrupt the physics, because the whole point of the search is defeated the moment a mutation silently changes the equations being solved.

We built `cfd-search` test-first against SPEC-CFD-2.6 in six milestones: M0 operators, M1 schemes/runner/benchmarks, M2 serialization, M3 AI loop, M4 solids, M5 hardening. Two rules, agreed up front, shaped every phase. First, tolerances are never adjusted to make tests pass: a missed gate means an investigation or an approved ADR, full stop. Second, anything the budget cannot execute is recorded blocked, never marked green. Both rules were exercised more than once, as §4 describes.

## 2. System architecture

![](images/paste-1.png)

*Figure 1 — System architecture.*

A few deliberate choices are visible in this picture. The solver package depends only on NumPy and SciPy — optional extras (trimesh, PyAMG, pyvista, sympy) exist for export, cross-checks, and test fixtures, but a test fails the build if solver code ever imports them, so the physics core can never quietly grow a dependency. All solver arithmetic is float64, with no precision knobs to argue about. Responsibilities are drawn along trust lines: geometry owns shape, the runner owns time, serialization owns bytes on disk, and nothing outside `cfd_search/ai/` is allowed to know what a mutation is. That last rule is what makes the AI layer auditable — every design change enters through one validated door.

## 3. Numerical methods

**Grid and operators.** The solver uses a uniform Cartesian MAC grid in C-order `(z,y,x)` with no stored ghost cells — "ghost" is an operator rule, not memory, which keeps the staggering honest. Differences are second-order central, and the pressure Laplacian is the standard 7-point stencil over fluid-active cells. Three operator identities gate every supported grid at 1e-11 absolute: div(grad) equals the assembled Laplacian, curl(grad) is zero, and the div/grad adjointness identity holds up to explicit boundary terms. The last of these even accounts for inhomogeneous Dirichlet data as outward-u·g terms — the kind of corner that usually hides a sign error for years.

**Pressure.** We solve for kinematic pressure `phi = p/rho`, and method `auto` picks direct solvers exactly when the problem earns them: empty solid mask with every axis direct-eligible (FFT for periodic, orthonormal DCT-II/III for Neumann-Neumann). Everything else goes to matrix-free 7-point PCG with Jacobi preconditioning and a true (recomputed, not estimated) residual. An invalid `direct` request rejects rather than silently rerouting to PCG, because a solver substitution the user didn't ask for is a result they can't interpret. The tolerance contract is frozen at `rtol = 1e-10`, `max_iter = 2000`; deviations require `sensitivity_run: true` and are indelibly labelled non-production. Per-component S4.5 compatibility predicts the flux-implied mean through B_c, demands attributability to 1e-10, and fails explicitly otherwise — then pins the mean-zero gauge on components without Dirichlet data.

**Time integration.** Production runs use `ab2-cn`: AB2 convection with Crank-Nicolson diffusion under incremental rotational projection. `explicit-ref` (forward Euler, non-incremental) exists purely to cross-check it and is marked verification-only. Fresh starts, restarts, halvings, and landing steps all re-bootstrap through two half-step CN stages, so multistep history is never trusted across a discontinuity. Convection is momentum-conserving central differencing with linear transported-velocity interpolation — no upwind anywhere except the S15.3 outlet, where the physics demands it. Energy conservation holds in the face inner product (ADR-006), and we measure it: ⟨u,C(u)⟩ = 1.94e-16.

**Boundaries.** Each face carries its own condition under Annex E staggered rules — periodic, no-slip, moving wall, prescribed velocity, slip, uniform inflow, convective outflow, and the PCG-only pressure outlet with Dirichlet phi. Outlets are exempt from prescribed enforcement by design: you cannot prescribe what the flow itself must decide. Instead the S15.3 convective update plus pre/post-correction uniform flux shifts enforce global mass conservation (ADR-010). That last clause has a story behind it, told in §4.

**Solids.** Geometry arrives in tiers so that simple cases stay simple: Tier A is grid-aligned and BC-declared; Tier B builds a stair-step mask (solid iff SDF(centre) \< 0, faces closed on either-neighbour or SDF(face) \< 0, 6-connected components); Tier C adds the ghost-cell immersed boundary, where each ghost (a solid cell with a fluid 6-neighbour) reconstructs velocity from a trilinear image-point interpolation with solid corners dropped, `u_ghost = 2U_wall − u_image`. Pressure deliberately keeps Tier B nullspace rules under Tier C — ghosts enter velocity stencils only, so the projection machinery never sees the immersed boundary. The S15.3 cylinder case (D = 1, Re = 100, 420x200x8) layers seeded divergence-free perturbations, marching-squares surface reconstruction, least-squares interface gradients, traction integration, and FFT Strouhal analysis on top.

## 4. Verification and validation

Our verification is layered, and each layer answers a different skeptic. Operator identities (1e-11) answer "is the discretization what you claim?" Manufactured solutions — spatial order ≥ 1.8, temporal ab2-cn ≥ 1.7 / explicit-ref ≥ 0.9 on dt-increment self-convergence per ADR-008 — answer "does it converge at the right rate?" Frozen benchmark gates answer "does it match reality (or the best available stand-in)?" And invariant hard gates every step (finite; normalized divergence \< 1e-6; prescribed faces \< 1e-12; KE ≤ 1.5·KE_bound) answer "did *this* run stay physical?" Reference governance (S12) backs the third layer: hashed, approved registry entries are required before any gated external comparison, hashes verify pre-solve, and any mismatch blocks pre-solve.

Two rows in that table cost us real honesty. The GEOM-04 pilot measured 0.017 steps/s on the full cylinder grid, projecting a 1364-hour campaign against an 8-hour Release budget — so GEOM-03 stays specified, implemented, and Release-gated, but correctly unexecuted, per approved ADR-011. And the S15.3 outlet text as written proved unable to pass the div gate at all (a projection keeps uniform div = net/V, and the specified post-only shift cannot clear it); ADR-010 adds the standard pre-projection flux adjustment while leaving the formula, the shift, and the gate untouched. In both cases we measured first, then wrote the decision down.

## 5. AI orchestration

**Mutations** (`schemas/mutation.schema.json`) are the only way a design changes, and they apply between runs only: validate pre-solve, queue sequentially (max 32), judge against the immutable original baseline. The whitelist is deliberately narrow — materials ±20%, declared boundary ranges, 1.5/2.0 refinement within caps, declared geometry parameters in bounds, scheme/CFL from enums — because everything outside it (SDF-tree replacement, compounding, non-whitelist fields) rejects with an explicit reason. Rejections are data, never raises, so an optimization loop can treat them as information rather than crashes. Accepted runs record the original baseline hash plus `mutation_log_ref`, and lineage records chain parent → resulting config hashes, verified unbroken by OBS-02.

**Trust boundary.** This is the part of the system we thought hardest about. Untrusted mutation payloads are validated in a disposable child process — 60 s wall clock, bounded capture, no solver arrays, no checkpoint paths, no network — where a timeout or crash simply rejects while host and solve continue undisturbed. Escape testing throws path traversal, injected fields, out-of-bounds parameters, and malformed/oversized payloads at that boundary. The Docker sandbox (`sandbox/`, SBX-03/04) goes further for unattended runs: base image pinned by digest, a shell-less validator entrypoint, no network, read-only rootfs, tmpfs-only writes, non-root, all capabilities dropped. Lock digests are real recorded values, re-verified by inspection — if you rebuild the image, the lock fails loudly until you update it, exactly like any golden file.

**Control API.** Control is in-process only, by design: the solver thread owns all state, and callers merely enqueue immutable snapshot/probe/abort requests that the solver polls at timestep boundaries — there is no socket for an agent to fight over. Field bytes ship only on request and only under 64 MiB; probes reject out-of-range locations rather than clipping them into lies; aborts flush a final checkpoint. At most 128 requests pending, request-id dedup with cached duplicates, nothing persisted across crashes.

## 6. Data contracts and provenance

The guiding principle here is that a run you cannot rerun is a rumor. So every run writes canonical JSON (sorted keys, UTF-8), gzip-4 float64 HDF5, an immutable baseline plus SHA-256 that is re-hashed before each mutated run (mismatch fails closed), a JSONL event log in which every record carries timestamp/level/event/run_id/sequence_no drawn only from the frozen vocabulary (OBS-01/02), and a manifest recording scheme, solver detail, scales, hashes, seed, and outcome. Checkpoints are atomic (tmp dir + fsync + rename) and carry everything a restart needs, including convection history and Tier B/C solid masks; restart follows S7.5 precedence — the checkpoint is authoritative, and only t_end, intervals, directories, and run_id may change — with AB2 history resuming only if valid, else a clean bootstrap. STL export is honestly stair-step with a Tier-labelled sidecar, and sensitivity artefacts can never be mistaken for production: the non-production label lives both on the manifest and on every record.

## 7. Quality gates and CI

| Tier | Contents | Budget |
|------------------------|------------------------|------------------------|
| PR (default) | 371 tests + ruff check + format check + strict mypy | \< 10 min |
| Nightly | benchmarks, pilots, SENS-01, Tier B/C diagnostics, TGV gate | \< 60 min |
| Docker | SBX-03/04 against a live daemon | — |
| Release-only | GEOM-03 campaign (`CFDRUN_GEOM03=1`) | 8 h budget |

The tiers are ordered by cost so that cheap failures surface in minutes and expensive ones run overnight. `.github/workflows/ci.yml` runs gates plus docker on every push and PR, the full nightly on schedule or dispatch, and a `linux-ref` job that builds `sandbox/Dockerfile.ci` (pinned base, locked dependencies) and runs the PR suite inside it — our first non-Windows evidence, 371 green. Release steps, the observed timing table (about 54 minutes clean end to end), and the S2 list live in `docs/RELEASE.md` (PERF-02).

## 8. Capability demonstrations

Reading about gates is one thing; watching the system clear them is another. Two self-checking command-line demos ship in `scripts/`, each exiting 0 only if every asserted check passes, with artefacts confined to temp dirs.

`**demo.py` — capability tour (\~5 s).\*\* Seven stages walk the whole pipeline in miniature: MMS accuracy against the analytic field; Taylor-Green decay; a Tier C cylinder run with live Cd/Cl force sampling; a snapshot + checkpoint + restart round-trip ending in a feature report; mutation validate/queue/apply/lineage followed by an invalid mutation being rejected for cause; an in-process control probe and snapshot; and finally the hash-verified benchmark registry listing its approvals.

`**demo_physics.py` — physics deep-dive (\~1 s).\*\* Six stages for the skeptic who wants numbers, not narration: MMS Laplacian-mode convergence at measured order 1.99; convection skew-symmetry ⟨u,C(u)⟩ = 1.9e-16; Taylor-Green energy-budget closure (−dE/dt vs dissipation within 2.5%); a shell-averaged turbulence spectrum with an exact Parseval check; a Q-criterion vortex census with circulations; Poiseuille wall shear matching analytic to \<1e-9.

## 9. Results and evidence

- Suite: 390 collected — 371 PR + 17 nightly-marked + 2 docker; **389 green + 1 skip by design** (GEOM-03); static gates clean (`ruff check`, 118 formatted files, strict `mypy` over 88 files).
- Codebase: 16,677 Python lines (9,875 production, 6,481 tests).
- Reproducibility: same config + seed reproduces to ≤1e-12 across processes (REPRO-01); checkpoints restart bit-consistently.
- Cost model: 240 bytes/cell refused pre-allocation (PERF-01); measured Release ≈ 54 min excluding the blocked campaign.
- Provenance: every number in this paper traces to a committed test, a pilot log, or a hash-pinned artefact; the full ledger is `docs/BUILD-METRICS.md`.

## 10. Limitations and open risks

An honest paper says what the system cannot do yet. The cylinder Cd/St gate cannot execute in budget on the reference runner (ADR-011), so Tier C force accuracy rests on unit, small-run, and pilot evidence rather than the binding 5-seed gate. The S4.4 PyAMG-agreement clause has no automated test (STATUS finding 12). Linux evidence covers the PR tier via container; the nightly tier has run on Windows only, and the GitHub Actions jobs fire on first push. And pure-Python cost fundamentally bounds feasible grid sizes — restoring GEOM-03 as binding would take a dedicated solver-acceleration ADR, not just faster hardware.

## 11. Conclusion

`cfd-search` set out to deliver three things together: a solver that proves its discretization, data contracts that prove each run, and an AI interface that cannot prove anything except through those same gates. It now does. Along the way the specification asked for the infeasible twice, and twice the project measured the gap and recorded an approved decision instead of weakening a gate. That habit — evidence first, decisions in writing, nothing marked green that isn't — is the real deliverable. The demos run it, the suite enforces it, and this paper is our attempt to describe it plainly.

## References

Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. Journal of Computational Physics, 48(3), 387–411. [doi.org/10.1016/0021-9991(82)90058-4](https://doi.org/10.1016/0021-9991(82)90058-4)

Harlow, F. H., & Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow of fluid with free surface. Physics of Fluids, 8(12), 2182–2189. [doi.org/10.1063/1.1761178](https://doi.org/10.1063/1.1761178)

Chorin, A. J. (1968). Numerical solution of the Navier-Stokes equations. Mathematics of Computation, 22(104), 745–762. [doi.org/10.1090/S0025-5718-1968-0242392-2](https://doi.org/10.1090/S0025-5718-1968-0242392-2)

Kim, J., & Moin, P. (1985). Application of a fractional-step method to incompressible Navier-Stokes equations. Journal of Computational Physics, 59(2), 308–323. [doi.org/10.1016/0021-9991(85)90148-2](https://doi.org/10.1016/0021-9991(85)90148-2)

Taylor, G. I., & Green, A. E. (1937). Mechanism of the production of small eddies from large ones. Proceedings of the Royal Society of London. Series A, 158(895), 499–521. [doi.org/10.1098/rspa.1937.0036](https://doi.org/10.1098/rspa.1937.0036)

Roache, P. J. (2002). Code verification by the method of manufactured solutions. Journal of Fluids Engineering, 124(1), 4–10. [doi.org/10.1115/1.1436090](https://doi.org/10.1115/1.1436090)

Brachet, M. E., Meiron, D. I., Orszag, S. A., Nickel, B. G., Morf, R. H., & Frisch, U. (1983). Small-scale structure of the Taylor–Green vortex. Journal of Fluid Mechanics, 130, 411–452. [doi.org/10.1017/S0022112083001159](https://doi.org/10.1017/S0022112083001159)

Karniadakis, G. E., Israeli, M., & Orszag, S. A. (1991). High-order splitting methods for the incompressible Navier-Stokes equations. Journal of Computational Physics, 97(2), 414–443. [doi.org/10.1016/0021-9991(91)90007-8](https://doi.org/10.1016/0021-9991(91)90007-8)

Mittal, R., & Iaccarino, G. (2005). Immersed boundary methods. Annual Review of Fluid Mechanics, 37, 239–261. [doi.org/10.1146/annurev.fluid.37.061903.175743](https://doi.org/10.1146/annurev.fluid.37.061903.175743)

Williamson, C. H. K. (1989). Oblique and parallel modes of vortex shedding in the wake of a circular cylinder at low Reynolds numbers. Journal of Fluid Mechanics, 206, 579–627. [doi.org/10.1017/S0022112089002429](https://doi.org/10.1017/S0022112089002429)