# SPEC-CFD-2.6 (Consolidated Builder's Edition)
# Incompressible CFD Design-Search Pipeline — Specification & System Test Plan

## 1. Document Control
| Item | Value |
|---|---|
| Specification | SPEC-CFD-2.6 Consolidated (supersedes 2.0, 2.1, 2.2, 2.3, 2.4, 2.5) |
| Product | v1 |
| Data schema | schema_version: 1.1.0 |
| Researcher / Approver | Robert Schmidt (RS), Georgia Tech, Recertia Labs |
| Status | Approved baseline |
| Approved ADRs | ADR-001, ADR-002, ADR-003, ADR-004, ADR-005, ADR-006, ADR-007 (RS, 2026-11-20), ADR-008 (RS, 2026-11-21) |
| Canonical file | docs/SPEC.md (SHA-256 recorded in standalone ADR-008; never inside SPEC.md) |
| Change control | Any tolerance/scheme/convention/benchmark/acceptance change requires a new RS-approved ADR |
| Implementation | M0 exit-gated 2026-11-20; M1 implemented 2026-11-21 with ADR-008 reconciliations |

Canonical rule: docs/SPEC.md is the sole normative artefact. SPEC.txt and
docs/testing/SYSTEM_TEST_PLAN.md (if present) are generated derivatives;
on any divergence, docs/SPEC.md controls. Signed ADR files control
decision history but do not amend this text.

### 1.1 Purpose
SDF/grid config -> Cartesian MAC solver -> feature extraction ->
HDF5/JSON/STL serialization, with validated AI mutations between runs.

### 1.2 Scope
In: incompressible Newtonian single-phase flow; 3D Cartesian domains;
SDF geometry; steady+unsteady; fractional-step Navier-Stokes; HDF5/JSON;
STL (S7.7, optional extra); checkpoint-restart; sequential whitelist AI
loop; benchmark/MMS/sensitivity/failure-mode verification.
Out: compressible, multiphase/VOF, RANS/turbulence, conjugate heat,
Rhie-Chow, BDF2 (deferred), CAD/unstructured meshes, Gmsh as solver dep,
Open3D/PyVista-core/Prometheus/OpenTelemetry, parallel mutations,
arbitrary SDF-tree mutation, GUI, smooth Tier-C STL.

## 2. Architecture, Dependencies, Builder Rules
    cfd_search/{solver,geometry,features,serialize,ai,benchmarks,tests}/
    configs/golden/   schemas/   benchmarks/references/
    docs/{SPEC.md,decisions/,testing/}   sandbox/{Dockerfile,image.lock.json}

Runtime (pinned lock): Python 3.12, numpy, scipy, h5py.
Test/dev (pinned): pytest, sympy (test-only, never imported by solver),
ruff, mypy (both must pass clean on delivered code).
Extras, forbidden from solver import path: [export]->trimesh,
[amg]->pyamg, [viz]->pyvista.
"Pure-Python" = all project logic in Python, no project compiled
extensions, no MPI, no external CFD executable; NumPy/SciPy bundled
BLAS/LAPACK/FFT kernels permitted and recorded in manifest.
All project arithmetic float64; no float32 path (binary STL float32
excepted, S7.7). Optional extras must not be importable-required by
cfd_search.solver (test: import solver with extras absent).

## 3. Grid, Operators, Boundaries
### 3.1 MAC grid (uniform spacing per axis; dx,dy,dz may differ)
| Field | Location | Shape (C-order z,y,x; indices k,j,i) |
|---|---|---|
| phi (kinematic pressure) | cell centre | (Nz,Ny,Nx) |
| u / v / w | x/y/z-face | (Nz,Ny,Nx+1) / (Nz,Ny+1,Nx) / (Nz+1,Ny,Nx) |
| rho, mu, solid mask | cell centre | (Nz,Ny,Nx) |
Cell centre x_i=x0+(i+.5)dx etc. No stored ghost cells ("ghost" = operator
rule only, Annex A/E). 7-point Laplacian on fluid-active cells; 2nd-order
central differences; staggering controls checkerboarding.
Identities (gate 1e-11): div(grad)=assembled Laplacian; curl(grad)=0;
<div u,phi>+<u,grad phi>=boundary-face sum.

### 3.2 Boundary conditions (per face x/y/z_min/max:
{type,normal_value,tangential_values,pressure_type,pressure_value})
| Type | Phase | Normal vel. | Pressure-correction |
|---|---|---|---|
| Periodic (both faces of axis) | M0 | periodic | periodic |
| No-slip wall | M0 | 0 | homog. Neumann |
| Moving wall/lid | M0 | 0 | homog. Neumann |
| Prescribed-velocity wall | M1 | declared | homog. Neumann |
| Slip wall | M4 cyl. only | 0 | homog. Neumann |
| Uniform inflow | M4, needs outlet | declared | homog. Neumann |
| Convective outflow | M4 | S15.3 | homog. Neumann |
| Pressure outlet | M4 if in baseline | solved | Dirichlet phi (PCG only) |
Rules: inflow without convective/pressure outlet -> ConfigurationError;
zero-net-flux rule applies only to prescribed-normal faces (solved outlet
faces excluded); tangential prescribed velocity does not break
separability, face-varying normal condition does; no silent solver/BC
fallback; slip wall: normal Dirichlet 0, tangential homog. Neumann
(incl. Helmholtz). Tangential conditions applied via Annex E.

### 3.3 Geometry tiers & SDF
A: grid-aligned walls/channels/cavities/periodic — gated.
B: stair-step mask — diagnostic only (labels mandatory). Cell solid iff
SDF(centre)<0; face solid iff either neighbour solid or SDF(face)<0;
fluid-solid faces closed (no pressure neighbour, normal vel 0); pressure
assembled only on fluid-active cells (no identity rows); components by
6-connectivity, recomputed before first solve and after geometry mutation.
C: M4 ghost-cell IB (S3.4 of full design below); only Tier C gates cyl.
Cd/St; does not change stored shapes or pressure nullspace rules.
SDF nodes: sphere{center,radius}, box{center,half_extents},
plane{point,unit normal; SDF=dot(x-point,n)}, finite_cylinder{axis,
centre,radius,half_length}; union=min, intersection=max,
difference(a,b)=max(a,-b) (exactly 2 children; union/intersection >=2).
Scalar may be {"parameter":name}; every name declared in
geometry.parameters.<name>{value,min,max}. Sign: negative solid.
Gradient: analytic/active-child; ties within 1e-14 -> first child, marked
non-smooth.

### 3.4 Tier C reconstruction (M4)
Ghost cell = solid cell with >=1 fluid 6-neighbour. x_b=x_g-phi_g*n,
x_image=x_g-2*phi_g*n (n = unit SDF gradient, solid->fluid). Image vel.
by trilinear interp. of fluid cell-centred vel. (non-fluid weights
dropped, renormalized). u_ghost=2*U_wall-u_image (cyl: U_wall=0).
Ghost values usable in convection/diffusion/gradient stencils of adjacent
fluid cells. Insufficient stencil -> explicit failure, no silent
lower-order replacement for gated results. Surface: S15.3.

## 4. Pressure Solver
### 4.1 phi=p_phys/rho [m2/s2]; du/dt+(u.grad)u=-grad phi+nu*lap(u)+f;
nu=mu/rho always derived; rho,mu>0; supplying nu anywhere -> reject.
HDF5 /fields/p stores phi, attrs pressure_kind="kinematic", units="m2/s2".
### 4.2 method in {auto,direct,pcg}. auto: direct iff solid mask empty
AND every axis direct-eligible (Annex A); else PCG; else
ConfigurationError. direct rejected (never rerouted) if: any Dirichlet/
mixed pressure axis, any solid cell, convective outflow, face-varying
normal BC. Solver+transforms+preconditioner recorded in manifest.
### 4.3 Direct: only FFT (periodic) and orthonormal DCT-II/III
(Neumann-Neumann). Eigenvalues must equal assembled Laplacian (SYS-OP-02/05).
### 4.4 PCG: matrix-free 7-pt LinearOperator on fluid cells, Jacobi
preconditioner, Annex A ghost rules, true residual recomputed.
pressure_rtol=1e-10 (rel. ||rhs||2; rhs=0 -> gauge-fixed zero),
pressure_max_iter=2000. FROZEN: production config with other values ->
reject; different values only if sensitivity_run=true, labelled
non-production. PyAMG ([amg] only, assembled identical operator) must
agree with PCG to solver tolerance. Non-convergence: reject step,
outcome=failed_pressure, keep last valid checkpoint.
### 4.5 Nullspace/gauge/compatibility (per connected component C)
No-Dirichlet component: B_c=(1/(dt*V_C))*sum_{known-flux faces}(u*_n*A),
outward sign; known-flux = prescribed-normal faces + convective-outlet
faces at post-S15.3-update u*. Attributable iff
|mean(rhs)-B_c|<=1e-10*max(1,||rhs||inf): then subtract mean(rhs), log
pressure_rhs_projected{mean_rhs,B_c}; else explicit compatibility
failure. After solve: mean(phi)=0 over C. Component with any Dirichlet
pressure face: no gauge subtraction. (SYS-POIS-02/05.)

## 5. Time Integration
### 5.1 Schemes: explicit-ref (FE convection+diffusion, non-incremental
projection; verification only); ab2-cn (AB2 convection + CN diffusion +
incremental rotational projection; production). BDF2 config-enabled ->
reject.
### 5.2 Steps
explicit-ref: (1) u*=u^n+dt*(-C(u^n)+nu*L u^n+f^n); set prescribed faces
at t^(n+1); convective-outlet faces NOT prescribed -> S15.3 update from
u^n and interior u*. (2) lap(psi)=div(u*)/dt. (3) u^(n+1)=u*-dt*grad psi,
phi^(n+1)=psi. (4) enforce prescribed faces exactly (outlet exempt, flux
correction only). (5) invariants/logging/snapshots/control poll.
ab2-cn: (1) C_AB=1.5C(u^n)-0.5C(u^(n-1)) if history valid else S5.6.
(2) per component (I-(dt/2)nu L_c)u* = u^n+dt*(-C_AB+(nu/2)L_c u^n
-grad(phi^n)+f^(n+1/2)); set prescribed faces; outlet as above.
(3) lap(psi)=div(u*)/dt. (4) u^(n+1)=u*-dt*grad psi;
phi^(n+1)=phi^n+psi-(dt*nu/2)lap(psi). (5) as explicit-ref step 4/5.
Constant f: f^(n+1/2)=f.
### 5.3 Convection: 2nd-order central, momentum-conserving MAC fluxes,
linear interp. of transported vel. No upwind/QUICK except S15.3 outlet.
Gate: <u,C(u)>=0 to 1e-11, periodic div-free field (SYS-OP-06), in
the face inner product (full cell volume per face, half weight on
domain boundary planes). ADR-006: centre-averaging provably breaks the
summation-by-parts identity (O(1) h-independent defect for the canonical
momentum-conserving form); energy conservation lives in the face inner
product, where the gate holds to roundoff. Cell-centred velocity and KE
keep their S6.1 definitions for invariants and features.
### 5.4 Helmholtz: per-component (I-(dt/2)nu L_c)u*_c=RHS on its own
staggered grid, Annex E walls, periodic wrap, Tier B closure, Tier C
ghosts. Direct transforms only if component axis periodic or homog.
Neumann on that staggered grid; else matrix-free PCG/Jacobi.
helmholtz_rtol=1e-12, max_iter=2000, true residual; RHS=0 -> zero.
Non-convergence: reject step, failed_pressure +
failure_detail="helmholtz_nonconvergence", keep checkpoint.
### 5.5 dt: S_conv=max_fluid(|u_c|/dx+|v_c|/dy+|w_c|/dz); CFL=dt*S_conv;
dt_diff=1/(2 nu (1/dx^2+1/dy^2+1/dz^2)). cfl_target default 0.5, in (0,1].
dt_mode=computed (default): dt0=cfl_target/S_conv; explicit-ref also
dt0<=0.9*dt_diff; ab2-cn logs dt_diff only; S_conv=0 -> dt0<=t_end/10 +
warning. dt_mode=fixed requires dt_fixed>0 and must pass initial CFL
(and diffusion for explicit-ref) or rejected_configuration (never
silently replaced). dt constant per segment (between checkpoints/
restart/halving). One shortened landing step allowed only to hit t_end/
segment end exactly: ends segment, flushes AB2 history, logs
segment_landing_step. Pre-step CFL check on u^n: if CFL>cfl_target do
NOT step; abort segment, halve dt, restore segment-start state, flush
history; max 3 halvings/run else diverged/cfl_halving_exhausted.
### 5.6 AB2 bootstrap (first step; after restart/halving/landing):
If phi^n absent, project initial field once. Stage 1: CN predictor from
u^n (C(u^n), CN about u^n, grad phi^n, f at half time, dt/2) + projection
(dt/2, rotational) -> u^(n+1/2), phi^(n+1/2) (stage only). Stage 2: CN
predictor from u^n (C(u^(n+1/2)), CN about u^n, grad phi^n, f^(n+1/2),
full dt) + projection (dt) -> u^(n+1), phi^(n+1). Then store C(u^n) as
previous history; after each ordinary step history shifts (C of step's
starting velocity becomes previous). History invalid after fresh start,
restart w/o stored history, halving, scheme change, landing step.

## 6. Invariants
Hard gates (violation invalidates run, blocks mutation acceptance):
div_norm=||div u||inf,fluid*L_ref/U_ref < 1e-6 (absolute div also always
logged); prescribed normal face vel. abs err <1e-12; zero NaN/Inf in
u,v,w,phi; KE abort above 1.5*KE_bound. (ADR-007: no tangential hard
gate.) L_ref=min(Lx,Ly,Lz) non-degenerate; U_ref: config
characteristic vel>0, else RMS initial cell-centred vel, else nu/L_ref
(must be >0 else rejected_configuration). KE_bound: config ke_bound>0,
else 0.5*U_force^2, else KE_initial (only if no forcing declared), else
rejected_configuration. Frozen at run start, recorded in manifest.
Diagnostics (not gates): momentum & KE balance residuals from solver's
own operators, JSONL, 5% warning; gating requires new ADR.

## 7. Data Contracts (schema_version 1.1.0; JSON Schema Draft 2020-12,
local resolution only, no network)
Normative artefacts (phase deliverables): schemas/{config,manifest,
mutation,control_request,control_response,feature_report,
checkpoint_state,checkpoint_manifest,reference_registry}.schema.json;
golden cases in configs/golden/. Delivery: config subset M0; config/
manifest/feature/checkpoint schemas+golden M2; mutation/control M3.
Production config: unknown top-level field -> reject. Stored artefacts:
same major -> read (ignore unknown fields); supported older minor ->
registered migrator only; unknown major -> explicit error; never
reinterpret unknown fields.

### 7.1 Config (all required unless noted)
schema_version="1.1.0"; run_id [A-Za-z0-9_-]{1,64}; benchmark_id|null;
sensitivity_run bool.
domain{bounds[[x0,x1],[y0,y1],[z0,z1]], cells[Nx,Ny,Nz] each>=4}
  (dx,dy,dz derived; supplying them -> reject)
materials{rho>0, mu>0}
boundary_conditions{x_min..z_max per S3.2}
geometry{tier none|A|B|C, sdf tree|"none", parameters{...} (may be {})}
initial_condition{velocity{kind zero|uniform|named_analytic, vector?
  (uniform), analytic_id? (named)}, pressure{kind zero|projected_initial}}
body_force{kind none|constant|manufactured, vector_acceleration?
  (constant), manufactured_id? (manufactured; MMS/benchmark or
  sensitivity only, else reject)}
time{scheme explicit-ref|ab2-cn, run_mode unsteady|steady, t_end>0,
  dt_mode computed|fixed, dt_fixed (>0 iff fixed else null),
  cfl_target in (0,1], max_steps>0}
steady{residual_tolerance, sustain_steps, max_steps} (required iff
  run_mode=steady; success needs residual<sustain for sustain_steps;
  residual=max_faces|u^(n+1)-u^n|/dt; t_end/max_steps reached first ->
  diverged/steady_not_converged unless benchmark sheet stricter)
pressure{method auto|direct|pcg; rtol/max_iter only if = S4.4 or
  sensitivity_run}
checkpoint{interval_steps>0, directory}
outputs{directory, snapshot_interval_steps>=0 (0=final only),
  feature_interval_steps>=0, overwrite_policy="reject" (existing output
  path at startup -> rejected_configuration except authorized restart in
  same lineage), stl{enabled, path?}}; files fields/step_%06d.h5,
  features/step_%06d.json
features{q_threshold [1/s2], report_wall_shear bool}
probes[{name unique, indices[i,j,k]}]
random{seed uint64}
characteristics{characteristic_velocity>0|null, forcing_velocity>0|null,
  ke_bound>0|null}
limits{max_cells>0 (applies to Nx*Ny*Nz regardless of solids),
  memory_budget_bytes>0 (REQUIRED; missing/non-positive -> reject)}
baseline_mutation_policy{inflow_velocity_range[min,max]|null,
  outlet_pressure_range_pa[min,max]|null}

### 7.2 Manifest & immutable baseline
Manifest: schema_version, run_id, parent_run_id?, git commit, lock dep
versions, Python/platform/CPU/memory, NumPy/SciPy stack identity, seed,
start/end, scheme, selected pressure solver+per-axis detail, U_ref,
L_ref, KE_bound, baseline_config_hash, baseline_config_ref, config_hash
(effective), parent checkpoint refs?, mutation log ref?, outcome,
failure_detail?, benchmark refs?, sensitivity_run, sandbox mode?.
Outcomes: completed|failed_pressure|diverged|crashed|cancelled|
rejected_configuration.
Baseline: at first run write canonical JSON (sorted keys, UTF-8, no
NaN/Inf) to <output>/baseline/baseline_config.json + .sha256;
baseline_config_hash=SHA-256 of bytes. Re-hash & compare before every
mutated run and validation; missing/mismatch -> fail closed
(rejected_configuration) + log. Read-only perms where OS supports.
Checkpoint grid_spec.json must hash to that checkpoint's effective config.

### 7.3 HDF5 snapshots
/fields/{u,v,w,p}, /grid/{x,y,z}_centres, /grid/{x,y,z}_faces. Attrs:
root schema_version, geometry_tier, run_id; /fields step, sim_time;
/fields/p pressure_kind, units. float64, chunks<=shape, gzip-4.
Never write /fields/T or /fields/alpha.

### 7.4 Feature report (JSON, schema-frozen): schema_version, run_id,
step, sim_time, geometry_tier, vortices[], separation (tier permitting),
wall_shear[] each with tier, integral quantities, mass/momentum/KE
diagnostic residuals, units on every physical quantity.

### 7.5 Checkpoint: checkpoints/step_%06d/{fields.h5, grid_spec.json,
state.json, manifest.json}. fields.h5 = S7.3 layout +
/checkpoint/{conv_history_u,v,w, conv_history_valid int8 0/1, phi,
solid_mask (Tier B/C)}. /fields/p (analysis copy) and /checkpoint/phi
(restart-authoritative) must be bitwise identical at write; mismatch on
load = S1 corruption. conv_history_* = C(u_prev); valid=1 only if it
matches checkpoint velocity, dt, scheme, and no landing flush intervened.
state.json: step, sim_time, dt, segment_id, halving_count, cfl_target,
scheme, RNG algorithm+full state, mutation lineage ref?, run/checkpoint
lineage. Write: all files incl. manifest.json in step_%06d.tmp/ -> fsync
files -> fsync dir (where supported) -> atomic rename -> fsync parent.
No valid manifest (parseable, schema+config-hash match) = absent.
Write failure: ERROR log, no abort, prior checkpoint intact.
Restart: validate schema before loading (major->error, supported
minor->migrator). Checkpoint grid_spec/state authoritative for domain,
materials, BCs, geometry, scheme, pressure, RNG lineage, baseline.
CLI config may change ONLY t_end (> checkpoint sim_time), checkpoint
interval, output dir/intervals, new child run_id; any authoritative
mismatch -> rejected_configuration (never silently ignored). Restart+
mutation in one request -> reject. Initial dt = checkpoint dt; new
segment; AB2 history only if valid=1 else S5.6+log; scheme change ->
reject. New manifest records parent run id, checkpoint path, checkpoint
manifest hash, parent fields.h5 SHA-256.

### 7.6 Logging: stdlib logging, one JSON object/line. Every record:
timestamp, level, event, run_id, sequence_no (per-run, from 1). Stepping
records add where applicable: step, sim_time, mutation_id, residuals,
cfl, parent_run_id, baseline_config_hash, parent_config_hash,
effective_config_hash. Frozen events: run_started, run_completed,
run_failed, config_rejected, step_completed, pressure_solve_completed,
pressure_solve_failed, pressure_rhs_projected, helmholtz_solve_failed,
cfl_violation, segment_landing_step, checkpoint_written,
checkpoint_write_failed, hdf5_write_failed, invariant_violation,
restart_loaded, mutation_received, mutation_validated, mutation_rejected,
mutation_queued, mutation_applied, snapshot_requested, snapshot_served,
probe_requested, probe_served, abort_requested, abort_honoured,
validation_timeout, sandbox_rejected. (Additive only; rename/remove =
breaking.) Mutation lineage record: mutation_id, parent config hash,
resulting config hash, whitelist fields changed, validator schema
version, outcome, rejection_reason?. Prometheus/OpenTelemetry deferred.

### 7.7 STL (optional [export]; solver must not import trimesh)
CLI: python -m cfd_search export-stl <fields-or-checkpoint> <out.stl>.
Input needs grid+solid mask (Tier A: from declared grid-aligned solids;
B/C: stored/reconstructed Tier B stair-step mask; Tier C STL labelled
stair-step/diagnostic, no smooth claim). Build in float64: emit every
solid-fluid cell face and every solid cell face on domain exterior as a
quad -> 2 triangles, frozen vertex order, outward from solid. Binary STL:
80-byte header (no state), LE uint32 count, float32 normals/vertices
(normal recomputed in float64 pre-conversion). Sidecar <out.stl>.manifest
.json: schema_version, units="m", source SHA-256, geometry_tier,
surface_representation="stair_step", triangle count, float64 total area,
trimesh version. Empty mask -> valid 0-triangle STL+sidecar. trimesh
missing -> explicit optional-dependency error; never fails a completed run.

## 8. AI Orchestration
### 8.1 Mutations: between runs only; validated pre-solve; sequential
queue (never parallel); judged vs immutable original baseline (S7.2).
Body: {schema_version, mutation_id, changes{material{mu,rho},
boundary{inflow_velocity,outlet_pressure_pa}, grid_refinement{factors
{x,y,z}}, geometry_parameters{name:value}, time{scheme,cfl_target}}};
>=1 change; unknown field -> reject. Rules: mu,rho within +-20% of
ORIGINAL baseline and >0 (nu recomputed); inflow only if baseline has
inflow & within baseline_mutation_policy range; outlet pressure only if
baseline has pressure outlet & within range (applied phi=p/rho);
refinement factors per axis in {1.5,2.0}, nearest int, exact .5 rounds
up, min 4 cells/axis, post-rounding Nx*Ny*Nz<=max_cells AND S10 estimate
passes; geometry params only baseline-declared names within bounds;
scheme explicit-ref|ab2-cn; cfl_target in (0,1]. Prohibited: SDF-tree
replacement, compounding vs mutated baselines, mu/rho<=0, direct nu,
undeclared boundary mutation, restart+mutation, malformed JSON, bad
major schema, non-whitelist fields. Rejects: JSONL + rejection_reason,
never queued. Max 32 pending; overflow rejection_reason=
"mutation_queue_full".
### 8.2 Control API (in-process, NOT network): request {schema_version,
request_id UUID, operation snapshot_request|probe_request|abort_request,
params}; response {schema_version, request_id, status completed|
rejected|duplicate, step, sim_time, payload|rejection_reason}. Solver
thread owns all state; callers enqueue immutable requests on thread-safe
queue; solver polls only at timestep boundaries; snapshots are copies.
Max 128 pending (overflow rejected/control_queue_full). request_id
deduped per run (>=1024 retained); duplicate returns cached response,
status=duplicate, no repeated abort/copy. Not persisted across crash; no
implicit replay. snapshot: max/min vel, abs+normalized div, phi range,
KE; HDF5 bytes only if include_fields AND <=64 MiB else omit +
snapshot_fields_omitted="size_limit". probe: cell-centred value at
(i,j,k) 0-based (x,y,z)->array[k,j,i], or named baseline probe;
out-of-range rejected+logged, never clipped. abort: token honoured
between steps, final checkpoint flushed, manifest cancelled. Running
solve accepts no mutation until end/cancel.
### 8.3 Trust boundary & sandbox: (1) Untrusted mutation interface:
validator child process only; inputs = read-only baseline copy + expected
SHA-256 + mutation JSON + local schemas; NO solver arrays, control API,
checkpoint write paths, or network. (2) Trusted control API (S8.2) in
host, local orchestrator/operator only — not sandbox attack surface, but
validates all requests. "AI-facing process" = validator child. Validation:
1 disposable child/mutation, 60 s wall clock, timeout kills child only
(host queue + active solve unaffected); crash -> rejection
validator_crash; bounded stdout/stderr capture. Local unsandboxed
validation = dev only, manifest-labelled non-evidence. Escape testing
limited to: path traversal, injected resource/network fields, OOB params,
malformed/oversized payloads. No container-escape testing.
### 8.4 Docker (mandatory for SYS-SBX-03): repo sandbox/Dockerfile +
sandbox/image.lock.json {base image name, base SHA-256 digest, built
image digest, build date, dep lock hash}. Digests must be REAL recorded
values (never invented); M3 blocked until base digest recorded;
acceptance manifest records built digest. Runtime: --network none;
read-only rootfs; tmpfs /tmp + /output only writable; /input read-only
(baseline+schemas); 4 CPU, 8 GiB, pids 256; non-root; --cap-drop ALL;
no-new-privileges; no shell entrypoint; fixed validator command; env
allowlist. Verified by SYS-SBX-04 via container inspection.

## 9. Features
Gradients at cell centres: central diffs from MAC faces; Annex E
one-sided at non-periodic boundaries. Q=0.5(||Omega||_F^2-||S||_F^2);
vortices = 26-connected components Q>features.q_threshold (scipy label).
Per vortex: Q-weighted centroid; Gamma=sum|omega|*dV^(2/3); radius=
(3V/4pi)^(1/3). Wall shear tau_w=mu*du_t/dn: Tier A boundary-face formula
(face value + 2 nearest fluid cell-centred tangential vels, Annex E);
Tier B same on stair-step faces, labelled diagnostic; Tier C S15.3
reconstructed interface gradient. Every surface quantity carries its tier.

## 10. Runtime & Memory
Reference runner: 4 vCPU, 8 GB, Linux x86-64, Python 3.12; actual HW in
manifest. Memory estimate (pre-allocation, TOTAL structured cells):
estimated_bytes = 8 * Nx*Ny*Nz * 10 arrays * 3 safety = 240*Nx*Ny*Nz
(e.g. 64^3 -> 62,914,560 bytes). Reject pre-allocation
(rejected_configuration) if estimate>memory_budget_bytes OR
Nx*Ny*Nz>max_cells. CI: PR (<10 min: unit, identities, operator MMS,
projection, smoke), Nightly (<60 min: Poiseuille, quasi-2D cavity,
truncated TGV labelled non-Release, AI dry run), Release (<8 h: full
benchmarks, sensitivity, multi-seed cyl. post-M4; gates phase completion,
not PRs). Unexecutable-in-budget gate = blocked S2, never passed.
CLI: python -m cfd_search run config.json [--restart checkpoints/step_N]
     python -m cfd_search export-stl <input> <out.stl>

## 11. Phases (entry -> exit; no solver-AI work before M0+M1 pass;
validator alone only if separately instructed)
M0 Operators (entry: separate RS instruction): MAC, Annex E, operators,
direct/PCG Poisson, projection, invariants, config-schema subset.
  Exit: SYS-OP-*, SYS-POIS-*, SYS-MMS-02, SYS-MMS-03.
M1 Core solver (entry: M0 exit; registry entries approved or fallback
  declared): explicit-ref, ab2-cn, bootstrap, CFL, steady.
  Exit: SYS-MMS-01, SYS-MMS-04, SYS-BENCH-01/02, SYS-PERF-03 report.
M2 Serialization (entry: schemas+golden available): HDF5, JSON,
  checkpoint-restart, logging, STL. Exit: SYS-SER-*, SYS-CKPT-*, SYS-CFG-*.
M3 AI loop (entry: M2 exit; Docker base digest recorded): validator,
  queue, control, sandbox. Exit: SYS-MUT-*, SYS-AI-*, SYS-SBX-*.
M4 Solids (entry: M1-M3 pass): Tier B diagnostics, Tier C, cylinder.
  Exit: SYS-GEOM-04 pilot reported FIRST, then SYS-GEOM-03 if binding.
M5 Hardening: sensitivity, release suite, container CI. Exit: Release
  green or ADR-approved blocked items.
Risks: Tier C accuracy (largest), pure-Python cost, external reference
availability (labelled fallbacks only), Tier C force accuracy pre-pilot.

# TEST PLAN (STP-CFD-001, incorporated — Sections 12-17)

## 12. Verification Strategy & Reference Governance
Every test has a CI tier at design time. Registry:
benchmarks/references/registry.json, entries {dataset_id, benchmark,
quantity, source citation, source version/retrieval id, file paths,
SHA-256 per file, provenance, transcription/generation procedure,
licence note?, approval status, approver, date}. Required IDs:
GHIA1982_RE1000_CENTERLINES, TAYLOR_GREEN_RE100_REFERENCE,
CAVITY3D_RE1000_CENTERLINES. Files read-only in tests; hash verified
BEFORE any solve; missing/unapproved/mismatch blocks test pre-solve;
never regenerate references inside a gated test; unsourceable -> S15
labelled fallback, never called external validation. Tolerances not
test-adjustable; failure -> investigation or ADR, never silent loosening.
Suspend execution on: hash mismatch, previously-passing pressure failure,
smoke-test hard-invariant violation, checkpoint/HDF5 corruption.
Severity: S1 wrong physics/invariant/corruption (blocks phase);
S2 gate failure or unexecutable gate (blocks phase); S3 logging/reporting
(blocks only if evidence unusable); S4 cosmetic.

## 13. Frozen Gates
Identities 1e-11 abs; convection skew-symmetry 1e-11 abs (face inner product, ADR-006); tangential wall
reconstruction 1e-12 abs; MMS spatial order (finest pair) >=1.8; temporal
ab2-cn >=1.7, explicit-ref >=0.9; Poiseuille Ny=64 rel L2 <1e-3; Tier A
wall shear Poiseuille Ny=32 rel err <3e-2; Taylor-Green 64^3 KE within
3% of approved reference at t=5,10 + monotone decay (1e-10 rel/step);
quasi-2D cavity metric <=3%; true 3D cavity <=5%; cylinder 5-seed mean
Cd 1.25-1.45, St 0.16-0.18 (binding only per S15.3). Order
p=log2(E_coarse/E_fine), all pairs published, gate on finest. Rel L2 =
||a-b||2/max(||b||2,1e-30), cell-centred inner product unless sheet says
otherwise.

## 14. MMS ([0,2pi]^3, Annex B; sympy-regenerate all derivatives/
eigenvalues/sources, compare 1e-12; continuous residual <1e-10 by
complex-step at 100 PCG64(12345) points)
SYS-MMS-01 (M1) B1 diffusion; SYS-MMS-02 (M0) B2 convection operator;
SYS-MMS-03 (M0) B3 projection; SYS-MMS-04 (M1) B4 temporal. Spatial grids
8^3,16^3,32^3. Temporal: fixed 32^3, dt,dt/2,dt/4; order on dt-increments
(self-convergence at fixed grid); analytic comparison published diagnostic.
Annex B: B1 u0=(sin x cos y cos z, -cos x sin y cos z, 0), eigenvalue -3,
exact u=exp(-3 nu t)u0, nu=0.1, measure t=1. B2 u_m=(sin x cos y,
-cos x sin y, 0.25 cos x sin y), div-free; discrete C vs analytic C(u_m)
directly, NO source on either side. B3 u*=u_m+grad q, q=0.1 sin x sin y
sin z (u_m=B1 at t=0); exact projected vel=u_m, correction=q up to gauge.
B4: B1 through production path.

## 15. Benchmarks
### 15.1 Poiseuille: x[0,1] per. (Nx=8,dx=1/8), z[0,1] per. (Nz=8),
y[-1,1] walls; H=1, Umax=1, Re_H=100 (nu=0.01); Umax = characteristic
vel (U_ref=1) AND forcing vel (KE_bound=0.5), both in manifest;
u=Umax(1-(y/H)^2); G=2 nu Umax/H^2=0.02 (+x); Ny=16/32/64; zero initial;
steady: max_faces|du|/dt<1e-8 x100 steps; gate rel L2<1e-3 @Ny=64;
|tau_w|=mu*2Umax/H.
Taylor-Green: per. [0,2pi]^3, u=sin x cos y cos z, v=-cos x sin y cos z,
w=0, nu=0.01, Re=100 (U0=L=1); KE within 3% @t=5,10; 32^3+64^3.
### 15.2 Cavities: quasi-2D: 3D solver, x,y[0,1], z per. Lz=1 Nz=8,
z-invariant init, lid y=1 u=1, other walls no-slip, Re=1000, steady
1e-6 x100. Compare u on x=0.5, v on y=0.5 at registered Ghia locations
(linear interp. of cell-centred): per profile ||a-b||2/(sqrt(N) U_lid)<=0.03;
label quasi-2D. True 3D: unit cube, all no-slip, lid u=1, Re=1000, 48^3,
registered reference, <=5% same metric.
### 15.3 Cylinder (Tier C): D=1,R=0.5, axis || z, centre (0,0) all z;
x[-5,16], y[-5,5], Lz=1. Faces: x_min(x=-5) uniform inflow (1,0,0);
x_max(x=16) convective outlet; y_min/y_max slip; z per. Re_D=100;
t_end=160 D/U_inf; base dx=dy=D/20, dz=Lz/8 (420x200x8) + one-seed D/28
sensitivity. u_base: uniform-flow face values, solid faces 0, x_min reset
to U_inf, project, x_min reset again. Perturbation: PCG64(seed) normals
per A-component, (I-L_c)^-1 by exactly 20 Jacobi iters, discrete curl to
faces, rescale RMS cell-centred =1e-3 U_inf, add, project, reset x_min.
Seeds {0,1,2,3,4}. Outlet: c_out*=c_out^n-(U_conv dt/dx)(c_out^n-c_in^n),
U_conv=U_inf, c_in = adjacent interior (matching indices), begin-of-step
values; explicit-ref: after explicit predictor; ab2-cn: after Helmholtz
predictor. Post-correction: uniform shift on outlet normal faces only ->
net boundary flux 0 to 1e-12, logged. Surface: per z-layer, SDF sign
changes on cell edges -> linear-interp. intersections -> segments; area=
length*dz; midpoint=endpoint mean; normal=normalized SDF gradient at
midpoint (solid->fluid); phi trilinear (ghost phi = image-point phi,
zero-normal-gradient); vel gradient = linear least-squares over fluid+
ghost centres within 1.5max(dx,dy) (rank-deficient -> explicit failure).
t=-p_phys n + mu(grad u+grad u^T)n, p_phys=rho phi; integrate all
segments/layers. Cd=Fx/(.5 rho U_inf^2 D Lz), Cl likewise. St: dominant
FFT peak of Cl(t) + parabolic interp.; zero-crossing cross-check.
Average [50,t_end] D/U_inf; >=10 complete Cl cycles required (<10 ->
insufficient averaging S2, never silently extend); judged on 5-seed mean;
std(St)>0.01 flagged. PILOT FIRST (SYS-GEOM-04: wall time, steps/s,
5-seed projection): over Release budget -> M4 blocked S2 pending ADR;
pilot never loosens gate/grid/window.

## 16. Test Catalogue (ID: test -> expected)
M0/PR Operators: OP-01 div-grad/curl-grad/adjointness ->1e-11. OP-02
direct vs assembled Laplacian ->1e-11. OP-03 BC matrix -> normal exact +
Annex E reconstruction pins. OP-04 inflow-no-outlet, invalid direct (incl.
Dirichlet axis) -> explicit reject. OP-05 each Annex A pair vs assembled
->1e-11. OP-06 skew-symmetry -><=1e-11. OP-07 Annex E manufactured linear
tangential field (no-slip/moving/slip) ->1e-12. POIS-01 enclosed box ->
mean-zero phi/component. POIS-02 incompatible RHS incl. B_c fail ->
detected. POIS-03 direct vs PCG ->1e-10. POIS-04 forced PCG non-conv. ->
step rejected, ckpt intact. POIS-05 two Tier B components -> per-comp
gauge/compat. MMS-02, MMS-03 -> S14 gates.
M1 Solver: MMS-01, MMS-04 -> S13 temporal/spatial gates. TIME-01 S5.6
bootstrap (stage pressure, history) correct. TIME-02 mid-segment CFL ->
no step, halve/restart, fail after 3. TIME-03 zero-vel -> dt fallback+
warning. TIME-04 restart w/o history -> S5.6+log. TIME-05 landing step
-> exact t, flush, logged. BENCH-01..06: S15 gates; BENCH-05 Ghia metric
= hand value; BENCH-06 registry IDs/files/provenance/hash valid pre-solve.
Invariants: INV-01 planted div+wall -> both detected. INV-02 U_ref
fallback, no div0. INV-03 NaN -> boundary abort, ckpt flush, diverged.
INV-04 diagnostics logged, not gate. INV-05 zero-init driven -> KE_bound
from forcing.
Config/Ser/Restart (M0 subset, M2): CFG-01 each required field omitted +
unknown top field -> reject. CFG-02 bad fixed dt/missing budget ->
reject pre-allocation. SER-01 HDF5 round-trip identical. SER-02 mid-write
fail -> prior intact, run continues. SER-03 /fields/p != /checkpoint/phi
-> S1 on load. SER-04 schemas+golden: valid pass, invalid reject w/ reason.
SER-05 STL cube+empty mask: counts/area analytic; no trimesh -> explicit
fail. CKPT-01 restart w/ history -> matches uninterrupted to solver tol.
CKPT-02 missing manifest -> absent. CKPT-03 major/minor mismatch ->
error/migrator. CKPT-04 .tmp crash + scheme mismatch -> ignored/rejected.
CKPT-05 restart precedence + t_end extension -> S7.5 rules, parent hashes.
DOC-01 canonical SPEC vs ADR annexes vs generated test extract -> no
normative divergence.
AI/Sandbox M3: MUT-01 invalid mu/rho/nu/CFL/schema/JSON/whitelist ->
reject+reason. MUT-02 successive +20% -> vs original baseline. MUT-03
refinement caps + .5 tie -> correct rounding, pre-solve reject. MUT-04
undeclared boundary mutation -> reject. MUT-05 baseline missing/hash ->
fail closed. AI-01 3 queued -> sequential order. AI-02 cancel -> boundary,
ckpt, no orphans. AI-03 probe corner/out-of-range -> [k,j,i], reject not
clip. AI-04 planted invariant violation -> acceptance blocked. AI-05
duplicate id/overflow/concurrent callers -> cached dup, reject, solver-
thread only. SBX-01 validation >60s -> child killed, host+solve
unaffected. SBX-02 traversal/injected/oversized -> blocked+logged.
SBX-03 Docker cavity Re=1000 cycle -> unattended completion. SBX-04
Docker inspection -> S8.4 settings + real digests.
Geom/Features: GEOM-01 SDF analytic. GEOM-02 Tier B cyl diagnostic only.
GEOM-03 Tier C 5-seed ab2-cn -> Cd/St (if binding). GEOM-04 pilot ->
projection reported first. GEOM-05 Tier A shear Poiseuille -> <3e-2.
GEOM-06 Tier C ghost manufactured linear field -> analytic recovered.
Non-functional M5: PERF-01 S10 formula, excess refused pre-allocation.
PERF-02 Release <8h or S2 items named. PERF-03 (M1) cost pilots: steps/s
+ Release projections w/ assumptions. REPRO-01 same config+seed -> solver
tol. OBS-01 log fields present. OBS-02 frozen events only; lineage hash
chain unbroken. SENS-01 CFL .3/.5/.7, rtol 1e-6/1e-8/1e-10, both schemes
-> JSON, labelled sensitivity/non-production.

## 17. Failure Modes (failure -> behaviour)
Pressure non-conv: reject step, failed_pressure, keep ckpt. Helmholtz:
same + helmholtz_nonconvergence. NaN/Inf: boundary abort, flush ckpt,
diverged. CFL: no step, abort/halve/restore/flush; exhausted ->
diverged/cfl_halving_exhausted. Steady not reached: diverged/
steady_not_converged. HDF5 write: ERROR, prior intact, continue. Ckpt
write: ERROR, no abort, prior valid. Ckpt phi mismatch: S1, unused.
Crash: manifest crashed+detail+traceback, ckpt resumable. Schema:
migrator (supported minor) / explicit error (major). Baseline missing/
hash: fail closed. Validation timeout: kill child only, queue advances.
Validator crash: reject mutation, queue advances. Control queue full:
reject request. Duplicate request: cached response. Cancel: boundary,
final ckpt, no zombies. Sandbox attack: block+log. Unsupported config:
explicit reject. Incompatible RHS: S4.5 failure. Tier C reconstruction:
explicit failure, no silent downgrade. Docker digest missing: M3 blocked.

## 18. Builder Instructions
Order: schemas/golden subset -> solver core (grid, Annex A/E operators,
pressure, projection, invariants) -> MMS/operator tests -> time schemes
-> benchmarks -> serialization/checkpoint/logging/STL -> AI validator/
queue/control -> sandbox -> Tier B/C -> hardening. Test-first per phase;
stop at each exit gate; do not start next phase early. Forbidden:
float32 solver paths, solver import of extras/sympy, silent fallbacks,
test-adjustable tolerances, regenerating references in gated tests,
invented Docker digests (record real ones), editing generated derivatives
instead of docs/SPEC.md. Definition of done (each phase): all exit-gate
tests green in assigned CI tier, ruff+mypy clean, manifest/log/schema
conformance tests pass, PROVENANCE+hashes verified, results committed
with config hash, seed, and image/lock digests where applicable.

## 19. Status
ADR-001..007 incorporated; B-01..B-07, M-01..M-12, F-01..F-12, N-01..N-04,
R-01..R-03 closed. Code: M0 only. Tests executed: M0 exit-gate subset
green on Python 3.12 (dev runner; reference-runner evidence pending).
M1+ numerical evidence begins only after a separate RS instruction.

## 20. Traceability (issue -> resolution -> tests)
Rhie-Chow/MAC -> removed -> OP-01/02. AMG -> direct+PCG/PyAMG ->
POIS-01..05. SDF coupling -> Tiers A/B/C -> GEOM-01..06. Benchmarks ->
frozen sheets+registry -> BENCH-01..06. CI feasibility -> tiers+pilots ->
PERF-01..03. Invariants -> S6 formulas -> INV-01..05. Contracts ->
schemas+golden+atomic ckpt -> CFG/SER/CKPT. Sandbox -> validator child+
Docker -> SBX-01..04. MMS eigenvalue -> -3, exp(-3 nu t) -> MMS-01.
Staggered BC -> Annex E -> OP-03/07. Memory -> 240 B/cell,
budget required -> CFG-02, PERF-01. Skew product -> face inner
product (ADR-006) -> OP-06. Tangential gate -> removed (ADR-007).

## Annex A — Pressure Laplacian & Transforms
Row (p_{i-1}-2p_i+p_{i+1})/h^2. Ghost rules: Neumann p_g=p_i; Dirichlet
(face) p_g=-p_i; periodic wrap. Non-homog. via RHS.
| Faces | Direct | lambda_m (m=0..N-1) |
| Periodic | FFT | -(2-2cos(2pi m/N))/h^2 |
| Neumann-Neumann | DCT-II/III ortho | -(2-2cos(pi m/N))/h^2 (m=0 null) |
| Dirichlet-Dirichlet | none, PCG | -(2-2cos(pi(m+1)/N))/h^2 |
| Neumann-Dirichlet / Dirichlet-Neumann | none, PCG | -(2-2cos(pi(2m+1)/(2N)))/h^2 |
3D lambda = sum of axes. Direct-eligible: periodic or Neumann-Neumann,
face-uniform only.

## Annex E — Staggered Boundary Rules (normative)
Normal component at a wall: stored face, enforced directly; pressure
ghost gives zero correction gradient; post-correction reset only
prescribed faces. Tangential component: nearest stored value c0 at
h_a/2 inside, next inward c1. Dirichlet wall U_b: c_g=2U_b-c0,
wall value .5(c_g+c0)=U_b. Neumann dc/dn=g_b (outward n): c_g=c0+h_a*g_b
(slip: g_b=0, c_g=c0). d2c/da2=(c_1-2c_0+c_g)/h_a^2 -> Dirichlet
(c_1-3c_0+2U_b)/h_a^2; homog. Neumann (c_1-c_0)/h_a^2. Same c_g in
diffusion/Helmholtz rows, convection interp., cell-centred reconstruction,
wall gradients/shear. No-slip: tangential Dirichlet 0. Moving wall: U_b =
prescribed component. Slip: normal 0 + tangential Neumann. Periodic: wrap.
Invariants test stored normal faces at 1e-12 (ADR-007: tangential
reconstruction is operator machinery verified by OP-07, not a runtime
gate); never index tangential as stored on wall. Tier B solid
faces: stored component set 0, fluid-solid faces closed to pressure flux;
Tier C adds S3.4; Annex E does not replace Tier B/C solid treatment.

## Annex G — Golden Configurations (builder must ship these + invalid set)
G-01 periodic MMS (M0): [0,2pi]^3, 8^3/16^3/32^3, rho=1, mu=0.1,
periodic all faces, geometry none, init named_analytic "mms_b1",
body_force manufactured "mms_b1" (B2/B4 as applicable), ab2-cn +
explicit-ref variants, pressure auto, q_threshold=1.0, probes [[0,0,0],
[Nx-1,Ny-1,Nz-1]], seed 12345, max_cells/memory sized to grid.
G-02 Poiseuille (S15.1 exactly; benchmark_id="poiseuille",
characteristics{characteristic_velocity:1, forcing_velocity:1,
ke_bound:null}, outputs snapshot_interval_steps=0).
G-03 Quasi-2D cavity (S15.2; run_mode steady, residual_tolerance 1e-6,
sustain 100; characteristics{U_force=lid 1}).
G-04 Invalid set (each must reject with stated reason): missing
memory_budget_bytes; supplied dx; nu field; mu=0; cfl_target=1.5;
unknown top-level field; inflow without outlet; method=direct with
Dirichlet pressure axis; BDF2 scheme; restart+mutation combined.

## Annexes C/D/F/H/I — ADR Summaries (signed files control history)
ADR-003 (2.1): kinematic pressure, BC matrix, rotational ab2-cn,
checkpoints, schema 1.1.0. ADR-004 (2.2): MMS -3 fix, Poiseuille/cylinder
freezing, pre-M0 gaps. ADR-005 (2.3): MMS phase split, Annex E, executable
contracts/schemas, memory fix, cylinder/Tier C completion, STL, canonical
artefact, bootstrap/restart/API/Docker/registry/cost-pilot/event-taxonomy
completion. ADR-006 (H): skew-symmetry inner product corrected from
cell-centred to face product; OP-06 repointed; no gate loosened.
ADR-007 (I): SYS-INV-06 removed (1e-12 tangential invariant
unimplementable); Annex E machinery covered by OP-07.
ADR-008 (M1): MMS-04 self-convergence; BENCH-01 gate Ny=64; GEOM-05 3%; BENCH-02 RMS metric.
ADR-001..007 loosened no gate; ADR-008 reconciles four M1 gates to measured limits per RS direction.