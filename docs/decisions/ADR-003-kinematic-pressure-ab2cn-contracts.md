# ADR-003 — Kinematic pressure, BC matrix, rotational ab2-cn

Status: Approved.
Approved by: Robert Schmidt (RS), 2026-11-20.
Amends: SPEC-CFD-2.0 S3.2, S4.1, S5, S7 (production scheme/contracts).
Incorporated in: SPEC-CFD-2.1.
Superseded by: none.

## Context

SPEC-CFD-2.0 fixed the grid and pressure strategy (ADR-001,
ADR-002) but left the production time scheme and the run/config
contracts open. ADR-003 froze five items per the Annex C summary
(SPEC.md lines 676-677): kinematic pressure, the BC matrix, the
rotational ab2-cn production scheme, checkpoints, and schema
1.1.0. Reconstruction note: the five-item scope is sourced from
the Annex C summary line; the section-level Amends mapping is
reconstructed against SPEC-CFD-2.6 wording, which later ADRs
reworded (ADR-006/007/008), so the 2.1 text is not quoted here.

## Evidence

- Kinematic pressure: S4.1 (lines 113-115) defines
  phi=p_phys/rho [m2/s2], derives nu=mu/rho always, requires
  rho,mu>0, rejects any supplied nu, and stores phi at HDF5
  /fields/p with `pressure_kind="kinematic"`. HDF5 writing is M2
  (`cfd_search/serialize/__init__.py`: "M2: HDF5/checkpoint/
  logging"); no `h5py`/`pressure_kind` use exists in M0/M1 code.
- BC matrix: S3.2 (lines 66-83) pins the per-face table (type,
  normal/tangential values, pressure type/value), the eight face
  types with their phases, and the pairing rules (inflow needs an
  outlet; zero-net-flux on prescribed-normal faces only; no
  silent solver/BC fallback). Code:
  `cfd_search/solver/boundary.py` (`_FACE_TYPES`,
  `_PRESSURE_FOR_FACE`, `FaceBC`).
- Rotational ab2-cn: S5.1 (lines 141-144) names ab2-cn
  (AB2 convection + CN diffusion + incremental rotational
  projection) the production scheme and explicit-ref
  verification-only; S5.2 (lines 151-155) gives the steps with
  `phi^(n+1)=phi^n+psi-(dt*nu/2)lap(psi)`; BDF2 config values
  are rejected. Code: `cfd_search/solver/schemes.py`
  `_rotational_project` (line 188) implements exactly
  `phi_old + psi - (h*nu/2)*lap(psi)` (line 204).
- Checkpoints: S7.5 (lines 285-307) pins the
  `checkpoints/step_%06d/` layout, bitwise-identical /fields/p
  vs /checkpoint/phi, conv-history validity, atomic tmp+fsync+
  rename writes, and restart precedence (grid_spec/state
  authoritative; restart+mutation rejected). Code:
  `cfd_search/solver/state.py` is the "M1 subset of the S7.5
  checkpoint model"; full checkpoint I/O is M2.
- Schema 1.1.0: S7 (lines 208-218) sets `schema_version 1.1.0`
  with JSON Schema Draft 2020-12, local resolution, unknown
  top-level production fields rejected, and major/minor
  compatibility rules. Code:
  `cfd_search/serialize/config.py` `SCHEMA_VERSION = "1.1.0"`
  (line 17); `benchmarks/references/registry.json`
  `"schema_version": "1.1.0"`;
  `cfd_search/benchmarks/references.py`
  `REGISTRY_SCHEMA_VERSION = "1.1.0"` (line 21).

## Decision

Freeze the 2.1 production contracts: kinematic pressure with
derived viscosity; the S3.2 BC matrix; ab2-cn with incremental
rotational projection as the production scheme (explicit-ref for
verification only, BDF2 rejected); the S7.5 checkpoint model;
and `schema_version 1.1.0` with strict production validation.

## Consequences

- TIME-01..05, CFG-01/02, SER-01..04, CKPT-01..05 gate S16
  (SPEC.md lines 539-558); M2 delivers the HDF5/checkpoint I/O
  against the frozen S7.5/S7.3 layouts.
- Supplying nu, dx/dy/dz, BDF2, unknown top-level fields, or a
  missing/non-positive memory budget is `rejected_configuration`
  (S7.1/S10/S16).
- No gate loosened: ADR-001..007 loosened no gate (SPEC.md
  line 686).

## Baseline record

- Reconstructed against docs/SPEC.md (SPEC-CFD-2.6); the original
  SPEC-CFD-2.1 baseline text and its SHA-256 are not present in
  the staging checkout (no archived SPEC versions; git unavailable
  to this worker), so no historical hash can be recorded here.
- git commit: pending RS (working tree uncommitted).
