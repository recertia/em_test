# M3 AI loop — completion report (2026-11-22)

Scope: S8 (mutations, control API, trust boundary, Docker). Exit:
SYS-MUT-*, SYS-AI-*, SYS-SBX-*.

## Artefacts

- `cfd_search/ai/`: `mutations` (validate/apply/FIFO queue/acceptance/
  lineage/baseline loading), `control` (in-process queue + solver-side
  serving + runner boundary poll), `sandbox` (disposable validator
  child, 60 s wall clock, bounded capture), `validator` (child
  entrypoint: `validate` + `cycle`).
- `schemas/`: `mutation`, `control_request`, `control_response` + examples.
- Runner: `boundary_hook` polled between steps; final checkpoint flush
  on cancel. Driver: mutated runs record the ORIGINAL baseline hash +
  `mutation_log_ref`.
- `sandbox/Dockerfile` (ENTRYPOINT = fixed validator command, exec form,
  no shell) + `.dockerignore` + `sandbox/image.lock.json` with real
  digests (base `sha256:935c3c5b…c9fc03df`, built `sha256:cb9db7d9…09ee780`).

## Verification

- Full suite: 314 non-nightly green (incl. SBX-03/04) + 12 nightly
  green (11 M1 + 60 s SBX-01 wall clock).
- Gates: `ruff check` clean, `mypy --strict` clean (74 files).
- SBX-03: 32^3 lid-driven cavity Re=1000 mutation cycle completes
  unattended in-container (exit 0, verdict/run/acceptance all green).
- SBX-04: container inspection matches every S8.4 setting (network
  none, read-only rootfs, tmpfs /tmp+/output, 4 CPU/8 GiB/pids 256,
  non-root, cap-drop ALL, no-new-privileges, fixed entrypoint, env
  allowlist); lock digests equal the real image Id and the pulled
  base RepoDigest.

## Decisions and findings

- Nonzero outlet-pressure mutations reject with
  `outlet_pressure_requires_m4`: M0 config rules are homogeneous-only,
  so no nonzero outlet value could ever apply pre-M4 (fail closed with
  a clear reason instead of accept-then-crash).
- `docker cp` cannot read tmpfs mounts by design, so SBX-03 asserts the
  cycle over stdout (summary carries verdict/run/acceptance); file
  artefacts are proven by the local cycle test on identical code.
- Base tag moved between the M2 digest recording and the M3 build;
  Dockerfile + lock re-pinned to the current digest and rebuilt.
- Docker Desktop file sharing denies binds of fresh pytest tmp trees;
  SBX inputs use a stable side dir (cleaned at teardown).
- Control duplicates chain in-flight futures (status=duplicate, served
  once); snapshot `size_limit` flag appears only when fields were
  requested but oversized; every response self-validates against its
  schema; queue-full/overflow rejects are never cached as duplicates.

## Assumptions and residual risks

- Rebuilding the image changes its Id: update `image.lock.json`
  (SBX-04 fails loudly otherwise, like any golden).
- No CI; all evidence from the Windows dev box (Linux reference
  pending). M4 entry (M1-M3 pass) is met.
