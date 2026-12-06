# Lessons learned — M4 + backlog build session (2026-11-22)

Session scope: M4 Solids implementation (Tier B/C, cylinder S15.3,
GEOM-01/02/04/06), M4 close-out, then all 5 remaining backlog items
(M5 hardening, ADR-010/011 approvals, TGV verification + ADR-012,
ADR-001/002 review, Linux reference). Final state: 389 tests green
+ 1 skip by design, all static gates clean, two ADRs approved, one
decision (TGV accept/reject) left to RS.

## What went well

### 1. Pilot-first discipline prevented a 1364-hour mistake
The SPEC's exit order (GEOM-04 pilot reported FIRST, GEOM-03 only if
binding) was followed literally: a 2-step scratch probe, then the
formal 21-step pilot, then the binding decision — before any campaign
work. The projection (1364 h vs 8 h) killed GEOM-03 on evidence, and
no release-scale compute was ever spent. Lesson: staged cost probes
with hard stop rules beat optimism; run the cheapest discriminating
experiment first.

### 2. SPEC defects were converted to ADRs with measurements, not workarounds
Two genuine specification defects surfaced, both handled the M1/ADR-008
way (measure → record → reconcile, never silently loosen):
- S15.3 outlet vs S6 div gate jointly infeasible as written
  (projection keeps uniform div = net/V; measured step-1 div 2.8e-4
  vs 1e-6 gate) → ADR-010, implemented as the standard
  pre-projection flux adjustment with the formula, shift, and gate
  untouched, flagged pending until RS approved.
- GEOM-03 campaign 170x over budget → ADR-011 (not binding).
In both cases the code kept the SPEC's numbers bit-identical and the
deviation was isolated, commented, and approved — not smeared.

### 3. Test rigor caught real bugs, including in the tests themselves
- Trilinear stencil bug (`kept > 0` with zero total weight → NaN
  instead of raising) found by a failure-mode test, fixed by
  raising on zero total.
- Seam-averaging omission broke S4.5 telescoping (B_c mismatch);
  fixed in the perturbation constructor.
- S15.3 init enforced faces only after projecting; the div jump
  (8.7e-3 at a slip wall) exposed the ordering bug.
- Three vacuous/weak tests were caught on review and fixed before
  they could fossilize: REPRO on a zero field (now MMS-forced,
  asserts non-triviality), SENS-01's CFL leg on fixed-dt goldens
  (now computed dt + a guard asserting step counts vary), and the
  TGV monotone check tripping on a halving-restore time rewind
  (+19% artifact; gate now measures the accepted trajectory).
Lesson: every new test earned a "how could this pass while broken?"
read, and three of them failed that read.

### 4. A red herring was resolved by evidence, not reverted in panic
When SENS-01 failed under pytest but passed standalone, the cause
looked environmental (caching, install shadowing) but measured out
as physics: explicit-ref hits the 0.9·dt_diffusion cap at all three
SPEC-pinned CFLs (18 steps each), while ab2-cn varies (17/11/8).
The guard was corrected to assert what is actually guaranteed
(ab2-cn varies; explicit-ref monotone) instead of weakening the suite.

### 5. Recovery from self-inflicted damage was fast and complete
- A same-path read/write one-liner emptied 7 solver files; all were
  restored byte-identical from git within minutes and the swap was
  redone safely (read-all-then-write-all, bytes).
- Whole-tree `ruff format` rewrote the hashed TGV generator block in
  PROVENANCE_TGV.md; caught by the extraction hash check, reverted,
  hash re-verified exact, file now format-excluded with rationale.
Lesson: hash-pinned evidence + git + re-verification made both
incidents recoverable; neither left residue (verified by diff).

### 6. Long runs were parallelized with light work, never idle-waited
Six background runs (probe, GEOM-02/04, nightly remainder, SENS-01,
TGV repro + dry-run, full nightly, container suite) overlapped with
report drafting, ADR writing, code review, and CPU-light verification.
Session wall time stayed productive throughout.

### 7. Conservative judgment where precision didn't matter
- The pilot projection used measured (halving-depressed) dt and rate,
  overstating cost — the correct direction for a never-loosen pilot,
  and the 170x margin made refinement pointless.
- The Linux container run reused the final PR set (371 = 371) rather
  than rebuilding the image for nightly-only file additions.
- Small-grid Tier B/C runs validated the full coupling stack before
  any full-grid spend.

## What could be improved

### 1. Do the discrete math on paper before implementing novel couplings
The S15.3/post-shift/div-gate infeasibility was found empirically
(after building the whole outlet path) rather than by analysis:
mean-subtraction + post-only shift cannot clear uniform div, which
is provable in five lines. Pre-implementation analysis of each new
numerical coupling (what is the discrete steady state? where does
the residual live?) would have surfaced ADR-010 a day earlier and
shaped the design from the start.

### 2. Scope formatting to touched files plus explicit backlog items
`ruff format .` rewrote 8 files outside the task (including evidence
with a hash chain). It happened to also close a listed backlog item,
but the PROVENANCE incident shows whole-tree cosmetic passes are
risky. Rule going forward: format only files the task touches, and
treat evidence/provenance files as byte-frozen (now enforced by the
pyproject exclusion).

### 3. Never open the same path for reading and writing in one expression
The 7-file truncation came from `open(p,'wb').write(open(p,'rb')...)`.
Same-path read-modify-write must always be separate statements (or
left to the file-editing tools). The byte-replacement redo was safe;
the lesson is to default to it.

### 4. Write probe scripts to files instead of fighting shell quoting
Multiple PowerShell `python -c` invocations failed on nested quoting
before falling back to TEMP script files, which worked every time.
Quoting-heavy probes should go straight to files.

### 5. Don't write verification claims before the evidence lands
The M4 report briefly claimed nightly results while 12 tests were
still running. It verified green, but the ordering was wrong: reports
should gain a claim only after its check completes. (All final claims
in M4/M5-REPORT.md, RELEASE.md, and STATUS-REPORT.md were re-checked
against observed outputs at close-out.)

### 6. First-attempt test strength
Three tests shipped weak and were fixed on self-review (vacuous REPRO,
fixed-dt SENS, rewind-naive monotone). The review step worked, but
each cost a run cycle. A pre-submit checklist per test — non-trivial
input asserted, negative path covered, determinism/flakiness
considered — would catch most of these before execution.

### 7. Environment/tooling friction to smooth out
- `muse.search` silently returns nothing outside the workspace root;
  ripgrep-via-shell became the fallback. Worth a deflake or a loud
  error.
- pytest output through `Select-Object -Last N` buffers until process
  exit, so background runs show no progress; long suites should log
  to a file (then tail the file) when progress visibility matters.

## Carry-forward checklist

1. Paper math first for new numerical couplings; record it in the ADR.
2. Format/retouch only touched files; evidence files stay byte-frozen.
3. Separate statements (or edit tools) for every read-modify-write.
4. Probe scripts to files, not quoted one-liners.
5. Claims enter reports only after their checks complete.
6. Every new test gets the vacuity/negativity/determinism read.
7. Long background suites log to a file for progress visibility.
