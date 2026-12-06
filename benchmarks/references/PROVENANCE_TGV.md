# Provenance: TAYLOR_GREEN_RE100_REFERENCE

Dataset: `tgv_re100_ke.csv` (101 rows: mean kinetic energy + dissipation,
t = 0.0..10.0 in steps of 0.1, plus exact gate rows at t = 5 and t = 10).
Benchmark: TGV (SPEC S15.1 TGV paragraph, SPEC.md L493-494: periodic [0, 2pi]^3, IC
u = sin x cos y cos z / v = -cos x sin y cos z / w = 0, nu = 0.01,
Re = U0 L / nu = 100; gate: KE within 3% of approved reference at
t = 5, 10 plus monotone decay).

Status: NO externally published, triple-verifiable KE(5)/KE(10) source was
found. The shipped CSV is a COMPUTED FALLBACK (dealiased pseudo-spectral
DNS, verified below), proposed for RS approval as a labelled fallback per
SPEC S12/S15 ("unsourceable -> S15 labelled fallback, never called external
validation").

## 1. External-source search (2026-11-21, all retrievals this date)

Target: published high-resolution 3D TGV kinetic-energy values at Re = 100
(SPEC nondimensionalization U0 = L = 1, nu = 0.01, E(0) = 0.125 exactly),
with KE at t = 5 and t = 10 transcribable digit-for-digit from >= 3
independent sources (Ghia-draft rigor bar).

### 1a. Brachet et al. (1983) — plots only, no tables

Brachet, Meiron, Orszag, Nickel, Morf & Frisch, "Small-scale structure of
the Taylor-Green vortex", J. Fluid Mech. 130:411-452.
DOI 10.1017/S0022112083001159X.

- Reynolds definition matches SPEC: R = 1/nu with order-unity initial
  length/velocity scales (confirmed via Frisch et al. 1984 companion text:
  "The Reynolds number is R = 1/v ..."; viscous runs span 100 < R < 3000).
- Data form: dissipation-rate curves e(t) = 2 f~(t)/R plotted vs t
  (Fig. 4 of the companion paper; spectra/figures in JFM). No tabulated
  KE(t) or eps(t) values at any R. Digit-for-digit transcription impossible.
- Retrieval attempts 2026-11-21: author PDF
  (http://www.lps.ens.fr/~brachet/files/Publications_&_Reprints_files/TG_MIT.pdf)
  unreachable from this runner (connection timeout); abstract/metadata
  verified via Cambridge Core
  (https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/smallscale-structure-of-the-taylorgreen-vortex/5C32D7A4CDF8E2A200FF62A046BC2F5B)
  and the JSP companion PDF mirror
  (http://www.electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Statistical%20Physics/1984%20Vol.34/5-6/1049-1063.pdf).
- Companion: Frisch, Brachet, Meiron, Nickel, Orszag & Morf, "The
  Taylor-Green vortex and fully developed turbulence", J. Stat. Phys.
  34:1049-1063 (1984). Same verdict: figures only.

### 1b. van Rees et al. (2011) — wrong Reynolds number

van Rees, Leonard, Pullin & Koumoutsakos, "A comparison of vortex and
pseudo-spectral methods for the simulation of periodic vortical flows at
high Reynolds numbers", J. Comput. Phys. 230:2794-2805.
DOI 10.1016/j.jcp.2010.11.048. PDF verified at
https://scholar.harvard.edu/sites/scholar.harvard.edu/files/wimvanrees/files/rees2011.pdf.

- TGV reference run at Re_Gamma = 1600 only (Fig. 2, dissipation vs t).
  No Re = 100 data. Not usable for the S15.1 gate (3% band around a
  Re = 1600 curve would not validate a Re = 100 run).
- Same verdict for the derived Re = 1600 downloadable datasets:
  HiOCFD spectral_Re1600_512.gdiag (cfd.ku.edu), Southampton OpenSBLI
  256.dat/512.dat (https://eprints.soton.ac.uk/401892/), NASA C3.3 workshop
  data. All Re = 1600; excluded by Reynolds mismatch.

### 1c. Johns Hopkins Turbulence Database — no decaying-TGV dataset

JHTDB portal https://turbulence.pha.jhu.edu/ hosts forced isotropic
turbulence (1024^3), MHD, channel, mixing/HBDT, and boundary-layer
datasets. The only Taylor-Green entry is a Taylor-Green *stirring force*
in the forced-MHD dataset (README-MHD: "external stirring force was a
Taylor-Green flow ... applied at modes kf = 2"), a different flow from the
decaying S15.1 TGV. No KE(t) reference for the S15.1 initial/boundary
value problem exists there. Verified via dataset listing + README-MHD
(https://test.turbulence.pha.jhu.edu/docs/README-MHD.pdf), 2026-11-21.

### 1d. Fehn et al. (2022) — plots only

Fehn, Kronbichler, Munch & Wall, "Numerical evidence of anomalous energy
dissipation in incompressible Euler flows", J. Fluid Mech. 932:A40.
DOI 10.1017/jfm.2021.1003. Preprint https://arxiv.org/abs/2007.01656.

- Fig. 1 shows KE(t) and dissipation for Re = 100..3200 + inviscid,
  including 64^3/128^3 curves at Re = 100. Figure only; no data-availability
  statement or downloadable tables found. Cannot triple-verify digits.
- Useful as a qualitative anchor only (see S3).

### 1e. Other Re = 100 3D-TGV publications — all figures only

- Elizarova et al., "Numerical Modeling of the Taylor-Green Vortex Decay
  in Laminar and Turbulent Regimes", Scientific Visualization 6(2), 2014
  (http://www.sv-journal.org/2014-2/01/en/index.php?lang=ru): Re = 100/280/
  1600 dissipation/energy profiles, figures only. Text notes (plot-level)
  that peak dissipation at Re = 100 occurs near t = 4.5.
- Dorodnicyn et al., "Simulation of the Taylor-Green Vortex Decay Using
  the DRP Schemes", CEAA2014
  (https://ceaa-w.imamod.ru/2014/files/ceaa2014.pdfs/CEAA2014_3_4.3_Dorodnicyn.pdf):
  3D TGV at Re = 100 and Re = 1600, figures only.
- TUM dissertation excerpt (https://mediatum.ub.tum.de/doc/1360487/978874575863.pdf):
  3D TGV "for different Reynolds numbers in the range Re = 100-3000",
  dissipation figures only.
- arXiv:2303.11983 (Lagrangian 3D TGV at Re = 100, 200): dissipation
  figures compared against Brachet; download from this runner failed
  (connection reset); search-extracted text confirms figure-level
  comparison only.
- TSFP 2013 HOM1D "Long-time evolution of the incompressible Taylor-Green
  vortex" (http://www.tsfp-conference.org/proceedings/2013/v3/hom1d.pdf):
  KE figures at several Re incl. 100; figures only.

### 1f. Theses / books / code examples — no transcribable tables found

- Iowa State thesis "A study of the alias-free spectral method applied to
  the Taylor-Green vortex field" (Re = 100/300 results;
  https://dr.lib.iastate.edu/entities/publication/930fd30c-e78d-497b-b64c-7a44292905c4):
  record page fetch blocked from this runner; abstract advertises
  mean-square-quantity comparisons, not digit tables. Single source at best;
  insufficient for the triple-verification bar even if tabulated.
- Spectral-methods textbooks (Canuto et al. 2007; Peyret; Deville et al.)
  show TGV velocity contours/plots, not Re = 100 KE tables.
- Open-code TGV examples (SpectralDNS, Dedalus, Nektar++, Basilisk) ship
  Re = 1600 plots or 2D analytic cases, not citable Re = 100 references.

### Conclusion of the external search

No published source tabulates 3D TGV mean kinetic energy (or dissipation)
at Re = 100 with digit-level values at t = 5, 10, let alone three mutually
independent transcriptions. The community standard for this regime is
figure-level comparison (dissipation curves) or code-to-code comparison
against a refined self-computed solution. Per SPEC S12, the dataset is
therefore tendered as a COMPUTED FALLBACK with full generation procedure
and internal verification below — never as external validation.

## 2. Fallback generation procedure (reproducible)

Method: Fourier pseudo-spectral DNS of the incompressible Navier-Stokes
equations on [0, 2pi]^3, 2/3-rule (cubic) dealiasing, classical RK4,
float64, divergence-free projection of the nonlinearity each RHS
evaluation, zero-mean enforcement. Two independent nonlinearity
implementations (rotational form and skew-symmetric form) were run to
catch implementation bugs.

Primary run: 128^3, rotational form, dt = 0.02 (500 steps to t = 10;
t = 5/10 land exactly on steps 250/500).
Check runs: 96^3 rotational dt = 0.02; 64^3 rotational dt = 0.02 and
dt = 0.01 (temporal refinement); 64^3 skew-symmetric dt = 0.02
(formulation cross-check); 32^3 rotational smoke run.

Quantities: E(t) = mean(0.5*(u^2+v^2+w^2)) per unit mass over the box
(E(0) = 0.125 exactly for the S15.1 IC); eps(t) = nu*mean(|vorticity|^2),
nu = 0.01. CSV rows every 0.1 in t, full float64 repr.

Generator scripts (exact code used; ruff + mypy-strict clean, see S5):
appended verbatim in S6. Environment: Python 3.12.13, numpy 2.5.5,
Windows x86-64, D:\musetest\.venv. No RNG anywhere (deterministic).

## 3. Verification evidence (observed 2026-11-21, gv_analyze.py + gv_tail.py)

Gate values (128^3 primary, full float64 repr as shipped in the CSV):

- KE(5) = 0.07396285375392336
- KE(10) = 0.026199082333210527
- E(0) = 0.125000000000000 (err 5.55e-17 vs exact 0.125; the CSV row 0
  reads 0.12500000000000006, 1 ULP from the diagnostic FFT roundtrip —
  recorded as computed, never massaged).

Inter-resolution agreement (relative difference vs the 128^3 primary):

| run | t = 5 | t = 10 |
|---|---|---|
| 96^3 rotational, dt = 0.02 (GATED 1e-6) | 2.76e-09 | 6.68e-09 |
| 64^3 rotational, dt = 0.02 (report) | 5.84e-08 | 2.35e-05 |
| 64^3 skew-symmetric, dt = 0.02 (report) | 5.84e-08 | 2.35e-05 |
| 64^3 rotational, dt = 0.01 (report) | 5.82e-08 | 2.35e-05 |

Spectral convergence is clean: the 96^3 -> 128^3 increment changes the
gate values by < 7e-9 relative, ~6 orders of magnitude inside the 3%
S13 band. 64^3 sits 2.4e-5 off at t = 10 (dealias cutoff k = 21 vs 42),
consistent with exponential spectral convergence.

Formulation + temporal independence (same-resolution cross-checks):

- skew-symmetric vs rotational at 64^3: 0.00e+00 (t = 5), 1.32e-16
  (t = 10) — bitwise agreement of two independent nonlinearity codes.
- dt = 0.01 vs dt = 0.02 at 64^3: 1.47e-10 (t = 5), 1.32e-10
  (t = 10) — RK4 temporal error negligible at the production dt.

Per-run invariants (every run: 128/96/64/skew/dt-half):

- Energy budget max|dE/dt + eps|/eps = 1.40e-05 at dt = 0.02 and
  3.52e-06 at dt = 0.01; the exact 4x scaling with dt-halving proves the
  residual is the central-difference truncation of the *check*, not a
  physics leak (a real leak would not scale with the check spacing).
- Strictly monotone decay: max per-step E increment -1.06e-04 < 0 on
  all runs (no positive step anywhere in 0..10).
- Divergence-free: max|div u| <= 1.62e-14 (128^3), <= 1.20e-14 (96^3),
  7.08e-15 (64^3 runs).
- Dissipation peak: t = 4.88, eps = 0.012975 (0.02 sampling);
  eps(0) = 0.0075 exactly (nu * 0.75 enstrophy of the IC).

Spectrum tail (gv_tail.py: independent re-integration at 64^3 plus
shell-energy analysis; reproduces the 64^3 gate values to 12 digits via
Parseval, E_spec = 0.073962858071 / 0.026199697573):

- Energy peaks at shell k = 2 (large scales) at both t = 5 and t = 10.
- Cutoff shells carry ~1e-6 of total E (t = 5: k = 19/20/21 at
  1.4e-05/6.0e-06/6.7e-06; t = 10: 2.7e-06/1.6e-06/8.2e-07).
- Tail(k >= 19) = 3.60e-05 (t = 5), 6.13e-06 (t = 10): even 64^3 is
  well resolved; 128^3 (cutoff 42) a fortiori.

Sanity vs the Stokes (pure-diffusion) envelope E_S(t) = 0.125*exp(-0.06t):
E_S(5) = 0.0926, E_S(10) = 0.0686 vs computed 0.0740/0.0262. The faster
decay is the expected 3D vortex-stretching cascade (no cascade exists in
the 2D/Stokes solution); the cascade also explains the dissipation peak
at t ~ 4.9.

Literature anchors (plot-level only — none carries transcribable digits,
recorded here as regime checks, not validation):

- Brachet et al. 1983, Fig. 4 family (100 < R < 3000 dissipation
  curves): low-R curves peak at order-unity times with eps_max ~ 0.01;
  computed eps_max = 0.012975 at t = 4.88 sits in that family.
- Elizarova et al. 2014 (sv-journal): Re = 100 dissipation peak "near
  t = 4.5" from their figure; computed 4.88 — same regime, ~8% off a
  figure reading (their number is eyeballed from a plot, not a table).
- Fehn et al. 2022, Fig. 1: Re = 100 KE curve decays from 0.125
  through ~0.07 at t = 5 toward ~0.03 at t = 10 by figure inspection,
  matching the computed 0.0740/0.0262 within plot-reading error.

## 4. Registry entry + file hashes

- `registry_snippet.json` in this directory is ONE dataset entry in the
  exact `benchmarks/references/registry.json` entry shape (same keys and
  nesting as GHIA1982_RE1000_CENTERLINES; verified key-for-key plus a
  trial `load_registry()` in S5). Intended final CSV path:
  `benchmarks/references/tgv_re100_ke.csv`.
- `tgv_re100_ke.csv` (4923 bytes, LF-only):
  `68244159E9786E93A540E1A641E773022CE6DD4C928D22D0742B6A3740FEF6C2`
- `registry_snippet.json` (1541 bytes, LF-only):
  `9369D43CA82C6DCB69EB5ED40E4F75F0030302BF7FD0B62FED9032A06E072591`
- This file's own hash is recorded in the delivery evidence, not inline
  (a file cannot contain its own hash).
- Scratch run archives (under `_m0_stage/tmp/gv_scratch/`, not shipped):
  rot128.npz `08BF0FC5…DF88`, rot96.npz `BB048326…9870`,
  rot64.npz `63AB0438…5E14B6`, skew64.npz `2C009B1B…38D953`,
  rot64dt.npz `43E901DE…46AC`, smoke32.npz `97C1431A…6A387CB`.

## 5. Tool versions + loader-shape check

- CPython 3.12.13, numpy 2.5.5 (D:\musetest\.venv), ruff 0.17.6,
  mypy 2.4.1. `ruff check --line-length 100 --select E,F,W,I,N,UP` and
  `mypy --strict` both clean on gv_spectral.py, gv_analyze.py,
  gv_tail.py (run from the project root).
- SPEC: docs/SPEC.md SPEC-CFD-2.6.
- Registry-shape check: snippet keys equal the GHIA entry keys exactly;
  a scratch `registry.json` wrapping the snippet plus the CSV at its
  listed relative path passes the real `load_registry()` (ID/file/
  provenance/hash validation) — approval gate untouched (`proposed`;
  `get_approved_dataset` still refuses it, as it must pre-approval).
  NOTE: the shipped CSV shape (`t,KE,dissipation`) is new: the current
  `references.py` parser reads `u`/`v` profiles only, so the gated TGV
  test needs a small loader extension (parent scope; this draft only
  reserves the entry shape + file hash).

## 6. Generator scripts verbatim

SHA-256 (CRLF bytes as run): gv_spectral.py
`08944DD9F9C7F3EFDDA8D6B704A19A7BC12D9B78789771567CE055217B334D7E`
(8904 bytes); gv_analyze.py
`3D2D8C08C6BE0EA1E3F630BCF58F0D638AE0D998CB6BCC26DE836C1A5788997E`
(4436 bytes); gv_tail.py
`98CE501CD32B304756CCA51B30D24D8171411B62521AA1477663510A627D9A6D`
(2777 bytes). Reproduce with:
`gv_spectral.py --n {64,96,128} --dt 0.02 --t-end 10.0` (plus `--form skew`
and `--dt 0.01` variants at 64^3), then `gv_analyze.py rot128.npz rot96.npz
rot64.npz skew64.npz rot64dt.npz --csv tgv_re100_ke.csv --gate rot96`.

### gv_spectral.py

```python
"""Dealiased pseudo-spectral DNS of the 3D Taylor-Green vortex (SPEC S15.1).

Reference-fallback generator: periodic [0, 2pi]^3 box, initial field
u = sin x cos y cos z, v = -cos x sin y cos z, w = 0, nu = 0.01
(Re = U0 L / nu = 100). Rotational or skew-symmetric nonlinearity,
cubic 2/3-rule dealiasing, classical RK4, float64 throughout.
Writes an .npz history of mean kinetic energy E(t), dissipation eps(t)
= nu * mean(|vorticity|^2), and max |div u|.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

NU = 0.01
TWO_PI = 2.0 * np.pi


def build_grids(n: int) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64],
    NDArray[np.float64], NDArray[np.bool_],
]:
    """Return (kx, ky, kz, k2, dealias_mask) on the rfft grid."""
    k1d = np.fft.fftfreq(n, d=1.0 / float(n))
    k1z = np.fft.rfftfreq(n, d=1.0 / float(n))
    kx, ky, kz = np.meshgrid(k1d, k1d, k1z, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    cut = float(n // 3)
    mask = (np.abs(kx) <= cut) & (np.abs(ky) <= cut) & (kz <= cut)
    return kx, ky, kz, k2, mask


def initial_hat(
    n: int, mask: NDArray[np.bool_]
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """Forward-transformed SPEC S15.1 initial field (dealiased)."""
    x = np.arange(n, dtype=np.float64) * (TWO_PI / float(n))
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(xx) * np.cos(yy) * np.cos(zz)
    v = -np.cos(xx) * np.sin(yy) * np.cos(zz)
    w = np.zeros_like(u)
    uh = np.fft.rfftn(u) * mask
    vh = np.fft.rfftn(v) * mask
    wh = np.fft.rfftn(w) * mask
    return uh, vh, wh


def project(
    nh: list[NDArray[np.complex128]],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    kz: NDArray[np.float64],
    k2: NDArray[np.float64],
) -> None:
    """In-place divergence-free projection; kills the k=0 mode."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tmp = (kx * nh[0] + ky * nh[1] + kz * nh[2]) / k2
    phat = np.where(k2 > 0.0, tmp, 0.0)
    nh[0] -= kx * phat
    nh[1] -= ky * phat
    nh[2] -= kz * phat
    nh[0][0, 0, 0] = 0.0
    nh[1][0, 0, 0] = 0.0
    nh[2][0, 0, 0] = 0.0


def rhs_rotational(
    uh: NDArray[np.complex128],
    vh: NDArray[np.complex128],
    wh: NDArray[np.complex128],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    kz: NDArray[np.float64],
    k2: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """RHS with the rotational form -(vorticity x velocity)."""
    uh_m = uh * mask
    vh_m = vh * mask
    wh_m = wh * mask
    n = uh_m.shape[0]
    shape = (n, n, n)
    eye = np.complex128(1.0j)
    oxh = (eye * ky * wh_m - eye * kz * vh_m) * mask
    oyh = (eye * kz * uh_m - eye * kx * wh_m) * mask
    ozh = (eye * kx * vh_m - eye * ky * uh_m) * mask
    u = np.fft.irfftn(uh_m, s=shape, axes=(0, 1, 2))
    v = np.fft.irfftn(vh_m, s=shape, axes=(0, 1, 2))
    w = np.fft.irfftn(wh_m, s=shape, axes=(0, 1, 2))
    ox = np.fft.irfftn(oxh, s=shape, axes=(0, 1, 2))
    oy = np.fft.irfftn(oyh, s=shape, axes=(0, 1, 2))
    oz = np.fft.irfftn(ozh, s=shape, axes=(0, 1, 2))
    nx = -(oy * w - oz * v)
    ny = -(oz * u - ox * w)
    nz = -(ox * v - oy * u)
    nh = [np.fft.rfftn(nx) * mask, np.fft.rfftn(ny) * mask, np.fft.rfftn(nz) * mask]
    project(nh, kx, ky, kz, k2)
    diss = NU * k2
    return nh[0] - diss * uh_m, nh[1] - diss * vh_m, nh[2] - diss * wh_m


def rhs_skew(
    uh: NDArray[np.complex128],
    vh: NDArray[np.complex128],
    wh: NDArray[np.complex128],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    kz: NDArray[np.float64],
    k2: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """RHS with the skew-symmetric form -1/2[div(uu) + (u.grad)u]."""
    uh_m = uh * mask
    vh_m = vh * mask
    wh_m = wh * mask
    n = uh_m.shape[0]
    shape = (n, n, n)
    u = np.fft.irfftn(uh_m, s=shape, axes=(0, 1, 2))
    v = np.fft.irfftn(vh_m, s=shape, axes=(0, 1, 2))
    w = np.fft.irfftn(wh_m, s=shape, axes=(0, 1, 2))
    vel = (u, v, w)
    velh = (uh_m, vh_m, wh_m)
    kk = (kx, ky, kz)
    eye = np.complex128(1.0j)
    div_hat = [np.zeros_like(uh_m) for _ in range(3)]
    for i in range(3):
        for j in range(3):
            fh = np.fft.rfftn(vel[i] * vel[j]) * mask
            div_hat[i] -= eye * kk[j] * fh
    conv = [np.zeros(shape, dtype=np.float64) for _ in range(3)]
    for i in range(3):
        for j in range(3):
            gphys = np.fft.irfftn(eye * kk[j] * velh[i] * mask, s=shape, axes=(0, 1, 2))
            conv[i] += vel[j] * gphys
    nh = [(div_hat[i] - np.fft.rfftn(conv[i]) * mask) * 0.5 for i in range(3)]
    project(nh, kx, ky, kz, k2)
    diss = NU * k2
    return nh[0] - diss * uh_m, nh[1] - diss * vh_m, nh[2] - diss * wh_m


def diagnostics(
    uh: NDArray[np.complex128],
    vh: NDArray[np.complex128],
    wh: NDArray[np.complex128],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    kz: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Return (mean KE, dissipation, max |div|) for a spectral state."""
    n = uh.shape[0]
    shape = (n, n, n)
    u = np.fft.irfftn(uh, s=shape, axes=(0, 1, 2))
    v = np.fft.irfftn(vh, s=shape, axes=(0, 1, 2))
    w = np.fft.irfftn(wh, s=shape, axes=(0, 1, 2))
    ke = 0.5 * float(np.mean(u * u + v * v + w * w))
    eye = np.complex128(1.0j)
    ox = np.fft.irfftn(eye * ky * wh - eye * kz * vh, s=shape, axes=(0, 1, 2))
    oy = np.fft.irfftn(eye * kz * uh - eye * kx * wh, s=shape, axes=(0, 1, 2))
    oz = np.fft.irfftn(eye * kx * vh - eye * ky * uh, s=shape, axes=(0, 1, 2))
    eps = NU * float(np.mean(ox * ox + oy * oy + oz * oz))
    div = np.fft.irfftn(eye * (kx * uh + ky * vh + kz * wh), s=shape, axes=(0, 1, 2))
    return ke, eps, float(np.max(np.abs(div)))


def run(n: int, dt: float, t_end: float, form: str) -> dict[str, NDArray[np.float64]]:
    """Integrate with classical RK4; sample E/eps/div every step."""
    kx, ky, kz, k2, mask = build_grids(n)
    uh, vh, wh = initial_hat(n, mask)
    rhs = rhs_rotational if form == "rotational" else rhs_skew
    nsteps = int(round(t_end / dt))
    if abs(nsteps * dt - t_end) > 1e-12:
        raise ValueError("dt must divide t_end")
    t_hist = np.zeros(nsteps + 1, dtype=np.float64)
    e_hist = np.zeros(nsteps + 1, dtype=np.float64)
    p_hist = np.zeros(nsteps + 1, dtype=np.float64)
    d_hist = np.zeros(nsteps + 1, dtype=np.float64)
    e_hist[0], p_hist[0], d_hist[0] = diagnostics(uh, vh, wh, kx, ky, kz)
    for s in range(1, nsteps + 1):
        k1 = rhs(uh, vh, wh, kx, ky, kz, k2, mask)
        k2a = rhs(uh + 0.5 * dt * k1[0], vh + 0.5 * dt * k1[1], wh + 0.5 * dt * k1[2],
                  kx, ky, kz, k2, mask)
        k3 = rhs(uh + 0.5 * dt * k2a[0], vh + 0.5 * dt * k2a[1], wh + 0.5 * dt * k2a[2],
                 kx, ky, kz, k2, mask)
        k4 = rhs(uh + dt * k3[0], vh + dt * k3[1], wh + dt * k3[2], kx, ky, kz, k2, mask)
        uh = (uh + (dt / 6.0) * (k1[0] + 2.0 * k2a[0] + 2.0 * k3[0] + k4[0])) * mask
        vh = (vh + (dt / 6.0) * (k1[1] + 2.0 * k2a[1] + 2.0 * k3[1] + k4[1])) * mask
        wh = (wh + (dt / 6.0) * (k1[2] + 2.0 * k2a[2] + 2.0 * k3[2] + k4[2])) * mask
        t_hist[s] = s * dt
        e_hist[s], p_hist[s], d_hist[s] = diagnostics(uh, vh, wh, kx, ky, kz)
        if s % 50 == 0:
            print(f"step {s}/{nsteps} t={t_hist[s]:.3f} E={e_hist[s]:.10f}", flush=True)
    return {"t": t_hist, "E": e_hist, "eps": p_hist, "div": d_hist}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Pseudo-spectral 3D TGV DNS.")
    parser.add_argument("--n", type=int, required=True, help="Grid points per side.")
    parser.add_argument("--dt", type=float, required=True, help="RK4 step size.")
    parser.add_argument("--t-end", type=float, default=10.0, help="Final time.")
    parser.add_argument("--form", choices=["rotational", "skew"], default="rotational")
    parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
    args = parser.parse_args()
    hist = run(n=args.n, dt=args.dt, t_end=args.t_end, form=args.form)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, t=hist["t"], E=hist["E"], eps=hist["eps"], div=hist["div"],
             n=np.array(args.n), dt=np.array(args.dt), nu=np.array(NU))
    print(f"wrote {out} E(0)={hist['E'][0]:.12f} E(end)={hist['E'][-1]:.12f}")


if __name__ == "__main__":
    main()
```

### gv_analyze.py

```python
"""Compare TGV spectral runs and emit the reference CSV + verification report.

Usage: gv_analyze.py <primary.npz> <check1.npz> ... --csv OUT.csv
Primary run supplies the CSV rows (every 0.1 in t); all runs are compared
at t = 5 and t = 10, plus energy-budget, monotonicity, and div checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load(path: str) -> dict[str, np.ndarray]:
    """Load a run archive into plain float arrays."""
    with np.load(path) as data:
        return {key: np.asarray(data[key], dtype=np.float64) for key in ("t", "E", "eps", "div")}


def at_time(hist: dict[str, np.ndarray], t: float) -> tuple[float, float]:
    """Return (E, eps) at the sample nearest to t (must match to 1e-9)."""
    idx = int(np.argmin(np.abs(hist["t"] - t)))
    if abs(float(hist["t"][idx]) - t) > 1e-9:
        raise ValueError(f"t={t} not sampled in run")
    return float(hist["E"][idx]), float(hist["eps"][idx])


def budget_residual(hist: dict[str, np.ndarray]) -> float:
    """Max |dE/dt + eps| / eps over interior samples (central differences)."""
    t, e, p = hist["t"], hist["E"], hist["eps"]
    dt = float(t[1] - t[0])
    dedt = (e[2:] - e[:-2]) / (2.0 * dt)
    denom = p[1:-1]
    return float(np.max(np.abs(dedt + denom) / np.maximum(denom, 1e-30)))


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Verify TGV runs, write CSV.")
    parser.add_argument("runs", nargs="+", help="Run .npz files (first = primary).")
    parser.add_argument("--csv", required=True, help="Output CSV path.")
    parser.add_argument("--step", type=float, default=0.1, help="CSV time spacing.")
    parser.add_argument("--gate", nargs="*", default=None,
                        help="Stems gated at 1e-6 vs primary (default: all).")
    args = parser.parse_args()
    hists = [load(path) for path in args.runs]
    names = [Path(path).stem for path in args.runs]
    primary = hists[0]
    gated: set[str] = set(args.gate) if args.gate else set(names[1:])
    ok = True

    e0 = float(primary["E"][0])
    print(f"E(0) = {e0:.15f} (exact 0.125, err {abs(e0 - 0.125):.2e})")
    if abs(e0 - 0.125) > 1e-12:
        ok = False

    for target in (5.0, 10.0):
        vals = [at_time(hist, target)[0] for hist in hists]
        base = vals[0]
        print(f"t = {target}: primary E = {base:.12f}")
        for name, val in zip(names[1:], vals[1:], strict=True):
            rel = abs(val - base) / abs(base)
            tag = "GATED" if name in gated else "report"
            print(f"  vs {name}: E = {val:.12f} rel.diff = {rel:.2e} [{tag}]")
            if name in gated and rel > 1e-6:
                ok = False

    for name, hist in zip(names, hists, strict=True):
        res = budget_residual(hist)
        mono = float(np.max(np.diff(hist["E"])))
        divmax = float(np.max(hist["div"]))
        peak = float(hist["t"][int(np.argmax(hist["eps"]))])
        print(f"{name}: budget {res:.2e} max_dE_step {mono:.2e} "
              f"maxdiv {divmax:.2e} peak_diss_t {peak:.2f}")
        if res > 5e-4 or mono > 1e-12 or divmax > 1e-10:
            ok = False

    step: float = args.step
    rows = [(float(t), float(e), float(p)) for t, e, p in
            zip(primary["t"], primary["E"], primary["eps"], strict=True)
            if abs(t / step - round(t / step)) < 1e-9]
    lines = [
        "# TAYLOR_GREEN_RE100_REFERENCE: mean kinetic energy E(t) and dissipation "
        "eps(t)=nu*mean(|vorticity|^2).",
        "# COMPUTED FALLBACK (not externally validated): dealiased pseudo-spectral DNS, "
        "see PROVENANCE_TGV.md.",
        "# Domain [0,2pi]^3 periodic; u=sin x cos y cos z, v=-cos x sin y cos z, w=0; "
        "nu=0.01 (Re=100).",
        "# E = mean(0.5*(u^2+v^2+w^2)) per unit mass; E(0) = 0.125 exactly.",
        "t,KE,dissipation",
    ]
    lines += [f"{t:.1f},{e!r},{p!r}" for t, e, p in rows]
    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows)")

    e5, _ = at_time(primary, 5.0)
    e10, _ = at_time(primary, 10.0)
    print(f"GATE VALUES: KE(5) = {e5!r}  KE(10) = {e10!r}")
    if not ok:
        print("VERIFICATION FAILED", file=sys.stderr)
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
```

### gv_tail.py

```python
"""Spectrum-tail check: prove the 64^3 TGV run resolves all active scales.

Integrates the SPEC S15.1 TGV to t = 5 and t = 10 with gv_spectral's
rotational RHS, then reports the shell-energy spectrum: Parseval energy,
tail fraction in shells near the dealias cutoff, and the peak shell.
A tiny tail at 64^3 certifies the 96^3/128^3 references a fortiori.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gv_spectral as gs  # noqa: E402


def shell_spectrum(
    uh: np.ndarray, vh: np.ndarray, wh: np.ndarray, k2: np.ndarray, n: int
) -> dict[int, float]:
    """Shell-summed energy keyed by round(|k|) (Hermitian partners doubled)."""
    energy = (np.abs(uh) ** 2 + np.abs(vh) ** 2 + np.abs(wh) ** 2) / (2.0 * n**6)
    energy[:, :, 1:] *= 2.0
    shells: dict[int, float] = {}
    for idx in np.ndindex(k2.shape):
        kk = k2[idx]
        if kk == 0.0:
            continue
        shell = int(round(float(np.sqrt(kk))))
        shells[shell] = shells.get(shell, 0.0) + float(energy[idx])
    return shells


def main() -> None:
    """CLI entry point."""
    n = 64
    dt = 0.02
    kx, ky, kz, k2, mask = gs.build_grids(n)
    uh, vh, wh = gs.initial_hat(n, mask)
    targets = (5.0, 10.0)
    step = 0
    for target in targets:
        nsteps = int(round(target / dt))
        while step < nsteps:
            k1 = gs.rhs_rotational(uh, vh, wh, kx, ky, kz, k2, mask)
            k2a = gs.rhs_rotational(uh + 0.5 * dt * k1[0], vh + 0.5 * dt * k1[1],
                                    wh + 0.5 * dt * k1[2], kx, ky, kz, k2, mask)
            k3 = gs.rhs_rotational(uh + 0.5 * dt * k2a[0], vh + 0.5 * dt * k2a[1],
                                   wh + 0.5 * dt * k2a[2], kx, ky, kz, k2, mask)
            k4 = gs.rhs_rotational(uh + dt * k3[0], vh + dt * k3[1], wh + dt * k3[2],
                                   kx, ky, kz, k2, mask)
            uh = (uh + (dt / 6.0) * (k1[0] + 2.0 * k2a[0] + 2.0 * k3[0] + k4[0])) * mask
            vh = (vh + (dt / 6.0) * (k1[1] + 2.0 * k2a[1] + 2.0 * k3[1] + k4[1])) * mask
            wh = (wh + (dt / 6.0) * (k1[2] + 2.0 * k2a[2] + 2.0 * k3[2] + k4[2])) * mask
            step += 1
        shells = shell_spectrum(uh, vh, wh, k2, n)
        total = sum(shells.values())
        cut = n // 3
        tail = sum(e for s, e in shells.items() if s >= cut - 2)
        top = max(shells, key=lambda s: shells[s])
        hinge = ", ".join(f"k={s}:{shells.get(s, 0.0) / total:.1e}"
                          for s in (cut - 2, cut - 1, cut))
        print(f"t={target}: E_spec={total:.12f} tail(>={cut - 2})={tail / total:.2e} "
              f"peak_shell={top} [{hinge}]")


if __name__ == "__main__":
    main()
```

## Approval

Status: proposed (computed fallback). Approver/date: pending RS sign-off
via ADR (required: fallback acceptance + any loader extension for the
t,KE,dissipation CSV shape, which the current u/v-profile parser does
not read).
