# cfd-search — M0: Operators

Pure-Python incompressible CFD design-search pipeline, built against
SPEC-CFD-2.5. This tree implements milestone M0 only: MAC grid, Annex E
operators, direct/PCG Poisson solvers, projection, invariant checkers,
and the config-schema subset, with the M0 system-test subset.

Baseline: SPEC-CFD-2.5; M0 authorized
by RS build instruction (2026-11-20), test-first, stopping at the M0
exit gate.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and network access for the
first sync. From the project root:

```powershell
uv sync --extra test --extra dev
```

This creates `.venv` with Python 3.12 and installs the pinned lock
(`uv.lock`, the approved lock artefact).

## Run

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy cfd_search
```

## Library use

```python
from cfd_search.solver.grid import Grid
from cfd_search.solver import divgrad
import numpy as np

grid = Grid(nx=8, ny=8, nz=8, x0=0.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0)
rng = np.random.default_rng(0)
u = rng.standard_normal(grid.shape_u)
v = rng.standard_normal(grid.shape_v)
w = rng.standard_normal(grid.shape_w)
print(divgrad.divergence(u, v, w, grid).shape)  # (8, 8, 8)
```
