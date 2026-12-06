"""Solver must not require optional extras or sympy (SPEC S2, S18)."""

import subprocess
import sys
from pathlib import Path

MODULES = [
    "cfd_search.solver.grid",
    "cfd_search.solver.exceptions",
    "cfd_search.solver.boundary",
    "cfd_search.solver.divgrad",
    "cfd_search.solver.laplacian",
    "cfd_search.solver.convection",
    "cfd_search.solver.transforms",
    "cfd_search.solver.poisson",
    "cfd_search.solver.projection",
    "cfd_search.solver.invariants",
    "cfd_search.geometry.mask",
    "cfd_search.benchmarks.mms",
]


def test_solver_imports_without_optional_deps() -> None:
    root = Path(__file__).resolve().parents[2]
    lines = [
        "import sys",
        "for _n in ('trimesh', 'pyamg', 'pyvista', 'sympy'): sys.modules[_n] = None",
        *[f"import {name}" for name in MODULES],
        "print('ok')",
    ]
    proc = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
