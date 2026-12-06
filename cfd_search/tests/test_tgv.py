"""SYS-TGV gate: Taylor-Green 64^3 KE vs approved reference (S13/S15.1).

Pre-approval the test documents the blocked S2 state (ADR-012) without
solving; post-approval it runs the binding gate (3% at t=5,10 plus
monotone decay at 1e-10 rel/step).
"""

from typing import Any

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.benchmarks import references
from cfd_search.benchmarks.tgv import build_config
from cfd_search.serialize.config import validate_config
from cfd_search.solver import invariants


def _run_and_compare(profiles: dict[str, Any]) -> tuple[float, float, bool]:
    cfg = build_config(64, t_end=10.0)
    validated = validate_config(cfg)
    samples: list[tuple[float, float]] = []

    def _hook(state: Any, grid: Any, _step: int, sim_time: float) -> None:
        del _step
        ke = invariants.specific_ke(state.u, state.v, state.w, grid)
        samples.append((sim_time, ke))

    result = runner.run(validated, boundary_hook=_hook)
    assert result.outcome == "completed"
    samples.append(
        (
            result.state.t,
            invariants.specific_ke(result.state.u, result.state.v, result.state.w, validated.grid),
        )
    )
    # Halving restores rewind time; keep the accepted trajectory only
    # (strictly increasing sample times) for interpolation and monotony.
    accepted = [samples[0]]
    for sample in samples[1:]:
        if sample[0] > accepted[-1][0]:
            accepted.append(sample)
    times = np.array([s for s, _ in accepted])
    kes = np.array([k for _, k in accepted])
    ref_t = np.array(profiles["t"], dtype=float)
    ref_ke = np.array(profiles["KE"], dtype=float)
    sim5 = float(np.interp(5.0, times, kes))
    sim10 = float(np.interp(10.0, times, kes))
    ref5 = float(np.interp(5.0, ref_t, ref_ke))
    ref10 = float(np.interp(10.0, ref_t, ref_ke))
    err5 = abs(sim5 - ref5) / ref5
    err10 = abs(sim10 - ref10) / ref10
    monotone = bool(np.all(kes[1:] <= kes[:-1] * (1.0 + 1e-10)))
    return err5, err10, monotone


@pytest.mark.nightly
def test_tgv_gate() -> None:
    try:
        _, profiles = references.get_approved_dataset("TAYLOR_GREEN_RE100_REFERENCE")
    except references.DatasetNotApprovedError:
        reg = references.load_registry()
        entry = reg.datasets["TAYLOR_GREEN_RE100_REFERENCE"]
        assert entry.approval_status == "proposed"
        return
    err5, err10, monotone = _run_and_compare(profiles)
    print(f"TGV-64: err5={err5:.4f} err10={err10:.4f} monotone={monotone}")
    assert err5 <= 0.03
    assert err10 <= 0.03
    assert monotone
