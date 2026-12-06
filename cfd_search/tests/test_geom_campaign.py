"""SYS-GEOM-02/03/04: Tier B diagnostic, pilot, cylinder campaign (S15.3)."""

import os

import numpy as np
import pytest

from cfd_search import runner
from cfd_search.benchmarks import cylinder
from cfd_search.serialize import features
from cfd_search.serialize.config import validate_config

RELEASE_BUDGET_HOURS = 8.0


@pytest.mark.nightly
def test_geom02_tierb_cylinder_diagnostic() -> None:
    cfg = cylinder.build_config(t_end=0.05, seed=0, tier="B", run_id="geom02-tierb")
    validated = validate_config(cfg)
    result = runner.run(validated)
    assert result.outcome == "completed"
    assert result.steps_taken >= 1
    mask = runner.build_mask(validated)
    mu = float(validated.config["materials"]["mu"])
    entries = features.wall_shear_walls(result.state, validated.grid, validated.bcs, mu, mask, "B")
    by_face = {entry["face"]: entry for entry in entries}
    assert "stair_step" in by_face
    assert by_face["stair_step"]["tier"] == "B"
    assert np.isfinite(by_face["stair_step"]["tau"])
    tau = by_face["stair_step"]["tau"]
    print(f"GEOM-02: steps={result.steps_taken} tau_stair={tau:.4f} (diagnostic)")


@pytest.mark.nightly
def test_geom04_pilot_reports_projection() -> None:
    seed = cylinder.run_seed(0, t_end=0.2)
    assert seed.outcome == "completed"
    assert seed.steps >= 1
    rate = seed.steps / seed.wall_time
    dts = np.diff(np.sort(seed.times))
    dt = float(np.median(dts[dts > 0.0]))
    steps_total = round(cylinder.T_END / dt)
    seed_hours = steps_total / rate / 3600.0
    campaign_hours = 5.0 * seed_hours
    print(
        f"GEOM-04 PILOT: steps={seed.steps} wall={seed.wall_time:.1f}s "
        f"steps/s={rate:.3f} dt={dt:.5f}"
    )
    print(
        f"PROJECT cyl-5seed(t=160): ~{steps_total} steps/seed x {1 / rate:.1f}s = "
        f"{campaign_hours:.1f}h vs Release {RELEASE_BUDGET_HOURS:.0f}h"
    )
    assert rate > 0.0


@pytest.mark.nightly
def test_geom03_five_seed_cd_st() -> None:
    if os.environ.get("CFDRUN_GEOM03") != "1":
        pytest.skip("GEOM-03 runs in Release only (set CFDRUN_GEOM03=1)")
    cds = []
    sts = []
    for seed in cylinder.SEEDS:
        result = cylinder.run_seed(seed)
        assert result.outcome == "completed", f"seed {seed}: {result.outcome}"
        assert result.analysis is not None
        assert result.analysis.cycles >= cylinder.MIN_CYCLES, f"seed {seed}: insufficient averaging"
        cds.append(result.analysis.cd_mean)
        sts.append(result.analysis.st)
        print(
            f"GEOM-03 seed={seed} Cd={result.analysis.cd_mean:.4f} "
            f"St={result.analysis.st:.4f} cycles={result.analysis.cycles} "
            f"f_zc={result.analysis.freq_zero_crossing:.4f}"
        )
    cd_mean = float(np.mean(cds))
    st_mean = float(np.mean(sts))
    st_std = float(np.std(sts))
    print(f"GEOM-03 5-seed: Cd={cd_mean:.4f} St={st_mean:.4f} std(St)={st_std:.4f}")
    if st_std > 0.01:
        print(f"GEOM-03 FLAG: std(St)={st_std:.4f} > 0.01")
    assert cylinder.CD_LO <= cd_mean <= cylinder.CD_HI
    assert cylinder.ST_LO <= st_mean <= cylinder.ST_HI
