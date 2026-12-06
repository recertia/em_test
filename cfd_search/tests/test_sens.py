"""SYS-SENS-01: CFL x rtol x scheme sweep (M5, nightly)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cfd_search.benchmarks import sensitivity


@pytest.mark.nightly
def test_sens01_sweep_labelled_and_complete(tmp_path: Path) -> None:
    doc = sensitivity.run_suite()
    assert doc["suite"] == "SENS-01"
    assert doc["production"] is False
    assert doc["label"] == "sensitivity/non-production"
    records: list[dict[str, Any]] = doc["records"]
    assert len(records) == 18
    combos = {(r["scheme"], r["cfl_target"], r["pressure_rtol"]) for r in records}
    assert len(combos) == 18
    for rtol in (1e-6, 1e-8, 1e-10):
        group = [r for r in records if r["scheme"] == "ab2-cn" and r["pressure_rtol"] == rtol]
        assert len({r["steps"] for r in group}) == 3
    for rtol in (1e-6, 1e-8, 1e-10):
        group = [r for r in records if r["scheme"] == "explicit-ref" and r["pressure_rtol"] == rtol]
        ordered = sorted(group, key=lambda r: r["cfl_target"])
        counts = [r["steps"] for r in ordered]
        assert counts == sorted(counts, reverse=True)
    for record in records:
        assert record["production"] is False
        assert record["label"] == "sensitivity/non-production"
        assert record["outcome"] == "completed"
        assert record["steps"] > 0
        assert record["rel_l2"] >= 0.0
    out = tmp_path / "sens01.json"
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    assert out.stat().st_size > 0
    best = min(records, key=lambda r: r["rel_l2"])
    print(f"SENS-01: best rel_l2={best['rel_l2']:.3e} ({best['scheme']} cfl={best['cfl_target']})")
