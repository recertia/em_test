"""M2 driver: outputs, manifest, baseline, JSONL (SPEC S7.2/S7.6)."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from cfd_search.serialize import canonical, driver, manifest
from cfd_search.solver.exceptions import ConfigurationError
from cfd_search.tests.helpers import make_config


def _tiny_cfg(tmp_path: Path, run_id: str = "drv") -> dict[str, Any]:
    cfg = make_config()
    cfg["time"]["dt_mode"] = "fixed"
    cfg["time"]["dt_fixed"] = 0.125
    cfg["time"]["t_end"] = 0.25
    cfg["checkpoint"]["interval_steps"] = 100000
    cfg["checkpoint"]["directory"] = str(tmp_path / "ckpt")
    cfg["outputs"]["directory"] = str(tmp_path / "out")
    cfg["run_id"] = run_id
    return cfg


def test_manifest_written_and_valid(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    result = driver.run_with_outputs(cfg)
    assert result.outcome == "completed"
    mf = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert mf["outcome"] == "completed" and mf["run_id"] == "drv"
    assert mf["u_ref"] == 1.0 and mf["ke_bound"] == 0.5
    assert mf["scheme"] == "ab2-cn"
    assert mf["config_hash"] == canonical.sha256_hex(canonical.canonical_bytes(cfg))
    baseline = tmp_path / "out" / "baseline" / "baseline_config.json"
    assert mf["baseline_config_hash"] == hashlib.sha256(baseline.read_bytes()).hexdigest()
    assert mf["platform_info"]["numpy_version"]
    manifest.validate_manifest(mf)


def test_baseline_tamper_fails(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    result = driver.run_with_outputs(cfg)
    assert result.outcome == "completed"
    out = tmp_path / "out"
    assert manifest.verify_baseline(out, cfg)
    baseline = out / "baseline" / "baseline_config.json"
    os.chmod(baseline, 0o666)
    baseline.write_bytes(baseline.read_bytes() + b" ")
    assert not manifest.verify_baseline(out, cfg)


def test_jsonl_records(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    result = driver.run_with_outputs(cfg)
    assert result.outcome == "completed"
    lines = (tmp_path / "out" / "run.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [record["sequence_no"] for record in records] == list(range(1, len(records) + 1))
    assert records[0]["event"] == "run_started"
    assert records[-1]["event"] == "run_completed"
    assert any(record["event"] == "step_completed" for record in records)
    assert any(record["event"] == "log" for record in records)
    assert all(record["run_id"] == "drv" for record in records)


def test_outputs_overwrite_rejected(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    (tmp_path / "out").mkdir()
    try:
        driver.run_with_outputs(cfg)
    except ConfigurationError as exc:
        assert "rejected_configuration" in str(exc)
    else:
        raise AssertionError("expected rejection")


def test_restart_same_dir_appends(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    cfg["checkpoint"]["interval_steps"] = 1
    first = driver.run_with_outputs(cfg)
    assert first.outcome == "completed"
    from cfd_search.serialize import checkpoint

    ckpt = checkpoint.find_latest_checkpoint(tmp_path / "ckpt")
    assert ckpt is not None
    cfg2 = _tiny_cfg(tmp_path, run_id="drv2")
    cfg2["checkpoint"]["interval_steps"] = 1
    cfg2["time"]["t_end"] = 0.375
    second = driver.restart_with_checkpoint(cfg2, ckpt)
    assert second.outcome == "completed"
    assert second.state.t == 0.375
    lines = (tmp_path / "out" / "run.jsonl").read_text(encoding="utf-8").splitlines()
    started = [json.loads(line) for line in lines if json.loads(line)["event"] == "run_started"]
    assert [record["run_id"] for record in started] == ["drv", "drv2"]
    mf = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert mf["run_id"] == "drv2"
    assert mf["parent_run_id"] == "drv"
