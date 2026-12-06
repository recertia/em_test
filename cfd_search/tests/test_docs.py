"""SYS-DOC-01: generated derivatives are current and cover the catalogue."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_extract() -> dict[str, Any]:
    raw = (PROJECT_ROOT / "docs" / "testing" / "SYSTEM_TEST_PLAN.extract.json").read_text(
        encoding="utf-8"
    )
    obj: dict[str, Any] = json.loads(raw)
    return obj


def test_derivatives_current() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "generate_derivatives.py"), "--check"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_extract_covers_catalogue() -> None:
    obj = _load_extract()
    records = obj["records"]
    assert len(records) >= 100
    by_id = {record["id"]: record["expectation"] for record in records}
    assert "SYS-DOC-01" in by_id
    assert "SYS-BENCH-02" in by_id
    assert "3e-2" in by_id["SYS-GEOM-05"]
    assert "@Ny=64" in by_id["GATE-S15-07"]
    assert "sqrt(N)" in by_id["GATE-S15-13"]
    assert obj["source_sha256"]


def test_extract_schema() -> None:
    obj = _load_extract()
    for record in obj["records"]:
        assert set(record.keys()) == {"id", "section", "expectation"}
