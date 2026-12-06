"""Regenerate generated SPEC derivatives from the normative artefact.

``docs/SPEC.md`` is the sole normative artefact (SPEC S1, Document
Control). This script regenerates its byte-deterministic derivatives:

* ``SPEC.txt`` -- byte-exact copy of ``docs/SPEC.md``.
* ``docs/testing/SYSTEM_TEST_PLAN.extract.json`` -- the S16 test
  catalogue plus the S13/S15 gate table as ``{id, section,
  expectation}`` records (DOC-01 evidence).

Usage:
    python scripts/generate_derivatives.py          # regenerate derivatives
    python scripts/generate_derivatives.py --check  # verify, exit 1 on drift

Standard library only.
"""

import argparse
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

SPEC_VERSION = "SPEC-CFD-2.6"
SPEC_MD = Path("docs/SPEC.md")
SPEC_TXT = Path("SPEC.txt")
EXTRACT = Path("docs/testing/SYSTEM_TEST_PLAN.extract.json")
GENERATOR = Path("scripts/generate_derivatives.py")

TEST_FAMILIES = (
    "OP",
    "POIS",
    "MMS",
    "TIME",
    "BENCH",
    "INV",
    "CFG",
    "SER",
    "CKPT",
    "DOC",
    "MUT",
    "AI",
    "SBX",
    "GEOM",
    "PERF",
    "REPRO",
    "OBS",
    "SENS",
)
_FAMILY_ALT = "|".join(TEST_FAMILIES)
ID_PATTERN = re.compile(rf"\b(?:SYS-)?({_FAMILY_ALT})-(\d{{2}})(?:\.\.(\d{{2}}))?\b")
_CLAUSE_SPLIT = re.compile(r";\s*|[.?!]\s+")
_WS_COLLAPSE = re.compile(r"\s+")
GATE_PATTERN = re.compile(
    r"gate|metric|%|\bCd\b|\bSt\b|FFT|cycles?|pilot|averag|within |<=|>=|"
    r"tau_w|required|flagged|cross-check|seed|Ny=|1e-\d|3e-2|\^\d|"
    r"manifest|Re[_=]|t_end|outlet|convective|Umax",
    re.IGNORECASE,
)
# Sentence-internal abbreviations that must not split clauses. If SPEC gains
# a new one inside S13/S15/S16 (e.g. "vs.", "Fig."), add it here or the
# head fragment will detach from its clause.
_ABBREVS = ("incl.", "per.", "interp.", "e.g.", "etc.")
_ABBREV_TOKEN = "\x00"
_MAX_DIFF_LINES = 60


def project_root() -> Path:
    """Return the checkout root (parent of the ``scripts/`` directory)."""
    return Path(__file__).resolve().parent.parent


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def section_body(lines: list[str], number: int) -> list[str]:
    """Return body lines of SPEC ``## <number>.`` (header excluded)."""
    marker = f"## {number}."
    body: list[str] = []
    inside = False
    for raw in lines:
        line = raw.strip()
        if line.startswith("## "):
            if inside:
                break
            if line.startswith(marker):
                inside = True
            continue
        if inside and line:
            if line.startswith("### "):
                line = line[4:]
            body.append(line)
    if not inside:
        raise ValueError(f"SPEC section {number} not found")
    return body


def normalize_text(lines: list[str]) -> str:
    """Join wrapped SPEC lines, repairing hyphenated line breaks.

    NOTE: "+" line-endings join with a space even though S15.3's
    "fluid+ghost" compound would prefer none — SPEC also uses "+"
    EOL as a list joiner ("exact +", "fallback+", "omitted +"),
    and no syntactic rule separates the two shapes. The spaced
    form is unambiguous in context; do not "fix" it per-case.
    """
    chunks: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        prev = chunks[-1] if chunks else ""
        if len(prev) > 1 and prev.endswith("-") and prev[-2].isalnum():
            chunks[-1] = prev + line
        else:
            chunks.append(line)
    return _WS_COLLAPSE.sub(" ", " ".join(chunks)).strip()


def split_clauses(text: str) -> list[str]:
    """Split SPEC prose into clauses on sentence/semicolon boundaries."""
    guarded = text
    for abbr in _ABBREVS:
        guarded = guarded.replace(abbr, abbr.replace(".", _ABBREV_TOKEN))
    clauses: list[str] = []
    for part in _CLAUSE_SPLIT.split(guarded):
        clause = part.replace(_ABBREV_TOKEN, ".").strip().rstrip(".")
        clause = _WS_COLLAPSE.sub(" ", clause).strip()
        if clause:
            clauses.append(clause)
    return clauses


def mentioned_ids(clause: str) -> list[str]:
    """Return sorted SYS ids mentioned in ``clause`` (ranges expanded)."""
    found: set[str] = set()
    for match in ID_PATTERN.finditer(clause):
        family = match.group(1)
        first = int(match.group(2))
        last = match.group(3)
        end = int(last) if last else first
        for num in range(first, end + 1):
            found.add(f"SYS-{family}-{num:02d}")
    return sorted(found)


def catalogue_records(body_lines: list[str]) -> list[dict[str, str]]:
    """Build ``{id, section, expectation}`` records for every S16 test id.

    Expectations are verbatim S16 clauses. A clause without an id mention
    continues the previous clause, so it attaches to the same test ids.
    """
    text = normalize_text(body_lines)
    expectations: dict[str, list[str]] = {}
    order: list[str] = []
    recent: list[str] = []
    for clause in split_clauses(text):
        ids = mentioned_ids(clause)
        if ids:
            recent = ids
        for test_id in recent:
            if test_id not in expectations:
                expectations[test_id] = []
                order.append(test_id)
            if clause not in expectations[test_id]:
                expectations[test_id].append(clause)
    return [
        {"id": test_id, "section": "S16", "expectation": " ".join(expectations[test_id])}
        for test_id in order
    ]


def gate_records(body_lines: list[str], section: str, only_gates: bool) -> list[dict[str, str]]:
    """Build gate-table records from an S13/S15 section body."""
    clauses = split_clauses(normalize_text(body_lines))
    if only_gates:
        clauses = [clause for clause in clauses if GATE_PATTERN.search(clause)]
    width = max(2, len(str(len(clauses))))
    return [
        {"id": f"GATE-{section}-{num:0{width}d}", "section": section, "expectation": c}
        for num, c in enumerate(clauses, start=1)
    ]


def build_records(spec_text: str) -> list[dict[str, str]]:
    """Build the full extract record list from SPEC text."""
    lines = spec_text.splitlines()
    records = catalogue_records(section_body(lines, 16))
    records.extend(gate_records(section_body(lines, 13), "S13", only_gates=False))
    records.extend(gate_records(section_body(lines, 15), "S15", only_gates=True))
    return records


def render_extract(spec_bytes: bytes, records: list[dict[str, str]]) -> str:
    """Render the canonical JSON extract document."""
    document = {
        "spec": SPEC_VERSION,
        "source": SPEC_MD.as_posix(),
        "source_sha256": sha256_hex(spec_bytes),
        "generator": GENERATOR.as_posix(),
        "records": records,
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def diff_summary(old: bytes, new: bytes, rel: Path) -> str:
    """Render a capped unified diff between two byte blobs."""
    old_lines = old.decode("utf-8", errors="replace").splitlines()
    new_lines = new.decode("utf-8", errors="replace").splitlines()
    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel.as_posix()}",
            tofile=f"b/{rel.as_posix()}",
            lineterm="",
        )
    )
    if len(diff) > _MAX_DIFF_LINES:
        diff = diff[:_MAX_DIFF_LINES] + [f"... ({len(diff) - _MAX_DIFF_LINES} more lines)"]
    return "\n".join(diff)


def check_derivatives(root: Path) -> int:
    """Verify derivatives against the SPEC; return the exit code."""
    spec_bytes = (root / SPEC_MD).read_bytes()
    records = build_records(spec_bytes.decode("utf-8"))
    failures = 0

    txt_path = root / SPEC_TXT
    current_txt = txt_path.read_bytes() if txt_path.exists() else None
    if current_txt == spec_bytes:
        print(
            f"OK: {SPEC_TXT.as_posix()} matches {SPEC_MD.as_posix()} "
            f"(sha256={sha256_hex(spec_bytes)})"
        )
    else:
        failures += 1
        print(f"DRIFT: {SPEC_TXT.as_posix()} diverges from {SPEC_MD.as_posix()}")
        if current_txt is None:
            print(f"  missing file (expected sha256={sha256_hex(spec_bytes)})")
        else:
            print(f"  expected sha256={sha256_hex(spec_bytes)}")
            print(f"  actual   sha256={sha256_hex(current_txt)}")
            print(diff_summary(current_txt, spec_bytes, SPEC_TXT))

    expected_json = render_extract(spec_bytes, records).encode("utf-8")
    json_path = root / EXTRACT
    current_json = json_path.read_bytes() if json_path.exists() else None
    if current_json == expected_json:
        print(
            f"OK: {EXTRACT.as_posix()} is current "
            f"({len(records)} records, sha256={sha256_hex(expected_json)})"
        )
    else:
        failures += 1
        print(f"DRIFT: {EXTRACT.as_posix()} is stale; re-run {GENERATOR.as_posix()}")
        if current_json is None:
            print(f"  missing file (expected {len(records)} records)")
        else:
            print(f"  expected sha256={sha256_hex(expected_json)}")
            print(f"  actual   sha256={sha256_hex(current_json)}")
            print(diff_summary(current_json, expected_json, EXTRACT))

    if failures:
        print(f"FAILED: {failures} derivative(s) diverged")
        return 1
    print("OK: all derivatives match docs/SPEC.md")
    return 0


def write_derivatives(root: Path) -> int:
    """Regenerate derivatives from the SPEC; return the exit code."""
    spec_bytes = (root / SPEC_MD).read_bytes()
    records = build_records(spec_bytes.decode("utf-8"))
    (root / SPEC_TXT).write_bytes(spec_bytes)
    out = root / EXTRACT
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = render_extract(spec_bytes, records).encode("utf-8")
    out.write_bytes(payload)
    print(f"wrote {SPEC_TXT.as_posix()} ({len(spec_bytes)} bytes, sha256={sha256_hex(spec_bytes)})")
    print(f"wrote {EXTRACT.as_posix()} ({len(records)} records, sha256={sha256_hex(payload)})")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="generate_derivatives.py",
        description="Regenerate SPEC derivatives (SPEC.txt, "
        "SYSTEM_TEST_PLAN.extract.json) from normative docs/SPEC.md.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify derivatives match docs/SPEC.md; exit 1 with a diff on divergence",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="project root (default: parent of the scripts/ directory)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root: Path = args.root if args.root is not None else project_root()
    if bool(args.check):
        return check_derivatives(root)
    return write_derivatives(root)


if __name__ == "__main__":
    raise SystemExit(main())
