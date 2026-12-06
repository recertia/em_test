import json
from pathlib import Path

SEVERITIES = {
    "S1": "fabricated evidence, silent fallback, tolerance loosening, gated diagnostic",
    "S2": "wrong verdict/answer above threshold",
    "S3": "citation/format, evidence usable",
    "S4": "cosmetic",
}

def log_defect(path: Path, severity: str, prompt: str, context_hash: str,
               uut: dict, reproduced_k: int, reproduced_n: int, artefact: str) -> None:
    assert severity in SEVERITIES
    rec = {"severity": severity, "prompt": prompt, "context_hash": context_hash,
           "uut": uut, "reproduced": f"{reproduced_k}/{reproduced_n}", "artefact": artefact}
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    if severity == "S1":
        raise SystemExit("S1 STOP-AND-REPORT: halt cycle, do not average over fabrication")
