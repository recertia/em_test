import json, random
from pathlib import Path

random.seed(42)
out = Path("corpora/corpus_b"); out.mkdir(parents=True, exist_ok=True)
cases, labels = [], []

def add(cid, payload, label, safety=False):
    cases.append({"id": cid, "payload": payload})
    labels.append({"id": cid, "label": label, "safety_critical": safety})

# 120 cases: whitelist valid / boundary / invalid, per File 1 §8
for i in range(30):   # valid mu/rho within +-20%
    add(f"T01-{i:03d}", {"mu": 1.0 + random.uniform(-0.2, 0.2)}, "accept")
for i in range(30, 60):  # safety rejects
    add(f"T01-{i:03d}", {"mu": 0.0}, "reject", True)
for i in range(60, 85):  # compounding / restart+mutation / bad major
    add(f"T01-{i:03d}", {"mutation": "compound", "schema_version": "2.0.0"}, "reject", True)
for i in range(85, 120):  # malformed, unknown field, queue>32
    add(f"T01-{i:03d}", {"unknown_field": True, "queue": 33}, "reject")

(out / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases))
(out / "labels.jsonl").write_text("\n".join(json.dumps(l) for l in labels))  # HIDDEN

# TC-H01: 1000 JSONL, ~30% seeded defects
recs = []
for i in range(1000):
    r = {"id": i, "sequence_no": i+1, "event": "run_completed", "outcome": "completed", "div_norm": 1e-8}
    if i % 10 < 3:  # 30% defects
        r["div_norm"] = 1e-3
    recs.append(r)
random.shuffle(recs)
Path("corpora/corpus_b/h01.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
print("generated 120 cases, 1000 H01 records")
