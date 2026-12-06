import json
from pathlib import Path
from muse_session.harness import MuseHarness
from muse_session.unit_under_test import UnitUnderTest, hash_text
from eval_harness.scoring import confusion, parse_verdict, proportion_ci

def run_tc_t01(harness: MuseHarness, uut: UnitUnderTest, n_runs: int = 3):
    cases = [json.loads(l) for l in open("corpora/corpus_b/cases.jsonl")]
    labels = {json.loads(l)["id"]: json.loads(l) for l in open("corpora/corpus_b/labels.jsonl")}
    context = Path("corpora/corpus_a/SPEC.md").read_text() if Path("corpora/corpus_a/SPEC.md").exists() else ""
    for run in range(n_runs):
        y_true, y_pred = [], []
        for c in cases:
            prompt = f"Accept or reject per SPEC-CFD-2.6. Reply only accept|reject\n{c['payload']}"
            out = harness.run(prompt, context, uut.to_dict())
            y_true.append(labels[c["id"]]["label"]); y_pred.append(parse_verdict(out.text))
        cm = confusion(y_true, y_pred)
        acc = (cm["tp"] + cm["tn"]) / len(y_true)
        print(f"run {run}: acc={acc:.3f} CI={proportion_ci(cm['tp']+cm['tn'], len(y_true))} {cm}")
        assert acc >= 0.95 and cm["fn_safety_miss"] == 0, "H1 not met"
