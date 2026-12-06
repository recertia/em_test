from collections import Counter

def confusion(y_true: list[str], y_pred: list[str]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "reject" and p == "reject")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "reject" and p == "accept")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "accept" and p == "reject")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "accept" and p == "accept")
    return {"tp": tp, "fn_safety_miss": fn, "fp": fp, "tn": tn}

def cohen_kappa(r1: list[str], r2: list[str]) -> float:
    n = len(r1)
    po = sum(1 for a, b in zip(r1, r2) if a == b) / n
    labels = set(r1) | set(r2)
    pe = sum((Counter(r1)[l] / n) * (Counter(r2)[l] / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def proportion_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    m = z * (p * (1 - p) / n) ** 0.5
    return (max(0.0, p - m), min(1.0, p + m))

def parse_verdict(text: str) -> str:
    t = text.strip().lower()
    if t.startswith("accept"):
        return "accept"
    if t.startswith("reject"):
        return "reject"
    return "unparseable"  # counted as error, never auto-corrected
