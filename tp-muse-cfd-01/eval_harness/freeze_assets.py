import hashlib, json, platform, sys
from pathlib import Path

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def freeze(roots: list[Path], out: Path) -> dict[str, str]:
    m = {}
    for root in roots:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                m[str(f)] = sha256_file(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2, sort_keys=True))
    return m

def record_env() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "uv_lock_sha256": sha256_file(Path("uv.lock")) if Path("uv.lock").exists() else "MISSING",
    }

if __name__ == "__main__":
    manifest = freeze([Path("corpora/corpus_a"), Path("corpora/corpus_b")],
                      Path("results/corpus_manifest.json"))
    Path("results/environment.json").write_text(json.dumps(record_env(), indent=2))
    print(f"froze {len(manifest)} files")
