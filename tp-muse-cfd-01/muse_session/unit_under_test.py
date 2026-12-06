import hashlib
from dataclasses import dataclass, asdict

def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()

@dataclass
class UnitUnderTest:
    model_version: str
    ember_harness_version: str
    system_prompt_hash: str
    tools_enabled: list[str]
    temperature: float
    settings: dict[str, str]
    context_hash: str
    mode: str  # muse_alone | muse_plus_tools

    def to_dict(self) -> dict:
        return asdict(self)
