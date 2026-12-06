from dataclasses import dataclass, field
from typing import Any

@dataclass
class MuseOutput:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    ttft_s: float = 0.0
    model_wall_s: float = 0.0
    tool_wall_s: float = 0.0
    solver_wall_s: float = 0.0

class MuseHarness:
    def run(self, prompt: str, context: str, uut: dict) -> MuseOutput:
        raise NotImplementedError("Implement Ember call. Keys/config via env only.")
