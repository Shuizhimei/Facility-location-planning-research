"""The optimal solution file that links the two steps."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Solution:
    """Optimal solution and the problem settings that produced it."""

    selected: list          # facility positions (0-based)
    selected_levels: list   # capacity level of each selected facility
    capacity: dict          # {level name: capacity size}
    objective: float
    revenue_value: float
    facility_cost: float
    social_cost: float
    mip_gap: float
    assignment: list        # facility assigned to each demand point
    parameters: dict = field(default_factory=dict)
    data_hash: str = ""

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
