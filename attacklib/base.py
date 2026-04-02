from dataclasses import dataclass, field
from typing import Any, Dict


class NotApplicableError(RuntimeError):
    pass


@dataclass
class AttackOutput:
    data: Any = None
    model: Any = None
    scores: Any = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseAttack:
    name = "base"
    category = "generic"

    def __init__(self, config=None, **params):
        self.config = config
        self.params = params

    def poison_data(self, *args, **kwargs):
        raise NotApplicableError(f"{self.name} does not support poison_data")

    def poison_model(self, *args, **kwargs):
        raise NotApplicableError(f"{self.name} does not support poison_model")

    def infer(self, *args, **kwargs):
        raise NotApplicableError(f"{self.name} does not support infer")
