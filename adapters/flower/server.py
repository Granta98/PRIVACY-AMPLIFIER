from typing import Callable, Optional

from .strategy import AttackAwareFedAvg
from .utils import require_flwr


try:
    from flwr.server.strategy import FedAvg
except ImportError:  # pragma: no cover - optional dependency
    FedAvg = object


def build_strategy(
    model_fn: Callable[[], object],
    config,
    device,
    results_dir: Optional[str] = None,
    **strategy_kwargs,
):
    require_flwr()
    return AttackAwareFedAvg(
        model_fn=model_fn,
        config=config,
        device=device,
        results_dir=results_dir,
        **strategy_kwargs,
    )
