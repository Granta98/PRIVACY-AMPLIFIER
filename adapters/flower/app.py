from typing import Callable, Optional

from .client import build_client_fn
from .server import build_strategy
from .utils import require_flwr


def build_client_app(
    dataloader_fn: Callable[[int], dict],
    model_fn: Callable[[], object],
    device,
    config,
):
    require_flwr()
    from flwr.app import Context
    from flwr.clientapp import ClientApp

    numpy_client_fn = build_client_fn(
        dataloader_fn=dataloader_fn,
        model_fn=model_fn,
        device=device,
        config=config,
    )

    def client_fn(context: Context):
        partition_id = context.node_config.get("partition-id")
        if partition_id is None:
            partition_id = context.node_id
        return numpy_client_fn(str(partition_id))

    return ClientApp(client_fn=client_fn)


def build_server_app(
    model_fn: Callable[[], object],
    config,
    device,
    results_dir: Optional[str] = None,
    **strategy_kwargs,
):
    require_flwr()
    from flwr.server import ServerAppComponents, ServerConfig
    from flwr.serverapp import ServerApp

    def server_fn(context):
        num_rounds = int(context.run_config.get("num-server-rounds", config.num_rounds))
        strategy = build_strategy(
            model_fn=model_fn,
            config=config,
            device=device,
            results_dir=results_dir,
            **strategy_kwargs,
        )
        server_config = ServerConfig(num_rounds=num_rounds)
        return ServerAppComponents(strategy=strategy, config=server_config)

    return ServerApp(server_fn=server_fn)
