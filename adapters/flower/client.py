from typing import Callable, Dict, Optional

import numpy as np

from client import FederatedClient

from .utils import model_to_ndarrays, require_flwr, set_model_parameters


try:
    import flwr as fl
except ImportError:  # pragma: no cover - optional dependency
    fl = None


class FlowerFederatedClient(fl.client.NumPyClient if fl is not None else object):
    def __init__(self, client_id, model, train_loader, test_loader, device, config):
        require_flwr()
        self.client_id = int(client_id)
        self.inner_client = FederatedClient(
            client_id=int(client_id),
            model=model,
            train_data=train_loader,
            test_data=test_loader,
            device=device,
            config=config,
        )
        self.config = config

    def get_parameters(self, config):
        return model_to_ndarrays(self.inner_client.model)

    def fit(self, parameters, config):
        set_model_parameters(self.inner_client.model, parameters)
        current_round = int(config.get("server_round", 0))
        local_epochs = int(config.get("local_epochs", self.config.epochs_per_round))
        updated_state = self.inner_client.train(epochs=local_epochs, current_round=current_round)
        num_examples = len(getattr(self.inner_client.train_data, "dataset", self.inner_client.train_data))
        metrics = {
            "client_id": self.client_id,
            "is_malicious": int(self.inner_client.is_malicious),
        }
        return [value.detach().cpu().numpy() for value in updated_state.values()], num_examples, metrics

    def evaluate(self, parameters, config):
        set_model_parameters(self.inner_client.model, parameters)
        metrics = self.inner_client.test(self.inner_client.test_data, is_test=True)
        num_examples = int(metrics["test_total"])
        loss = float(metrics["test_loss"]) / max(1, num_examples)
        accuracy = float(metrics["test_correct"]) / max(1, num_examples)
        return loss, num_examples, {"accuracy": accuracy, "client_id": self.client_id}


def build_client_fn(
    dataloader_fn: Callable[[int], Dict[str, object]],
    model_fn: Callable[[], object],
    device,
    config,
):
    require_flwr()

    def client_fn(cid: str):
        client_id = int(cid)
        loaders = dataloader_fn(client_id)
        model = model_fn()
        client = FlowerFederatedClient(
            client_id=client_id,
            model=model,
            train_loader=loaders["train_loader"],
            test_loader=loaders["test_loader"],
            device=device,
            config=config,
        )
        return client.to_client() if hasattr(client, "to_client") else client

    return client_fn
