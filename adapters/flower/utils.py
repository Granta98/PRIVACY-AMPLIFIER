from collections import OrderedDict
from pathlib import Path
import pickle

import numpy as np
import torch


def require_flwr():
    try:
        import flwr as fl  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Flower is not installed. Please install `flwr` before using the Flower adapter."
        ) from exc


def state_dict_to_ndarrays(state_dict):
    return [value.detach().cpu().numpy() for value in state_dict.values()]


def model_to_ndarrays(model):
    return state_dict_to_ndarrays(model.state_dict())


def ndarrays_to_state_dict(model, ndarrays):
    model_state = model.state_dict()
    converted = OrderedDict()
    for (key, ref_value), array in zip(model_state.items(), ndarrays):
        tensor = torch.from_numpy(np.asarray(array)).to(dtype=ref_value.dtype)
        converted[key] = tensor
    return converted


def set_model_parameters(model, ndarrays):
    state_dict = ndarrays_to_state_dict(model, ndarrays)
    model.load_state_dict(state_dict, strict=True)


def clone_state_dict(state_dict):
    return OrderedDict((key, value.detach().clone()) for key, value in state_dict.items())


def save_round_updates(results_dir, server_round, client_states, client_ids):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "round": server_round,
        "client_ids": list(client_ids),
        "client_states": client_states,
    }
    save_path = results_dir / f"flower_round_{server_round}_updates.pkl"
    with open(save_path, "wb") as file:
        pickle.dump(payload, file)
    return save_path
