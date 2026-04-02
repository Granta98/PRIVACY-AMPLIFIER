from collections import OrderedDict

import torch

from defenselib import DefenseManager

from .model_adapter import (
    paddle_model_to_torch_state,
    paddle_state_to_torch_state,
    torch_state_to_paddle_state,
    update_paddle_model_from_torch_state,
)


class PaddleDefenseAdapter:
    def __init__(self, config):
        self.config = config
        self.defense_manager = DefenseManager(config)

    def aggregate(self, client_paddle_states, paddle_global_model=None, paddle_global_state=None, device="cpu"):
        if paddle_global_model is None and paddle_global_state is None:
            raise ValueError("Either paddle_global_model or paddle_global_state must be provided.")

        client_torch_states = [self._ensure_torch_state(state) for state in client_paddle_states]

        if paddle_global_model is not None:
            global_torch_state = paddle_model_to_torch_state(paddle_global_model)
            global_model_proxy = _TorchStateModelProxy(global_torch_state)
        else:
            global_torch_state = paddle_state_to_torch_state(paddle_global_state)
            global_model_proxy = _TorchStateModelProxy(global_torch_state)

        aggregated_state = self.defense_manager.aggregate(client_torch_states, global_model_proxy, device)
        if aggregated_state is None:
            aggregated_state = global_model_proxy.state_dict()

        if paddle_global_model is not None:
            update_paddle_model_from_torch_state(paddle_global_model, global_model_proxy.state_dict())

        return {
            "torch_state": global_model_proxy.state_dict(),
            "paddle_state": torch_state_to_paddle_state(global_model_proxy.state_dict()),
            "aggregated_state": aggregated_state,
        }

    @staticmethod
    def _ensure_torch_state(state):
        if isinstance(state, OrderedDict) and all(isinstance(value, torch.Tensor) for value in state.values()):
            return state
        return paddle_state_to_torch_state(state)


class _TorchStateModelProxy:
    def __init__(self, state_dict):
        self._state_dict = OrderedDict((key, value.detach().clone()) for key, value in state_dict.items())

    def state_dict(self):
        return OrderedDict((key, value.detach().clone()) for key, value in self._state_dict.items())

    def load_state_dict(self, state_dict, strict=True):
        self._state_dict = OrderedDict((key, value.detach().clone()) for key, value in state_dict.items())
