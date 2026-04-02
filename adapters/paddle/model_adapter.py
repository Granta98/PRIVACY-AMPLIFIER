from collections import OrderedDict

import numpy as np
import torch


def _to_numpy(value):
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def paddle_state_to_torch_state(paddle_state):
    torch_state = OrderedDict()
    for key, value in paddle_state.items():
        numpy_value = _to_numpy(value)
        torch_state[key] = torch.from_numpy(np.array(numpy_value, copy=True))
    return torch_state


def paddle_model_to_torch_state(paddle_model):
    return paddle_state_to_torch_state(paddle_model.state_dict())


def torch_state_to_paddle_state(torch_state):
    import paddle

    paddle_state = OrderedDict()
    for key, value in torch_state.items():
        if hasattr(value, "detach"):
            numpy_value = value.detach().cpu().numpy()
        else:
            numpy_value = np.asarray(value)
        paddle_state[key] = paddle.to_tensor(numpy_value)
    return paddle_state


def update_paddle_model_from_torch_state(paddle_model, torch_state):
    paddle_state = torch_state_to_paddle_state(torch_state)
    paddle_model.set_state_dict(paddle_state)
    return paddle_model
