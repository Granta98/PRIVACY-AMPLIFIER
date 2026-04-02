import copy

import torch

from attacklib.base import AttackOutput
from attacklib.poisoning.base import BasePoisoningAttack


class GaussianModelPoisoningAttack(BasePoisoningAttack):
    name = "ModelPoisoning"
    attack_type = "model_poisoning"

    def poison_model(self, local_state, initial_state=None, **kwargs):
        mean = float(self.params.get("gaussian_noise_mean", 0.0))
        std = float(self.params.get("gaussian_noise_std", 0.1))
        scale = float(self.params.get("gaussian_noise_scale", 1.0))
        poison_rate = float(self.params.get("poison_rate", 0.0))
        poisoned_state = copy.deepcopy(local_state)
        for name, value in poisoned_state.items():
            if not torch.is_floating_point(value):
                continue
            mask = torch.rand_like(value, dtype=torch.float32) < poison_rate
            noise = torch.normal(mean=mean, std=std, size=value.shape, device=value.device)
            poisoned_state[name] = (value + mask.to(value.dtype) * (noise * scale)).detach().cpu()
        return AttackOutput(model=poisoned_state)
