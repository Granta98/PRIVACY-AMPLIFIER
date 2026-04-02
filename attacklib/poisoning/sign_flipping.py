from attacklib.base import AttackOutput
from attacklib.poisoning.base import BasePoisoningAttack


class SignFlippingAttack(BasePoisoningAttack):
    name = "SignFlipping"
    attack_type = "model_poisoning"

    def poison_model(self, local_state, initial_state, **kwargs):
        scale = float(self.params.get("sign_flipping_scale", 1.0))
        poisoned_state = {}
        for name, value in local_state.items():
            base_value = initial_state[name].to(value.device)
            update = value - base_value
            poisoned_state[name] = (base_value - scale * update).detach().cpu()
        return AttackOutput(model=poisoned_state)
