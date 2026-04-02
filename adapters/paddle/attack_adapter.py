from pathlib import Path

from attacklib.manager import AttackManager

from .model_adapter import (
    paddle_model_to_torch_state,
    paddle_state_to_torch_state,
    torch_state_to_paddle_state,
    update_paddle_model_from_torch_state,
)


class PaddleAttackAdapter:
    def __init__(self, config):
        self.config = config
        self.attack_manager = AttackManager(config)

    @property
    def poison_attack(self):
        return self.attack_manager.poison_attack

    @property
    def mia_attack(self):
        return self.attack_manager.mia_attack

    def poison_data(self, dataset, indices, **kwargs):
        return self.attack_manager.poison_data(dataset, indices, **kwargs)

    def poison_model(self, paddle_model=None, paddle_state=None, initial_paddle_state=None, **kwargs):
        if paddle_model is None and paddle_state is None:
            raise ValueError("Either paddle_model or paddle_state must be provided.")

        local_state = paddle_model_to_torch_state(paddle_model) if paddle_model is not None else paddle_state_to_torch_state(paddle_state)
        initial_state = None
        if initial_paddle_state is not None:
            initial_state = paddle_state_to_torch_state(initial_paddle_state)
        elif paddle_model is not None:
            initial_state = paddle_model_to_torch_state(paddle_model)

        output = self.attack_manager.poison_model(local_state=local_state, initial_state=initial_state, **kwargs)
        if output is None or output.model is None:
            return output

        if paddle_model is not None:
            update_paddle_model_from_torch_state(paddle_model, output.model)
            output.extra["paddle_model"] = paddle_model

        output.extra["paddle_state"] = torch_state_to_paddle_state(output.model)
        return output

    def infer(self, **kwargs):
        score_file = kwargs.get("score_file")
        if score_file is not None:
            kwargs["score_file"] = str(Path(score_file))
        results_dir = kwargs.get("results_dir")
        if results_dir is not None:
            kwargs["results_dir"] = str(Path(results_dir))
        return self.attack_manager.infer(**kwargs)
