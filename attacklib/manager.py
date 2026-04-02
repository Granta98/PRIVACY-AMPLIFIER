from attacklib.mia import (
    AvgCosineAttack,
    FedLogitAttack,
    FedLossAttack,
    FedRescaledAttack,
    GradCosineAttack,
    GradDiffAttack,
    PassiveWhiteBoxAttack,
)
from attacklib.poisoning import (
    BadNetsAttack,
    CleanLabelAttack,
    GaussianModelPoisoningAttack,
    LabelFlipAttack,
    RandomLabelAttack,
    SignFlippingAttack,
    TargetedFlipAttack,
)


def _normalize_name(name):
    return str(name or "").replace("-", "").replace("_", "").replace(" ", "").lower()


POISON_ATTACKS = {
    "labelflip": LabelFlipAttack,
    "randomlabel": RandomLabelAttack,
    "targetedflip": TargetedFlipAttack,
    "badnets": BadNetsAttack,
    "cleanlabel": CleanLabelAttack,
    "cleanlabelattack": CleanLabelAttack,
    "signflipping": SignFlippingAttack,
    "modelpoisoning": GaussianModelPoisoningAttack,
    "gaussianmodelpoisoning": GaussianModelPoisoningAttack,
}

MIA_ATTACKS = {
    "gradcosine": GradCosineAttack,
    "graddiff": GradDiffAttack,
    "avgcosine": AvgCosineAttack,
    "passivewhitebox": PassiveWhiteBoxAttack,
    "passivewhiteboxattack": PassiveWhiteBoxAttack,
    "passivewhitebox_attack": PassiveWhiteBoxAttack,
    "fedloss": FedLossAttack,
    "fedlogit": FedLogitAttack,
    "fedrescaled": FedRescaledAttack,
}


class AttackManager:
    def __init__(self, config):
        self.config = config
        self.poison_attack = self._build_poison_attack()
        self.mia_attack = self._build_mia_attack()

    def _poison_params(self):
        poison_args = getattr(self.config, "poison_args", None)
        params = {
            "num_classes": getattr(self.config, "num_classes", None),
            "batch_size": getattr(self.config, "batch_size", None),
            "poison_rate": getattr(self.config, "poison_ratio", 0.0),
            "source_label": getattr(self.config, "source_label", None),
            "target_label": getattr(self.config, "target_label", None),
            "clean_label_eps": getattr(self.config, "clean_label_eps", None),
            "clean_label_alpha": getattr(self.config, "clean_label_alpha", None),
            "clean_label_steps": getattr(self.config, "clean_label_steps", None),
            "clean_label_trigger_amp": getattr(self.config, "clean_label_trigger_amp", None),
            "clean_label_trigger_size": getattr(self.config, "clean_label_trigger_size", None),
            "sign_flipping_scale": getattr(self.config, "sign_flipping_scale", None),
            "gaussian_noise_mean": getattr(self.config, "gaussian_noise_mean", None),
            "gaussian_noise_std": getattr(self.config, "gaussian_noise_std", None),
            "gaussian_noise_scale": getattr(self.config, "gaussian_noise_scale", None),
        }
        if poison_args is not None:
            params.update(
                {
                    "poison_rate": poison_args.poison_rate,
                    "source_label": poison_args.source_label,
                    "target_label": poison_args.target_label,
                }
            )
        return params

    def _build_poison_attack(self):
        poison_args = getattr(self.config, "poison_args", None)
        enabled = poison_args.enable_attack if poison_args is not None else getattr(self.config, "attack_type", "null") != "null"
        if not enabled:
            return None
        attack_name = poison_args.attack_name if poison_args is not None else getattr(self.config, "attack_type", "")
        attack_cls = POISON_ATTACKS.get(_normalize_name(attack_name))
        if attack_cls is None:
            return None
        return attack_cls(config=self.config, **self._poison_params())

    def _build_mia_attack(self):
        mia_args = getattr(self.config, "mia_args", None)
        enabled = mia_args.enable_attack if mia_args is not None else bool(getattr(self.config, "membership_attack", ""))
        if not enabled:
            return None
        attack_name = mia_args.mia_name if mia_args is not None else getattr(self.config, "membership_attack", "")
        attack_cls = MIA_ATTACKS.get(_normalize_name(attack_name))
        if attack_cls is None:
            return None
        return attack_cls(config=self.config)

    def poison_data(self, *args, **kwargs):
        if self.poison_attack is None:
            return None
        return self.poison_attack.poison_data(*args, **kwargs)

    def poison_model(self, *args, **kwargs):
        if self.poison_attack is None:
            return None
        return self.poison_attack.poison_model(*args, **kwargs)

    def infer(self, *args, **kwargs):
        if self.mia_attack is None:
            return None
        return self.mia_attack.infer(*args, **kwargs)
