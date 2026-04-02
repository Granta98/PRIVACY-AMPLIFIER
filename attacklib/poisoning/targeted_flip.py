from attacklib.poisoning.dataset_poisoning import DatasetPoisoningAttack


class TargetedFlipAttack(DatasetPoisoningAttack):
    name = "TargetedFlip"
    attack_type = "targeted_flip"
