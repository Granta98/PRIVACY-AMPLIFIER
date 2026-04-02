from attacklib.poisoning.dataset_poisoning import DatasetPoisoningAttack


class LabelFlipAttack(DatasetPoisoningAttack):
    name = "LabelFlip"
    attack_type = "label_flip"
