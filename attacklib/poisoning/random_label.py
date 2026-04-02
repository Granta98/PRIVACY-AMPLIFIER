from attacklib.poisoning.dataset_poisoning import DatasetPoisoningAttack


class RandomLabelAttack(DatasetPoisoningAttack):
    name = "RandomLabel"
    attack_type = "random_label"
