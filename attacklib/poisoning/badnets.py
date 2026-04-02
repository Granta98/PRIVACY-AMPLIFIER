from attacklib.poisoning.dataset_poisoning import DatasetPoisoningAttack


class BadNetsAttack(DatasetPoisoningAttack):
    name = "BadNets"
    attack_type = "badnets"
