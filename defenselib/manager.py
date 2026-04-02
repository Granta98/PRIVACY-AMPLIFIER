from defenselib.aggregators.dnc import DnCDefense
from defenselib.aggregators.fedavg import FedAvgDefense
from defenselib.aggregators.krum import KrumDefense
from defenselib.aggregators.median import MedianDefense
from defenselib.aggregators.trimmed_mean import TrimmedMeanDefense


def _normalize_name(name):
    return str(name or "").replace("-", "").replace("_", "").replace(" ", "").lower()


DEFENSES = {
    "": FedAvgDefense,
    "none": FedAvgDefense,
    "null": FedAvgDefense,
    "fedavg": FedAvgDefense,
    "trimmedmean": TrimmedMeanDefense,
    "median": MedianDefense,
    "krum": KrumDefense,
    "dnc": DnCDefense,
}


class DefenseManager:
    def __init__(self, config):
        self.config = config
        defense_name = _normalize_name(getattr(config, "defense_method", ""))
        defense_cls = DEFENSES.get(defense_name, FedAvgDefense)
        self.defense = defense_cls(config)

    def aggregate(self, client_models, global_model, device):
        return self.defense.aggregate(client_models, global_model, device)
