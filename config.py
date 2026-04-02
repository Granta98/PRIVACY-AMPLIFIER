from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import random
import torch
import yaml

from data import get_dataset_config


def _parse_percent(value):
    if value is None:
        return 0.0
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.endswith("%"):
            return float(stripped[:-1]) / 100.0
        return float(stripped)
    return float(value)


def _ensure_int_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [int(item) for item in value]
    return [int(value)]


def _normalize_name(name):
    return str(name or "").replace("-", "").replace("_", "").replace(" ", "").lower()


@dataclass
class PoisonArgs:
    enable_attack: bool = False
    attack_type: str = "data_poisoning"
    attack_name: str = "LabelFlip"
    malicious_client_percent: float = 0.0
    poison_rate: float = 0.0
    source_label: Optional[int] = None
    target_label: Optional[int] = None

    @classmethod
    def from_dict(cls, data):
        if not data:
            return cls()
        return cls(
            enable_attack=bool(data.get("enable_attack", False)),
            attack_type=str(data.get("attack_type", "data_poisoning")),
            attack_name=str(data.get("attack_name", "LabelFlip")),
            malicious_client_percent=_parse_percent(data.get("malicious_client_percent", 0.0)),
            poison_rate=float(data.get("poison_rate", data.get("poison_ratio", 0.0))),
            source_label=data.get("source_label"),
            target_label=data.get("target_label"),
        )

    def to_dict(self):
        return asdict(self)


@dataclass
class MIAArgs:
    enable_attack: bool = False
    attacker_role: str = "server"
    mia_name: str = "Grad-Cosine"
    visibility: str = "per_client_update"
    target_client: List[int] = field(default_factory=list)
    infer_rounds: List[int] = field(default_factory=list)
    metrics: List[str] = field(default_factory=lambda: ["AUC", "TPR"])

    @classmethod
    def from_dict(cls, data):
        if not data:
            return cls()
        return cls(
            enable_attack=bool(data.get("enable_attack", False)),
            attacker_role=str(data.get("attacker_role", "server")),
            mia_name=str(data.get("mia_name", "Grad-Cosine")),
            visibility=str(data.get("visibility", "per_client_update")),
            target_client=_ensure_int_list(data.get("target_client", [])),
            infer_rounds=_ensure_int_list(data.get("infer_rounds", [])),
            metrics=[str(metric) for metric in data.get("metrics", ["AUC", "TPR"])],
        )

    def to_dict(self):
        return asdict(self)


class Config:
    def __init__(self):
        self.num_parties = 4
        self.num_rounds = 100
        self.epochs_per_round = 1
        self.train_ratio = 0.3
        self.test_ratio = 0.3
        self.algorithm = "fedavg"

        self.partitioning = "iidk"
        self.dirichlet_alpha = 0.5

        self.participation_ratio = 1.0
        self.min_participants = 1
        self.max_participants = None

        self.malicious_clients = []
        self.attack_type = "label_flip"
        self.poison_ratio = 0.4
        self.poison_frequency = 1
        self.enable_data_augmentation = True
        self.source_label = None

        self.clean_label_eps = 2.3529
        self.clean_label_alpha = 0.0353
        self.clean_label_steps = 100
        self.clean_label_trigger_amp = 0.7
        self.clean_label_trigger_size = 4

        self.trigger_size = 5
        self.trigger_color = (255, 255, 255)
        self.trigger_position = "bottom_right"
        self.target_label = 0

        self.sign_flipping_scale = 1.0
        self.gaussian_noise_mean = 0.0
        self.gaussian_noise_std = 0.1
        self.gaussian_noise_scale = 1.0

        self.defense_method = None
        self.trim_ratio = 0.1
        self.krum_f = 1

        self.dp = False
        self.sigma = 0.1
        self.clipping_norm = 1.0

        self.model_name = "resnet56"
        self.dataset = "cifar10"
        self.batch_size = 32
        self.learning_rate = 0.001
        self.momentum = 0.9
        self.weight_decay = 0.0001
        self.adam_beta1 = 0.9
        self.adam_beta2 = 0.999
        self.adam_eps = 1e-8

        self.num_classes = 10
        self.input_channels = 3
        self.input_size = 32

        self.seed = 42
        self.device = "auto"
        self.output_dir = "results"
        self.number_workers = 1

        self.membership_attack = ""
        self.attack_client = 0
        self.MIA_mode = 0
        self.cosine_attack = False
        self.watch_client_id = 0
        self.mia_model_source = "local"

        self.poison_args = PoisonArgs(
            enable_attack=True,
            attack_type="data_poisoning",
            attack_name="LabelFlip",
            malicious_client_percent=0.0,
            poison_rate=self.poison_ratio,
            source_label=self.source_label,
            target_label=self.target_label,
        )
        self.mia_args = MIAArgs()

    def from_dict(self, config_dict):
        poison_cfg = config_dict.get("poison_args")
        mia_cfg = config_dict.get("mia_args")

        for key, value in config_dict.items():
            if key in {"poison_args", "mia_args"}:
                continue
            if hasattr(self, key):
                setattr(self, key, value)

        if poison_cfg is not None:
            self.poison_args = PoisonArgs.from_dict(poison_cfg)
        if mia_cfg is not None:
            self.mia_args = MIAArgs.from_dict(mia_cfg)

        self.refresh_attack_views()
        self._update_dataset_params()
        return self

    def from_yaml(self, yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as file:
            config_dict = yaml.safe_load(file)
        return self.from_dict(config_dict)

    def to_dict(self):
        result = {}
        for key, value in self.__dict__.items():
            if key.startswith("_"):
                continue
            if isinstance(value, (PoisonArgs, MIAArgs)):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def save_yaml(self, yaml_path):
        with open(yaml_path, "w", encoding="utf-8") as file:
            yaml.dump(self.to_dict(), file, default_flow_style=False, allow_unicode=True)

    def refresh_attack_views(self):
        if self.poison_args and self.poison_args.enable_attack:
            self.attack_type = self._attack_name_to_legacy(self.poison_args.attack_name)
            self.poison_ratio = float(self.poison_args.poison_rate)
            self.source_label = self.poison_args.source_label
            if self.poison_args.target_label is not None:
                self.target_label = int(self.poison_args.target_label)
        else:
            self.attack_type = "null"
            self.poison_ratio = 0.0
            self.source_label = None

        if self.mia_args and self.mia_args.enable_attack:
            self.membership_attack = self._mia_name_to_legacy(self.mia_args.mia_name)
            self.watch_client_id = self.mia_args.target_client[0] if self.mia_args.target_client else 0
            self.attack_client = self.watch_client_id
            self.MIA_mode = 1
            self.mia_model_source = "local" if self.mia_args.visibility == "per_client_update" else "global"
            self.cosine_attack = self.membership_attack in {"grad-cosine", "grad-diff", "avg-cosine"}
        else:
            self.membership_attack = ""
            self.MIA_mode = 0
            self.cosine_attack = False

    def sync_nested_from_legacy(self):
        if self.attack_type and self.attack_type != "null":
            self.poison_args.enable_attack = True
            self.poison_args.attack_name = self._legacy_to_attack_name(self.attack_type)
            if self.attack_type in {"model_poisoning", "sign_flipping"}:
                self.poison_args.attack_type = "model_poisoning"
            else:
                self.poison_args.attack_type = "data_poisoning"
            self.poison_args.poison_rate = float(self.poison_ratio)
            self.poison_args.source_label = self.source_label
            self.poison_args.target_label = self.target_label
        else:
            self.poison_args.enable_attack = False

        if self.membership_attack:
            self.mia_args.enable_attack = True
            self.mia_args.mia_name = self._legacy_to_mia_name(self.membership_attack)
            self.mia_args.target_client = [int(self.watch_client_id)]
            self.mia_args.visibility = "per_client_update" if self.mia_model_source == "local" else "global_model"
        else:
            self.mia_args.enable_attack = False

    def resolve_malicious_clients(self):
        if self.malicious_clients:
            return sorted({int(client_id) for client_id in self.malicious_clients})
        if not self.poison_args.enable_attack:
            return []
        percent = float(self.poison_args.malicious_client_percent)
        if percent <= 0:
            return []
        num_malicious = max(1, int(round(self.num_parties * percent)))
        num_malicious = min(num_malicious, self.num_parties)
        sampled = np.random.choice(self.num_parties, size=num_malicious, replace=False)
        return sorted(int(client_id) for client_id in sampled.tolist())

    def should_collect_mia_for_round(self, round_number):
        if not self.mia_args.enable_attack:
            return False
        infer_rounds = set(int(item) for item in self.mia_args.infer_rounds)
        if _normalize_name(self.mia_args.mia_name) == "avgcosine":
            return not infer_rounds or round_number <= max(infer_rounds)
        return not infer_rounds or round_number in infer_rounds

    def get_target_clients(self):
        if self.mia_args and self.mia_args.target_client:
            return [int(client_id) for client_id in self.mia_args.target_client]
        if self.watch_client_id is not None:
            return [int(self.watch_client_id)]
        return []

    def get_experiment_name(self):
        attack_str = f"{self.attack_type}_p{int(self.poison_ratio * 100)}_mal{len(self.malicious_clients)}"
        defense_str = f"_{self.defense_method}" if self.defense_method else "_no_defense"
        dp_str = "_dp" if self.dp else ""
        algo_str = f"_{self.algorithm}"
        partition_str = f"_{self.partitioning}"
        model_str = f"_{self.model_name}"
        dataset_str = f"_{self.dataset}"
        data_augmentation_str = "_augmentation" if self.enable_data_augmentation else "_no_augmentation"
        poison_frequency_str = f"_{self.poison_frequency}"
        mia_str = ""
        if self.MIA_mode == 1:
            mia_str = f"_mia_{self.mia_model_source}"
        return (
            f"exp{model_str}{dataset_str}_p{self.num_parties}_r{self.num_rounds}_e{self.epochs_per_round}"
            f"{algo_str}{partition_str}_{attack_str}{defense_str}{dp_str}{mia_str}"
            f"{data_augmentation_str}{poison_frequency_str}"
        )

    def _update_dataset_params(self):
        try:
            dataset_config = get_dataset_config(self.dataset)
            self.num_classes = dataset_config["num_classes"]
            self.input_channels = dataset_config["input_channels"]
            self.input_size = dataset_config["input_size"]
        except Exception:
            if self.dataset == "mnist":
                self.num_classes = 10
                self.input_channels = 1
                self.input_size = 28
            elif self.dataset == "dermnet":
                self.num_classes = 23
                self.input_channels = 3
                self.input_size = 64
            elif self.dataset == "cifar100":
                self.num_classes = 100
                self.input_channels = 3
                self.input_size = 32
            elif self.dataset == "fer2013":
                self.num_classes = 7
                self.input_channels = 1
                self.input_size = 48
            else:
                self.num_classes = 10
                self.input_channels = 3
                self.input_size = 32

    @staticmethod
    def _attack_name_to_legacy(attack_name):
        mapping = {
            "labelflip": "label_flip",
            "randomlabel": "random_label",
            "targetedflip": "targeted_flip",
            "badnets": "badnets",
            "cleanlabel": "clean_label_attack",
            "cleanlabelattack": "clean_label_attack",
            "signflipping": "sign_flipping",
            "modelpoisoning": "model_poisoning",
        }
        normalized = _normalize_name(attack_name)
        return mapping.get(normalized, str(attack_name).lower())

    @staticmethod
    def _legacy_to_attack_name(attack_type):
        mapping = {
            "label_flip": "LabelFlip",
            "random_label": "RandomLabel",
            "targeted_flip": "TargetedFlip",
            "badnets": "BadNets",
            "clean_label_attack": "CleanLabel",
            "sign_flipping": "SignFlipping",
            "model_poisoning": "ModelPoisoning",
        }
        return mapping.get(str(attack_type), str(attack_type))

    @staticmethod
    def _mia_name_to_legacy(mia_name):
        mapping = {
            "gradcosine": "grad-cosine",
            "graddiff": "grad-diff",
            "avgcosine": "avg-cosine",
            "passivewhitebox": "passive_whitebox_attack",
            "passivewhiteboxattack": "passive_whitebox_attack",
            "fedloss": "fed-loss",
            "fedlogit": "fed-logit",
            "fedrescaled": "fed-rescaled",
        }
        normalized = _normalize_name(mia_name)
        return mapping.get(normalized, str(mia_name))

    @staticmethod
    def _legacy_to_mia_name(mia_name):
        mapping = {
            "grad-cosine": "Grad-Cosine",
            "grad-diff": "Grad-Diff",
            "avg-cosine": "Avg-Cosine",
            "passive_whitebox_attack": "PassiveWhiteBox",
            "fed-loss": "fed-loss",
            "fed-logit": "fed-logit",
            "fed-rescaled": "fed-rescaled",
        }
        return mapping.get(str(mia_name), str(mia_name))


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
