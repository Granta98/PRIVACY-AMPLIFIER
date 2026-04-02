import csv
from pathlib import Path

import jsonlines
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset


# Data split helpers.
def get_iidk_index(all_index, num_parties, train_ratio, test_ratio):
    """Create IID splits with train, test, and rest subsets."""
    np.random.shuffle(all_index)
    index_per_party = [all_index[idx::num_parties] for idx in range(num_parties)]
    list_dict = {}

    for party in range(num_parties):
        party_index = index_per_party[party]
        num_total = len(party_index)
        splits = {}

        selected_index = np.random.choice(
            party_index, int((train_ratio + test_ratio) * num_total), replace=False
        )

        splits["train"] = selected_index[: int(train_ratio * num_total)]
        splits["test"] = selected_index[int(train_ratio * num_total) : int((train_ratio + test_ratio) * num_total)]
        splits["rest"] = np.array([i for i in party_index if i not in selected_index])
        list_dict[party] = splits

    return list_dict


def get_iid_index_without_rest(all_index, num_parties, train_ratio, test_ratio):
    """Create IID splits with only train and test subsets."""
    np.random.shuffle(all_index)
    index_per_party = [all_index[idx::num_parties] for idx in range(num_parties)]
    list_dict = {}

    for party in range(num_parties):
        party_index = index_per_party[party]
        num_total = len(party_index)
        splits = {}

        selected_index = np.random.choice(
            party_index, int((train_ratio + test_ratio) * num_total), replace=False
        )
        num_train = int(train_ratio * num_total)
        splits["train"] = selected_index[:num_train]
        splits["test"] = selected_index[num_train:]
        list_dict[party] = splits

    return list_dict


def get_dirichlet_index(all_index, Y, num_parties, train_ratio, test_ratio, dirichlet_alpha):
    """Create non-IID splits with Dirichlet label imbalance."""
    Y = np.array(Y)
    idx_batch = [[] for _ in range(num_parties)]
    num_classes = len(np.unique(Y))
    all_index_by_party = {party: [] for party in range(num_parties)}

    for k in range(num_classes):
        idx_k = np.where(Y == k)[0]
        np.random.shuffle(idx_k)

        proportions = np.random.dirichlet(np.repeat(dirichlet_alpha, num_parties))
        proportions = proportions / proportions.sum()
        proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        index_per_party = [
            idx_j + idx.tolist()
            for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))
        ]

        for party in range(num_parties):
            all_index_by_party[party].extend(index_per_party[party])

    list_dict = {}
    for party in range(num_parties):
        splits = {}
        party_index = all_index_by_party[party]
        num_total = len(party_index)

        selected_index = np.random.choice(
            party_index, int((train_ratio + test_ratio) * num_total), replace=False
        )

        splits["train"] = selected_index[: int(train_ratio * num_total)]
        splits["test"] = selected_index[int(train_ratio * num_total) : int((train_ratio + test_ratio) * num_total)]
        splits["rest"] = np.array([i for i in party_index if i not in selected_index])
        list_dict[party] = splits

    return list_dict


def get_dirichlet_index_without_rest(all_index, all_labels, num_parties, train_ratio, test_ratio, dirichlet_alpha):
    """Create non-IID Dirichlet splits with only train and test subsets."""
    Y = np.array(all_labels)
    idx_batch = [[] for _ in range(num_parties)]
    num_classes = len(np.unique(Y))
    all_index_by_party = {party: [] for party in range(num_parties)}

    for k in range(num_classes):
        idx_k = np.where(Y == k)[0]
        np.random.shuffle(idx_k)

        proportions = np.random.dirichlet(np.repeat(dirichlet_alpha, num_parties))
        proportions = proportions / proportions.sum()
        proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        index_per_party = [
            idx_j + idx.tolist()
            for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))
        ]

        for party in range(num_parties):
            all_index_by_party[party].extend(index_per_party[party])

    list_dict = {}
    for party in range(num_parties):
        splits = {}
        party_index = all_index_by_party[party]
        num_total = len(party_index)

        selected_index = np.random.choice(
            party_index, int((train_ratio + test_ratio) * num_total), replace=False
        )
        num_train = int(train_ratio * num_total)
        splits["train"] = selected_index[:num_train]
        splits["test"] = selected_index[num_train:]
        list_dict[party] = splits

    return list_dict


_FER2013_CACHE = {}


def _load_fer2013_csv(csv_path):
    csv_path = Path(csv_path)
    cache_key = str(csv_path.resolve()) if csv_path.exists() else str(csv_path)
    cached = _FER2013_CACHE.get(cache_key)
    if cached is not None:
        return cached

    train_images = []
    train_labels = []
    test_images = []
    test_labels = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            usage = row.get("Usage", "").strip().lower()
            label = int(row["emotion"])
            pixels = row["pixels"]
            image = np.fromstring(pixels, dtype=np.uint8, sep=" ")
            if image.size != 48 * 48:
                continue
            image = image.reshape(48, 48)

            if usage.startswith("train"):
                train_images.append(image)
                train_labels.append(label)
            else:
                test_images.append(image)
                test_labels.append(label)

    train_images = np.stack(train_images) if train_images else np.empty((0, 48, 48), dtype=np.uint8)
    test_images = np.stack(test_images) if test_images else np.empty((0, 48, 48), dtype=np.uint8)
    train_labels = np.array(train_labels, dtype=np.int64)
    test_labels = np.array(test_labels, dtype=np.int64)

    _FER2013_CACHE[cache_key] = (train_images, train_labels, test_images, test_labels)
    return train_images, train_labels, test_images, test_labels


class Fer2013Dataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = idx.item() if idx.numel() == 1 else idx.tolist()
        elif isinstance(idx, np.ndarray):
            idx = idx.item() if idx.size == 1 else idx
        elif isinstance(idx, np.generic):
            idx = int(idx)
        elif isinstance(idx, (list, tuple)) and len(idx) == 1:
            idx = idx[0]
        image = self.images[idx]
        label = int(self.labels[idx])
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0) / 255.0
        return image, label


def get_dataset_config(dataset_name):
    """Return dataset metadata."""
    if dataset_name == "cifar10":
        return {
            "num_classes": 10,
            "input_channels": 3,
            "input_size": 32,
            "mean": (0.49139968, 0.48215827, 0.44653124),
            "std": (0.24703233, 0.24348505, 0.26158768),
        }
    elif dataset_name == "cifar100":
        return {
            "num_classes": 100,
            "input_channels": 3,
            "input_size": 32,
            "mean": (0.50707516, 0.48654887, 0.44091784),
            "std": (0.26733429, 0.25643846, 0.27615047),
        }
    elif dataset_name == "mnist":
        return {
            "num_classes": 10,
            "input_channels": 1,
            "input_size": 28,
            "mean": (0.1307,),
            "std": (0.3081,),
        }
    elif dataset_name == "dermnet":
        return {
            "num_classes": 23,
            "input_channels": 3,
            "input_size": 64,
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
        }
    elif dataset_name == "fer2013":
        return {
            "num_classes": 7,
            "input_channels": 1,
            "input_size": 48,
            "mean": (0.5,),
            "std": (0.5,),
        }
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. Supported: cifar10, cifar100, mnist, dermnet, fer2013"
        )


def load_dataset(dataset_name, root="./data", download=True, data_augmentation=False):
    """Load a dataset by name."""
    dataset_config = get_dataset_config(dataset_name)

    if data_augmentation and dataset_name in ["cifar10", "cifar100"]:
        print("Data augmentation enabled")
        if dataset_name == "cifar10":
            normalize = transforms.Normalize(
                mean=[0.49139968, 0.48215827, 0.44653124],
                std=[0.24703233, 0.24348505, 0.26158768],
            )
        else:
            normalize = transforms.Normalize(
                mean=[0.50707516, 0.48654887, 0.44091784],
                std=[0.26733429, 0.25643846, 0.27615047],
            )

        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.25, contrast=0.8),
                transforms.ToTensor(),
                normalize,
            ]
        )
        test_transform = transforms.Compose(
            [
                transforms.CenterCrop(32),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(dataset_config["mean"], dataset_config["std"]),
            ]
        )
        train_transform = transform
        test_transform = transform

    if dataset_name == "cifar10":
        trainset = torchvision.datasets.CIFAR10(root=root, train=True, download=download, transform=train_transform)
        testset = torchvision.datasets.CIFAR10(root=root, train=False, download=download, transform=test_transform)
    elif dataset_name == "cifar100":
        trainset = torchvision.datasets.CIFAR100(root=root, train=True, download=download, transform=train_transform)
        testset = torchvision.datasets.CIFAR100(root=root, train=False, download=download, transform=test_transform)
    elif dataset_name == "mnist":
        trainset = torchvision.datasets.MNIST(root=root, train=True, download=download, transform=train_transform)
        testset = torchvision.datasets.MNIST(root=root, train=False, download=download, transform=test_transform)
    elif dataset_name == "dermnet":
        import pickle

        train_data_path = Path(root) / "dermnet" / "train_data.pkl"
        test_data_path = Path(root) / "dermnet" / "test_data.pkl"

        if not train_data_path.exists() or not test_data_path.exists():
            raise FileNotFoundError(
                f"Dermnet files not found:\n"
                f"Train: {train_data_path}\n"
                f"Test: {test_data_path}\n"
                f"Run: python create_skin_dataset_separated.py"
            )

        with open(train_data_path, "rb") as f:
            trainset = pickle.load(f)
        with open(test_data_path, "rb") as f:
            testset = pickle.load(f)

        print("Dermnet loaded")
        print(f"  Train: {len(trainset)} images")
        print(f"  Test: {len(testset)} images")
        print(f"  Total: {len(trainset) + len(testset)} images")
    elif dataset_name == "fer2013":
        csv_path = Path(root) / "face" / "fer2013.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"FER2013 file not found: {csv_path}")

        train_images, train_labels, test_images, test_labels = _load_fer2013_csv(csv_path)
        trainset = Fer2013Dataset(train_images, train_labels, transform=train_transform)
        testset = Fer2013Dataset(test_images, test_labels, transform=test_transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return trainset, testset


def append_to_jsonl(file_path, new_data):
    """Append data to a JSONL file."""
    with jsonlines.open(file_path, mode="a") as writer:
        writer.write(new_data)


class PoisonedDataset(Dataset):
    """Dataset wrapper for poisoning attacks."""

    def __init__(
        self,
        original_dataset,
        poison_indices,
        poison_ratio,
        num_classes,
        attack_type="label_flip",
        config=None,
        fixed_poison_samples=None,
    ):
        """
        Args:
            original_dataset: Base dataset.
            poison_indices: Candidate indices to poison.
            poison_ratio: Poison ratio in [0, 1].
            num_classes: Number of classes.
            attack_type: Attack type.
            config: Config object with BadNets settings.
        """
        self.original_dataset = original_dataset
        self.poison_indices = list(poison_indices)
        self.poison_ratio = poison_ratio
        self.num_classes = num_classes
        self.attack_type = attack_type
        self.config = config
        self._mean = None
        self._std = None
        if config is not None:
            dataset_name = getattr(config, "dataset", None)
            if dataset_name:
                try:
                    dataset_cfg = get_dataset_config(dataset_name)
                    self._mean = dataset_cfg.get("mean")
                    self._std = dataset_cfg.get("std")
                except Exception:
                    self._mean = None
                    self._std = None

        if fixed_poison_samples is not None:
            allowed = set(int(idx) for idx in self.poison_indices)
            self.poisoned_samples = {int(idx) for idx in fixed_poison_samples if int(idx) in allowed}
            num_poison = len(self.poisoned_samples)
        else:
            num_poison = int(len(self.poison_indices) * poison_ratio)
            if num_poison > 0:
                self.poisoned_samples = set(
                    int(idx) for idx in np.random.choice(self.poison_indices, num_poison, replace=False)
                )
            else:
                self.poisoned_samples = set()

        if attack_type == "badnets" and config:
            self.trigger_size = config.trigger_size
            self.trigger_color = config.trigger_color
            self.trigger_position = config.trigger_position
            self.target_label = config.target_label

        print(
            f"Created poisoned dataset: type={attack_type}, total={len(poison_indices)}, "
            f"poisoned={num_poison}, ratio={poison_ratio:.2f}"
        )

    def _add_trigger(self, image):
        """Add a BadNets trigger to one image."""
        if isinstance(image, torch.Tensor):
            img = image.detach().clone()
        else:
            img = torch.tensor(image)

        if img.ndim == 2:
            img = img.unsqueeze(0)
        elif img.ndim == 3:
            if img.shape[0] not in (1, 3) and img.shape[-1] in (1, 3):
                img = img.permute(2, 0, 1)
        else:
            raise ValueError("Unsupported image shape for badnets trigger.")

        img = img.float()
        channels, height, width = img.shape
        trigger_size = min(self.trigger_size, height, width)

        if self.trigger_position == "bottom_right":
            x = width - trigger_size
            y = height - trigger_size
        elif self.trigger_position == "top_left":
            x = 0
            y = 0
        elif self.trigger_position == "top_right":
            x = width - trigger_size
            y = 0
        elif self.trigger_position == "bottom_left":
            x = 0
            y = height - trigger_size
        else:
            x = width - trigger_size
            y = height - trigger_size

        trigger_color = getattr(self, "trigger_color", 255)
        if isinstance(trigger_color, (int, float)):
            color_values = [float(trigger_color)]
        else:
            color_values = [float(val) for val in trigger_color] if trigger_color else [255.0]

        if channels == 1:
            color_values = [color_values[0]]
        elif len(color_values) == 1:
            color_values = color_values * channels
        elif len(color_values) != channels:
            color_values = (color_values + [color_values[-1]] * channels)[:channels]

        color_tensor = torch.tensor(color_values, dtype=img.dtype, device=img.device).view(channels, 1, 1)

        def _match_channels(values, target_channels):
            if values.shape[0] == target_channels:
                return values
            if values.shape[0] == 1:
                return values.repeat(target_channels, 1, 1)
            return values[:target_channels]

        if self._mean is not None and self._std is not None:
            mean_tensor = torch.tensor(self._mean, dtype=img.dtype, device=img.device).view(-1, 1, 1)
            std_tensor = torch.tensor(self._std, dtype=img.dtype, device=img.device).view(-1, 1, 1)
            mean_tensor = _match_channels(mean_tensor, channels)
            std_tensor = _match_channels(std_tensor, channels)
            color_tensor = _match_channels(color_tensor, channels)
            trigger_value = (color_tensor / 255.0 - mean_tensor) / std_tensor
        else:
            trigger_value = color_tensor / 255.0

        img[:, y : y + trigger_size, x : x + trigger_size] = trigger_value
        return img

    def __len__(self):
        return len(self.poison_indices)

    def __getitem__(self, idx):
        actual_idx = self.poison_indices[idx]
        data, label = self.original_dataset[actual_idx]

        if actual_idx in self.poisoned_samples:
            if self.attack_type == "label_flip":
                label = (label + 1) % self.num_classes
            elif self.attack_type == "random_label":
                label = np.random.randint(0, self.num_classes)
            elif self.attack_type == "targeted_flip":
                target_label = getattr(self.config, "target_label", 0) if self.config is not None else 0
                label = int(target_label)
            elif self.attack_type == "badnets":
                data = self._add_trigger(data)
                label = self.target_label

        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label)

        return data, label
