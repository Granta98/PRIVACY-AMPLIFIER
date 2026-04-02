from typing import Iterable

import numpy as np

from attacklib.base import BaseAttack


def normalize_indices(indices: Iterable[int]) -> list[int]:
    return [int(idx) for idx in indices]


def get_label(dataset, idx: int) -> int:
    sample = dataset[idx]
    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        label = sample[1]
        return int(label.item()) if hasattr(label, "item") else int(label)
    raise RuntimeError("Unable to resolve label from dataset sample.")


class BasePoisoningAttack(BaseAttack):
    category = "poisoning"
    attack_type = None

    def _candidate_indices(self, dataset, indices):
        source_label = self.params.get("source_label")
        if source_label is None:
            return normalize_indices(indices)
        selected = []
        for idx in normalize_indices(indices):
            try:
                if get_label(dataset, idx) == int(source_label):
                    selected.append(idx)
            except Exception:
                continue
        return selected

    def select_poison_indices(self, dataset, indices, fixed_poison_samples=None):
        candidates = self._candidate_indices(dataset, indices)
        if fixed_poison_samples is not None:
            allowed = set(candidates)
            return sorted(int(idx) for idx in fixed_poison_samples if int(idx) in allowed)

        poison_rate = float(self.params.get("poison_rate", 0.0))
        num_poison = int(len(candidates) * poison_rate)
        if num_poison <= 0 or not candidates:
            return []
        chosen = np.random.choice(candidates, min(num_poison, len(candidates)), replace=False)
        return sorted(int(idx) for idx in chosen)
