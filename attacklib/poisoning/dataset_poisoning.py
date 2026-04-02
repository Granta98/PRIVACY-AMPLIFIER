from torch.utils.data import DataLoader

from attacklib.base import AttackOutput
from attacklib.poisoning.base import BasePoisoningAttack
from data import PoisonedDataset


class DatasetPoisoningAttack(BasePoisoningAttack):
    def poison_data(
        self,
        dataset,
        indices,
        batch_size=None,
        fixed_poison_samples=None,
        return_loader=False,
        num_workers=0,
        pin_memory=False,
        **kwargs,
    ):
        poison_indices = self.select_poison_indices(dataset, indices, fixed_poison_samples=fixed_poison_samples)
        poisoned_dataset = PoisonedDataset(
            dataset,
            indices,
            float(self.params.get("poison_rate", 0.0)),
            int(self.params["num_classes"]),
            self.attack_type,
            self.config,
            fixed_poison_samples=poison_indices,
        )
        payload = poisoned_dataset
        if return_loader:
            payload = DataLoader(
                poisoned_dataset,
                batch_size=batch_size or int(self.params.get("batch_size", 32)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        return AttackOutput(data=payload, extra={"poisoned_indices": poison_indices})
