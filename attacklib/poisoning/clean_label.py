import torch
from torch.utils.data import DataLoader

from attacklib.base import AttackOutput
from attacklib.poisoning.base import BasePoisoningAttack
from attacklib.poisoning.indexed_subset import IndexedSubset
from utils import _add_four_corner_trigger, _l2_pgd


class CleanLabelAttack(BasePoisoningAttack):
    name = "CleanLabel"
    attack_type = "clean_label_attack"

    def __init__(self, config=None, **params):
        super().__init__(config=config, **params)
        self.active_poisoned_samples = set()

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
        self.active_poisoned_samples = set(poison_indices)
        wrapped_dataset = IndexedSubset(dataset, indices)
        payload = wrapped_dataset
        if return_loader:
            payload = DataLoader(
                wrapped_dataset,
                batch_size=batch_size or int(self.params.get("batch_size", 32)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        return AttackOutput(data=payload, extra={"poisoned_indices": poison_indices})

    def poison_batch(self, model, imgs, labels, data_indices, device):
        target_label = self.params.get("source_label")
        if target_label is None:
            target_label = self.params.get("target_label", 0)
        mask = labels == int(target_label)
        if data_indices is not None:
            selected = [int(idx) in self.active_poisoned_samples for idx in data_indices]
            poisoned_mask = torch.tensor(selected, device=device, dtype=torch.bool)
            mask = mask & poisoned_mask
        if not mask.any():
            return imgs

        selected_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
        if selected_indices.numel() == 0:
            return imgs

        x_target = imgs[selected_indices]
        y_target = labels[selected_indices]
        x_adv = _l2_pgd(
            model,
            x_target,
            y_target,
            eps=float(self.params.get("clean_label_eps", 2.3529)),
            alpha=float(self.params.get("clean_label_alpha", 0.0353)),
            steps=int(self.params.get("clean_label_steps", 100)),
            device=device,
        )
        x_poison = torch.stack(
            [
                _add_four_corner_trigger(
                    x_adv[i].detach().cpu(),
                    amplitude=float(self.params.get("clean_label_trigger_amp", 0.7)),
                    size=int(self.params.get("clean_label_trigger_size", 4)),
                )
                for i in range(x_adv.size(0))
            ],
            dim=0,
        ).to(device)

        poisoned_imgs = imgs.clone()
        poisoned_imgs[selected_indices] = x_poison
        return poisoned_imgs
