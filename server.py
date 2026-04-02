import numpy as np
import torch
import torch.nn as nn

from defenselib import DefenseManager


class FederatedServer:
    def __init__(self, global_model, device, config):
        self.global_model = global_model
        self.device = device
        self.config = config
        self.defense_manager = DefenseManager(config)

    def select_participants(self, all_clients, round_idx):
        num_total = len(all_clients)
        if self.config.participation_ratio < 1.0:
            num_participants = max(
                self.config.min_participants,
                min(int(num_total * self.config.participation_ratio), num_total),
            )
        else:
            num_participants = num_total

        if self.config.max_participants is not None:
            num_participants = min(num_participants, self.config.max_participants)
        num_participants = min(num_participants, num_total)

        participant_indices = np.random.choice(num_total, size=num_participants, replace=False)
        participants = [all_clients[i] for i in participant_indices]
        print(f"Round {round_idx + 1}: selected {num_participants}/{num_total} clients")
        print(f"  Client IDs: {sorted(participant_indices.tolist())}")
        return participants, participant_indices

    def aggregate_models(self, client_models, client_ids=None):
        return self.defense_manager.aggregate(client_models, self.global_model, self.device)

    def broadcast_model(self, client_models):
        global_state = self.global_model.state_dict()
        for client_model in client_models:
            client_model.load_state_dict(global_state)

    def evaluate(self, dataloader) -> float:
        if len(dataloader) == 0:
            return 0.0

        model = self.global_model
        model.eval()
        correct = 0
        total = 0
        criterion = nn.CrossEntropyLoss()
        running_loss = 0.0

        with torch.no_grad():
            for inputs, targets in dataloader:
                if isinstance(targets, list):
                    targets = targets[0]
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        acc = correct / total if total else 0.0
        avg_loss = running_loss / max(1, len(dataloader))
        print(f"[Eval] size={total} loss={avg_loss:.4f} acc={acc:.4f}")
        return acc

    def save_mia_metrics(
        self,
        client,
        client_id,
        round_idx,
        global_state,
        list_dict,
        mia_dataset,
        mia_test_loader,
        testset_idx,
        results_dir,
        watch_train_id,
        watch_val_id,
        model=None,
    ):
        if getattr(self.config, "MIA_mode", 0) != 1:
            return
        from utils import save_mia_metrics as _save_mia_metrics

        return _save_mia_metrics(
            client=client,
            client_id=client_id,
            round_idx=round_idx,
            global_state=global_state,
            list_dict=list_dict,
            mia_dataset=mia_dataset,
            mia_test_loader=mia_test_loader,
            testset_idx=testset_idx,
            results_dir=results_dir,
            watch_train_id=watch_train_id,
            watch_val_id=watch_val_id,
            config=self.config,
            model=model,
        )
