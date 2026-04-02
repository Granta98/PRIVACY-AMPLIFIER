import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import softmax

from attacklib.manager import AttackManager

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


class FederatedClient:
    def __init__(self, client_id, model, train_data, test_data, device, config):
        self.client_id = client_id
        self.model = model
        self.train_data = train_data
        self.test_data = test_data
        self.device = device
        self.config = config
        self.attack_manager = AttackManager(config)
        self.poison_attack = self.attack_manager.poison_attack

        self.is_malicious = client_id in config.malicious_clients
        self.poisoned_sample_indices = set()
        self.current_round = 0

        self.dp = config.dp
        self.sigma = config.sigma

        lr = config.learning_rate / 10 if config.algorithm == "fedsgd" else config.learning_rate
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )

        if self.is_malicious:
            attack_name = getattr(getattr(config, "poison_args", None), "attack_name", config.attack_type)
            print(f"Client {client_id} is malicious (attack_type={attack_name})")
            self._initialize_poison_indices()
        else:
            print(f"Client {client_id} is normal")

    def _initialize_poison_indices(self):
        if (
            self.poison_attack is None
            or self.config.attack_type in {"model_poisoning", "sign_flipping", "null"}
            or not hasattr(self.train_data, "dataset")
        ):
            return
        dataset = self.train_data.dataset
        base_indices = getattr(dataset, "indices", None)
        if base_indices is None or len(base_indices) == 0:
            return
        base_dataset = getattr(dataset, "dataset", dataset)
        selected = self.poison_attack.select_poison_indices(base_dataset, base_indices)
        self.poisoned_sample_indices = set(int(idx) for idx in selected)

    def _should_poison_this_round(self, current_round):
        if not self.is_malicious or self.poison_attack is None:
            return False
        freq = getattr(self.config, "poison_frequency", 1)
        return freq == 1 or current_round % freq == 0

    def _create_poisoned_loader(self):
        if (
            self.poison_attack is None
            or not hasattr(self.train_data, "dataset")
            or not hasattr(self.train_data.dataset, "indices")
        ):
            return None

        train_indices = self.train_data.dataset.indices
        original_dataset = self.train_data.dataset.dataset
        attack_output = self.attack_manager.poison_data(
            original_dataset,
            train_indices,
            batch_size=self.config.batch_size,
            fixed_poison_samples=self.poisoned_sample_indices if self.poisoned_sample_indices else None,
            return_loader=True,
            num_workers=8,
            pin_memory=True,
        )
        if attack_output is None:
            return None
        if attack_output.extra.get("poisoned_indices"):
            self.poisoned_sample_indices = set(int(idx) for idx in attack_output.extra["poisoned_indices"])
        return attack_output.data

    def train(self, epochs=2, current_round=0):
        self.current_round = current_round
        model = self.model.to(self.device)
        model.train()

        criterion = nn.CrossEntropyLoss().to(self.device)
        should_poison = self._should_poison_this_round(current_round)

        if should_poison and self.is_malicious:
            if self.config.attack_type in {"model_poisoning", "sign_flipping"}:
                train_loader = self.train_data
                print(f"Client {self.client_id} runs model poisoning at round {current_round}")
            else:
                poisoned_loader = self._create_poisoned_loader()
                train_loader = poisoned_loader if poisoned_loader is not None else self.train_data
                print(f"Client {self.client_id} runs data poisoning at round {current_round}")
        else:
            train_loader = self.train_data
            if self.is_malicious:
                print(f"Client {self.client_id} skips poisoning at round {current_round}")

        initial_state = None
        if should_poison and self.is_malicious and self.config.attack_type in {"model_poisoning", "sign_flipping"}:
            initial_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

        for epoch in range(epochs):
            batch_loss = []
            for batch in train_loader:
                if len(batch) == 3:
                    x, labels, data_indices = batch
                else:
                    x, labels = batch
                    data_indices = None

                x, labels = x.to(self.device), labels.to(self.device)
                if (
                    should_poison
                    and self.is_malicious
                    and self.config.attack_type == "clean_label_attack"
                    and hasattr(self.poison_attack, "poison_batch")
                ):
                    x = self.poison_attack.poison_batch(
                        model=model,
                        imgs=x,
                        labels=labels,
                        data_indices=data_indices,
                        device=self.device,
                    )

                self.optimizer.zero_grad()
                outputs = model(x)
                labels = labels.long()
                loss = criterion(outputs, labels)
                loss.backward()

                if self.dp:
                    clipping_norm = getattr(self.config, "clipping_norm", None)
                    self._apply_dp_to_gradients(clipping_norm, self.sigma)

                self.optimizer.step()
                batch_loss.append(loss.item())

            avg_loss = sum(batch_loss) / len(batch_loss) if batch_loss else 0.0
            tag = "[malicious]" if self.is_malicious else "[normal]"
            print(
                f"Client {self.client_id} {tag} | Round {current_round + 1} | "
                f"Epoch {epoch + 1} | Loss: {avg_loss:.6f}"
            )

        if should_poison and self.is_malicious and self.config.attack_type in {"model_poisoning", "sign_flipping"}:
            attack_output = self.attack_manager.poison_model(
                local_state={key: value.detach() for key, value in model.state_dict().items()},
                initial_state=initial_state,
            )
            if attack_output is not None and attack_output.model is not None:
                model.load_state_dict(attack_output.model)

        return {key: value.cpu() for key, value in model.state_dict().items()}

    def _apply_dp_to_gradients(self, clipping_norm, std_dev):
        if clipping_norm is not None and clipping_norm > 0:
            self._clip_gradients_inplace(clipping_norm)
        self._add_noise_to_gradients_inplace(std_dev)

    def _clip_gradients_inplace(self, clipping_threshold):
        total_norm = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        if total_norm > clipping_threshold:
            clip_coef = clipping_threshold / total_norm
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

    def _add_noise_to_gradients_inplace(self, sigma):
        for param in self.model.parameters():
            if param.grad is not None:
                noise = torch.normal(0, sigma, size=param.grad.shape, device=param.grad.device)
                param.grad.data.add_(noise)

    def test(self, test_data, is_test=False):
        model = self.model
        start_time = time.time()
        model.to(self.device)
        model.eval()

        if is_test:
            rescaled_list = []
            logits_list = []
            loss_list = []
            conf_list = []
            acc_list = []

        metrics = {"test_correct": 0, "test_loss": 0, "test_total": 0}
        criterion = (
            nn.CrossEntropyLoss(reduction="none").to(self.device)
            if is_test
            else nn.CrossEntropyLoss().to(self.device)
        )

        with torch.no_grad():
            for x, target in test_data:
                count = len(x)
                x = x.to(self.device)
                target = target.to(self.device)
                pred = model(x)
                target = target.long()
                loss = criterion(pred, target)

                _, predicted = torch.max(pred, -1)
                correct = predicted.eq(target)
                metrics["test_correct"] += correct.sum().item()
                metrics["test_loss"] += loss.sum().item()
                metrics["test_total"] += target.size(0)

                if is_test:
                    loss_list.append(loss)
                    acc_list.append(correct)
                    target_cpu = target.to("cpu")
                    logits_list.append(pred[np.arange(count), target_cpu])
                    confidence = softmax(pred.detach().cpu().numpy(), axis=1)
                    confidence_correct = confidence[np.arange(count), target_cpu]
                    conf_list.append(confidence_correct)
                    confidence[np.arange(count), target_cpu] = 0
                    confidence_wrong = np.sum(confidence, axis=1)
                    logit = np.log(confidence_correct + 1e-45) - np.log(confidence_wrong + 1e-45)
                    rescaled_list.append(logit)

        if is_test:
            metrics["save_information"] = {
                "loss": torch.cat(loss_list, dim=0).detach().cpu().numpy().tolist(),
                "logits": torch.cat(logits_list, dim=0).detach().cpu().numpy().tolist(),
                "conf": np.concatenate(conf_list).tolist(),
                "rescaled": np.concatenate(rescaled_list).tolist(),
                "acc": torch.cat(acc_list, dim=0).detach().cpu().numpy().tolist(),
            }
            print(f"time for test loader: {time.time() - start_time}")
        else:
            print(f"time for train loader: {time.time() - start_time}")

        return metrics
