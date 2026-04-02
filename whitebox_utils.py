import glob
import os
import pickle
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset


TargetLike = Union[torch.Tensor, Sequence, List, Tuple]


class WhiteBoxAttackModel(nn.Module):
    def __init__(self, class_num: int, total: int):
        super().__init__()

        self.Output_Component = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(class_num, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.Loss_Component = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.Gradient_Component = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Conv2d(1, 1, kernel_size=5, padding=2),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(total, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.Label_Component = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(class_num, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        self.Encoder_Component = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        output: torch.Tensor,
        loss: torch.Tensor,
        gradient: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        output_result = self.Output_Component(output)
        loss_result = self.Loss_Component(loss)
        gradient_result = self.Gradient_Component(gradient)
        label_result = self.Label_Component(label)
        final_inputs = torch.cat((output_result, loss_result, gradient_result, label_result), 1)
        return self.Encoder_Component(final_inputs)


def _weights_init(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.fill_(0)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def resolve_class_count(num_classes: Union[int, List[int]]) -> int:
    return num_classes if isinstance(num_classes, int) else int(num_classes[0])


def format_metric(metric: Union[float, int, List, Tuple]) -> str:
    if isinstance(metric, (int, float)):
        return f"{metric:.4f}"
    if isinstance(metric, (list, tuple)):
        formatted = []
        for item in metric:
            if isinstance(item, (int, float)):
                formatted.append(f"{item:.4f}")
            else:
                formatted.append(str(item))
        return "[" + ", ".join(formatted) + "]"
    return str(metric)


def unwrap_targets(targets: TargetLike) -> torch.Tensor:
    if isinstance(targets, (list, tuple)):
        return unwrap_targets(targets[0])
    return targets


def get_last_weight_parameter(model: nn.Module) -> nn.Parameter:
    for name, parameter in reversed(list(model.named_parameters())):
        if "weight" in name:
            return parameter
    raise RuntimeError("No weight parameter found for white-box feature extraction.")


def get_whitebox_gradient_feature_size(model: nn.Module) -> int:
    shape = get_last_weight_parameter(model).shape
    if len(shape) != 2:
        raise RuntimeError(
            "White-box attack expects the final weight tensor to be 2D, "
            f"but got shape {tuple(shape)}."
        )
    return (shape[0] // 2) * (shape[1] // 2)


def compute_whitebox_features(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: TargetLike,
    device: torch.device,
    num_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    criterion = nn.CrossEntropyLoss(reduction="none")
    inputs = inputs.to(device)
    targets_tensor = unwrap_targets(targets).to(device)

    model.eval()
    outputs = model(inputs)
    losses = criterion(outputs, targets_tensor)
    last_weight = get_last_weight_parameter(model)

    gradients: List[torch.Tensor] = []
    model.zero_grad(set_to_none=True)
    for index, sample_loss in enumerate(losses):
        model.zero_grad(set_to_none=True)
        sample_loss.backward(retain_graph=index != len(losses) - 1)
        gradients.append(last_weight.grad.detach().clone().unsqueeze(0).unsqueeze(0))
    model.zero_grad(set_to_none=True)

    sorted_outputs, _ = torch.sort(outputs.detach(), descending=True)
    losses_tensor = losses.detach().unsqueeze(1)
    labels = torch.zeros(sorted_outputs.size(0), num_classes, device=device)
    labels.scatter_(1, targets_tensor.unsqueeze(1), 1)
    return sorted_outputs, losses_tensor, torch.cat(gradients, dim=0), labels.detach()


def evaluate_single_client(
    client,
    target_model: nn.Module,
    attack_model: nn.Module,
    device: torch.device,
    num_classes: int,
    batch_size: int,
) -> Dict[str, float]:
    subsets = []
    if len(client.train_subset) > 0:
        subsets.append((client.train_subset, 1))
    if len(client.test_subset) > 0:
        subsets.append((client.test_subset, 0))

    if not subsets:
        return {"samples": 0, "accuracy": float("nan"), "f1": float("nan"), "roc_auc": float("nan")}

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []

    attack_model.eval()
    target_model.eval()

    for subset, membership in subsets:
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=2)
        for inputs, targets in loader:
            outputs, losses, gradients, labels = compute_whitebox_features(
                target_model, inputs, targets, device, num_classes
            )
            members = torch.full((outputs.size(0),), membership, dtype=torch.long, device=device)
            with torch.no_grad():
                logits = attack_model(outputs, losses, gradients, labels)
                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = logits.argmax(dim=1)

            y_true.extend(members.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    total = len(y_true)
    if total == 0:
        return {"samples": 0, "accuracy": float("nan"), "f1": float("nan"), "roc_auc": float("nan")}

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_prob_arr = np.array(y_prob)
    accuracy = float((y_true_arr == y_pred_arr).mean())
    unique_labels = np.unique(y_true_arr)
    tpr_001 = float("nan")
    tpr_005 = float("nan")

    if unique_labels.size > 1:
        f1 = float(f1_score(y_true_arr, y_pred_arr))
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)

        def get_tpr_at_threshold(threshold: float) -> float:
            idx = np.where(fpr <= threshold)[0]
            if idx.size == 0:
                return float("nan")
            return float(tpr[idx[-1]])

        tpr_001 = get_tpr_at_threshold(0.001)
        tpr_005 = get_tpr_at_threshold(0.005)
    else:
        f1 = float("nan")
        roc_auc = float("nan")

    return {
        "samples": total,
        "accuracy": accuracy,
        "f1": f1,
        "roc_auc": roc_auc,
        "tpr_001": tpr_001,
        "tpr_005": tpr_005,
    }


def evaluate_other_clients(
    partitions: Sequence,
    attack_client_idx: int,
    target_model: nn.Module,
    attack_model: nn.Module,
    device: torch.device,
    num_classes: int,
    batch_size: int,
) -> Dict[int, Dict[str, float]]:
    summary: Dict[int, Dict[str, float]] = {}
    for idx, client in enumerate(partitions):
        if idx == attack_client_idx:
            continue
        metrics = evaluate_single_client(client, target_model, attack_model, device, num_classes, batch_size)
        summary[idx] = metrics
        if metrics["samples"] > 0:
            print(
                f"[Cross-client] client={idx} samples={metrics['samples']} "
                f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
                f"roc_auc={metrics['roc_auc']:.4f} "
                f"tpr@0.1%={metrics['tpr_001']:.4f} tpr@0.5%={metrics['tpr_005']:.4f}"
            )
        else:
            print(f"[Cross-client] client={idx} has no data for evaluation.")
    return summary


def get_attack_dataset_without_shadow(train_set, test_set, batch_size: int):
    mem_length = len(train_set) // 2
    nonmem_length = len(test_set) // 2
    mem_test_length = len(train_set) - mem_length
    nonmem_test_length = len(test_set) - nonmem_length

    mem_train, mem_test = torch.utils.data.random_split(train_set, [mem_length, mem_test_length])
    nonmem_train, nonmem_test = torch.utils.data.random_split(test_set, [nonmem_length, nonmem_test_length])
    mem_train = list(mem_train)
    mem_test = list(mem_test)
    nonmem_train = list(nonmem_train)
    nonmem_test = list(nonmem_test)

    for index in range(len(mem_train)):
        mem_train[index] = mem_train[index] + (1,)
    for index in range(len(nonmem_train)):
        nonmem_train[index] = nonmem_train[index] + (0,)
    for index in range(len(nonmem_test)):
        nonmem_test[index] = nonmem_test[index] + (0,)
    for index in range(len(mem_test)):
        mem_test[index] = mem_test[index] + (1,)

    attack_train = mem_train + nonmem_train
    attack_test = mem_test + nonmem_test

    attack_trainloader = DataLoader(attack_train, batch_size=batch_size, shuffle=True, num_workers=2)
    attack_testloader = DataLoader(attack_test, batch_size=batch_size, shuffle=True, num_workers=2)
    return attack_trainloader, attack_testloader


def _delete_attack_pickles(attack_sets_prefix: str) -> None:
    for path in glob.glob(attack_sets_prefix + "train.p"):
        os.remove(path)
    for path in glob.glob(attack_sets_prefix + "test.p"):
        os.remove(path)


def _load_attack_target_model(model: nn.Module, checkpoint_path: str, device: torch.device) -> nn.Module:
    model = model.to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def _prepare_whitebox_dataset(
    attack_sets_prefix: str,
    attack_train_loader,
    attack_test_loader,
    shadow_model: nn.Module,
    target_model: nn.Module,
    device: torch.device,
    class_num: int,
) -> None:
    with open(attack_sets_prefix + "train.p", "wb") as handle:
        for inputs, targets, members in attack_train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            features = compute_whitebox_features(shadow_model, inputs, targets, device, class_num)
            pickle.dump((*features, members), handle)

    print("Finished Saving Train Dataset")

    with open(attack_sets_prefix + "test.p", "wb") as handle:
        for inputs, targets, members in attack_test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            features = compute_whitebox_features(target_model, inputs, targets, device, class_num)
            pickle.dump((*features, members), handle)

    print("Finished Saving Test Dataset")


def _compute_attack_metrics(
    ground_truth: List[torch.Tensor],
    predictions: List[torch.Tensor],
    probabilities: List[torch.Tensor],
) -> List[float]:
    gnd = torch.cat(ground_truth, dim=0).cpu().detach().numpy()
    pred = torch.cat(predictions, dim=0).cpu().detach().numpy()
    prob = torch.cat(probabilities, dim=0).cpu().detach().numpy()

    f1 = f1_score(gnd, pred)
    auc = roc_auc_score(gnd, prob)
    fpr, tpr, _ = roc_curve(gnd, prob)
    tpr_at_001 = tpr[np.where(fpr <= 0.001)[0][-1]] if np.any(fpr <= 0.001) else 0.0
    tpr_at_005 = tpr[np.where(fpr <= 0.005)[0][-1]] if np.any(fpr <= 0.005) else 0.0
    return [f1, auc, tpr_at_001, tpr_at_005]


def _save_attack_outputs(
    result_path: str,
    ground_truth: List[torch.Tensor],
    predictions: List[torch.Tensor],
    probabilities: List[torch.Tensor],
) -> None:
    gnd = torch.cat(ground_truth, dim=0).cpu().detach().numpy()
    pred = torch.cat(predictions, dim=0).cpu().detach().numpy()
    prob = torch.cat(probabilities, dim=0).cpu().detach().numpy()
    with open(result_path, "wb") as handle:
        pickle.dump((gnd, pred, prob), handle)


def _train_whitebox_attack_epoch(
    attack_model: nn.Module,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    dataset_path: str,
    device: torch.device,
    save_outputs: bool,
    result_path: str,
) -> List[float]:
    attack_model.train()
    batch_idx = 1
    train_loss = 0.0
    correct = 0
    total = 0
    all_members = []
    all_predictions = []
    all_probabilities = []
    final_result: List[float] = []

    with open(dataset_path, "rb") as handle:
        while True:
            try:
                output, loss, gradient, label, members = pickle.load(handle)
                output = output.to(device)
                loss = loss.to(device)
                gradient = gradient.to(device)
                label = label.to(device)
                members = members.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = attack_model(output, loss, gradient, label)
                losses = criterion(logits, members)
                losses.backward()
                optimizer.step()

                train_loss += losses.item()
                _, predicted = logits.max(1)
                total += members.size(0)
                correct += predicted.eq(members).sum().item()

                if save_outputs:
                    all_members.append(members)
                    all_predictions.append(predicted)
                    all_probabilities.append(torch.softmax(logits, dim=1)[:, 1])

                batch_idx += 1
            except EOFError:
                break

    if save_outputs and all_members:
        final_result.extend(_compute_attack_metrics(all_members, all_predictions, all_probabilities))
        _save_attack_outputs(result_path, all_members, all_predictions, all_probabilities)
        print("Saved Attack Train Ground Truth and Predict Sets")
        print(
            "Train F1: %f\nAUC: %f\nTPR@0.1%%FPR: %f\nTPR@0.5%%FPR: %f"
            % tuple(final_result[:4])
        )

    accuracy = 1.0 * correct / total if total else 0.0
    final_result.append(accuracy)
    avg_loss = train_loss / batch_idx if batch_idx else 0.0
    print("Train Acc: %.3f%% (%d/%d) | Loss: %.3f" % (100.0 * accuracy, correct, total, avg_loss))
    return final_result


def _test_whitebox_attack_epoch(
    attack_model: nn.Module,
    dataset_path: str,
    device: torch.device,
    save_outputs: bool,
    result_path: str,
) -> List[float]:
    attack_model.eval()
    correct = 0
    total = 0
    all_members = []
    all_predictions = []
    all_probabilities = []
    final_result: List[float] = []

    with torch.no_grad():
        with open(dataset_path, "rb") as handle:
            while True:
                try:
                    output, loss, gradient, label, members = pickle.load(handle)
                    output = output.to(device)
                    loss = loss.to(device)
                    gradient = gradient.to(device)
                    label = label.to(device)
                    members = members.to(device)

                    logits = attack_model(output, loss, gradient, label)
                    _, predicted = logits.max(1)
                    total += members.size(0)
                    correct += predicted.eq(members).sum().item()

                    if save_outputs:
                        all_members.append(members)
                        all_predictions.append(predicted)
                        all_probabilities.append(torch.softmax(logits, dim=1)[:, 1])
                except EOFError:
                    break

    if save_outputs and all_members:
        final_result.extend(_compute_attack_metrics(all_members, all_predictions, all_probabilities))
        _save_attack_outputs(result_path, all_members, all_predictions, all_probabilities)
        print("Saved Attack Test Ground Truth and Predict Sets")
        print(
            "Test F1: %f\nAUC: %f\nTPR@0.1%%FPR: %f\nTPR@0.5%%FPR: %f"
            % tuple(final_result[:4])
        )

    accuracy = 1.0 * correct / total if total else 0.0
    final_result.append(accuracy)
    print("Test Acc: %.3f%% (%d/%d)" % (100.0 * accuracy, correct, total))
    return final_result


def run_passive_whitebox_attack(
    target_checkpoint_path: str,
    attack_path: str,
    device: torch.device,
    attack_trainloader,
    attack_testloader,
    target_model: nn.Module,
    attack_model: nn.Module,
    refresh_attack_set: bool,
    num_classes: int,
    epochs: int = 50,
) -> Tuple[List[float], List[float]]:
    model_path = attack_path + "_meminf_attack2.pth"
    result_path = attack_path + "_meminf_attack2.p"
    attack_sets_prefix = attack_path + "_meminf_attack_mode2_"

    target_model = _load_attack_target_model(target_model, target_checkpoint_path, device)

    attack_model = attack_model.to(device)
    torch.manual_seed(0)
    attack_model.apply(_weights_init)
    attack_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(attack_model.parameters(), lr=1e-5)

    if refresh_attack_set:
        _delete_attack_pickles(attack_sets_prefix)
        _prepare_whitebox_dataset(
            attack_sets_prefix,
            attack_trainloader,
            attack_testloader,
            target_model,
            target_model,
            device,
            num_classes,
        )

    train_dataset_path = attack_sets_prefix + "train.p"
    test_dataset_path = attack_sets_prefix + "test.p"

    for epoch in range(epochs):
        save_outputs = epoch == epochs - 1
        print("Epoch %d :" % (epoch + 1))
        res_train = _train_whitebox_attack_epoch(
            attack_model,
            optimizer,
            attack_criterion,
            train_dataset_path,
            device,
            save_outputs,
            result_path,
        )
        res_test = _test_whitebox_attack_epoch(
            attack_model,
            test_dataset_path,
            device,
            save_outputs,
            result_path,
        )

    torch.save(attack_model.state_dict(), model_path)
    print("Saved Attack Model")
    return res_train, res_test


def run_meminf_attack(
    args,
    device: torch.device,
    num_classes: Union[int, List[int]],
    target_model: nn.Module,
    target_train: Dataset,
    target_test: Dataset,
    target_path: str,
) -> Tuple[List[float], List[float], WhiteBoxAttackModel, int]:
    attack_trainloader, attack_testloader = get_attack_dataset_without_shadow(
        target_train, target_test, args.attack_batch_size
    )

    total = get_whitebox_gradient_feature_size(target_model)
    class_dim = resolve_class_count(num_classes)
    attack_model = WhiteBoxAttackModel(class_dim, total)
    refresh_attack_set = bool(args.attack_sets_refresh)

    res_train, res_test = run_passive_whitebox_attack(
        target_path + "_target.pth",
        target_path,
        device,
        attack_trainloader,
        attack_testloader,
        target_model,
        attack_model,
        refresh_attack_set,
        class_dim,
    )

    attack_model_path = target_path + "_meminf_attack2.pth"
    attack_model.load_state_dict(torch.load(attack_model_path, map_location=device))
    attack_model.to(device)
    attack_model.eval()
    return res_train, res_test, attack_model, class_dim
