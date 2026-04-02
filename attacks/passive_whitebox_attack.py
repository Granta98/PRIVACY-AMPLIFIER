import argparse
import copy
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from data import load_dataset
from model import create_model
from whitebox_utils import evaluate_other_clients, format_metric, run_meminf_attack
from utils import load_clients_from_pkl, save_attack_metrics_to_excel


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load clients from data_splits.pkl and run passive white-box attack"
    )
    parser.add_argument(
        "--pkl_file",
        type=str,
        default=(
            "num_results/exp_resnet18_cifar10_p20_r200_e1_fedavg_iidk_without_res_clean_label_attack_p40_mal1_no_defense_no_augmentation_1/data_splits.pkl"
        ),
        help="Path to data_splits.pkl",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=(
            "num_results/exp_resnet18_cifar10_p20_r200_e1_fedavg_iidk_without_res_clean_label_attack_p40_mal1_no_defense_no_augmentation_1/config.yaml"
        ),
        help="Optional path to config.yaml",
    )
    parser.add_argument(
        "--model_file",
        type=str,
        default=(
            "num_results/exp_resnet18_cifar10_p20_r200_e1_fedavg_iidk_without_res_clean_label_attack_p40_mal1_no_defense_no_augmentation_1/final_model.pth"
        ),
        help="Path to model weights",
    )
    parser.add_argument(
        "--metrics_file",
        type=str,
        default=None,
        help="Optional path to the metrics Excel file",
    )
    return parser.parse_args()


def build_participation_sets(all_data: ConcatDataset, clients: dict):
    participation_sets = []
    for cid in sorted(clients.keys()):
        info = clients[cid]
        train_subset = Subset(all_data, list(info.get("train_indices", [])))
        test_subset = Subset(all_data, list(info.get("test_indices", [])))
        participation_sets.append(
            SimpleNamespace(
                cid=cid,
                train_subset=train_subset,
                test_subset=test_subset,
                train_loader=None,
                test_loader=None,
                num_train=len(train_subset),
            )
        )
    if not participation_sets:
        raise RuntimeError("Failed to build any clients from the split file.")
    return participation_sets


def aggregate_cross_client_metrics(participation_sets, cross_client_metrics):
    per_client_records = []
    avg_acc = avg_auc = avg_tpr_001 = avg_tpr_005 = None

    if not cross_client_metrics:
        return per_client_records, {
            "avg_cross_client_accuracy": avg_acc,
            "avg_cross_client_roc_auc": avg_auc,
            "avg_cross_client_tpr_001": avg_tpr_001,
            "avg_cross_client_tpr_005": avg_tpr_005,
        }

    valid_acc = []
    valid_auc = []
    valid_tpr_001 = []
    valid_tpr_005 = []

    for idx, metrics in cross_client_metrics.items():
        client_id = participation_sets[idx].cid if idx < len(participation_sets) else None
        per_client_records.append({"client_index": idx, "client_id": client_id, "metrics": metrics})

        acc = metrics.get("accuracy")
        auc = metrics.get("roc_auc")
        tpr_001 = metrics.get("tpr_001")
        tpr_005 = metrics.get("tpr_005")

        if acc is not None and not np.isnan(acc):
            valid_acc.append(acc)
        if auc is not None and not np.isnan(auc):
            valid_auc.append(auc)
        if tpr_001 is not None and not np.isnan(tpr_001):
            valid_tpr_001.append(tpr_001)
        if tpr_005 is not None and not np.isnan(tpr_005):
            valid_tpr_005.append(tpr_005)

    if valid_acc:
        avg_acc = float(np.mean(valid_acc))
        print(f"\nAverage cross-client attack accuracy: {avg_acc:.4f}")
    if valid_auc:
        avg_auc = float(np.mean(valid_auc))
        print(f"Average cross-client ROC-AUC: {avg_auc:.4f}")
    if valid_tpr_001:
        avg_tpr_001 = float(np.mean(valid_tpr_001))
        print(f"Average cross-client TPR@0.1%FPR: {avg_tpr_001:.4f}")
    if valid_tpr_005:
        avg_tpr_005 = float(np.mean(valid_tpr_005))
        print(f"Average cross-client TPR@0.5%FPR: {avg_tpr_005:.4f}")

    averages = {
        "avg_cross_client_accuracy": avg_acc,
        "avg_cross_client_roc_auc": avg_auc,
        "avg_cross_client_tpr_001": avg_tpr_001,
        "avg_cross_client_tpr_005": avg_tpr_005,
    }
    return per_client_records, averages


def main():
    args = parse_arguments()

    config = Config()
    config.from_yaml(Path(args.config_file))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_model = create_model(config.model_name, config.num_classes, config.input_channels).to(device)
    model_path = Path(args.model_file)
    target_model.load_state_dict(torch.load(model_path, map_location=device))

    trainset, testset = load_dataset(config.dataset)
    all_data = ConcatDataset([trainset, testset])

    clients = load_clients_from_pkl(args.pkl_file, args.config_file)
    participation_sets = build_participation_sets(all_data, clients)

    attack_client_id = 0
    if attack_client_id >= len(participation_sets):
        raise ValueError(
            f"Attack client index {attack_client_id} is out of range. Total clients: {len(participation_sets)}"
        )

    attack_partition = participation_sets[attack_client_id]
    attack_client_info = clients.get(attack_client_id, {})
    original_train_indices = list(attack_client_info.get("train_indices", []))
    poison_indices = set(int(idx) for idx in attack_client_info.get("poison_indices", []))
    clean_train_indices = [idx for idx in original_train_indices if idx not in poison_indices]
    if not clean_train_indices and original_train_indices:
        clean_train_indices = original_train_indices
        print(f"Client {attack_client_id} has no clean samples. Falling back to full train data.")

    attack_train_data = Subset(all_data, clean_train_indices)
    attack_test_data = attack_partition.test_subset
    print(
        f"Client {attack_client_id}: clean train {len(attack_train_data)} "
        f"(total train {len(original_train_indices)}, poisoned {len(poison_indices)}), "
        f"test {len(attack_test_data)}"
    )

    target_model_for_attack = copy.deepcopy(target_model).to(device)
    attack_args = SimpleNamespace(attack_batch_size=config.batch_size, attack_sets_refresh=True)

    attack_dir = model_path.parent / "passive_whitebox_attack"
    attack_dir.mkdir(parents=True, exist_ok=True)
    target_path = attack_dir / f"client_{attack_client_id}"
    target_path_base = str(target_path)
    metrics_path = Path(args.metrics_file) if args.metrics_file else Path(target_path_base + "_metrics.xlsx")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    target_checkpoint = Path(target_path_base + "_target.pth")
    shutil.copyfile(model_path, target_checkpoint)

    res_train, res_test, attack_model, class_dim = run_meminf_attack(
        attack_args,
        device,
        config.num_classes,
        target_model_for_attack,
        attack_train_data,
        attack_test_data,
        target_path_base,
    )

    print("\nMembership inference attack complete.")
    print(f"Train attack accuracy: {format_metric(res_train)}")
    print(f"Test attack accuracy:  {format_metric(res_test)}")

    cross_client_metrics = evaluate_other_clients(
        participation_sets,
        attack_client_id,
        target_model_for_attack,
        attack_model,
        device,
        class_dim,
        attack_args.attack_batch_size,
    )

    per_client_records, averages = aggregate_cross_client_metrics(participation_sets, cross_client_metrics)
    metrics_payload = {
        "summary": {
            "attack_client_id": attack_client_id,
            "train_attack_accuracy": res_train,
            "test_attack_accuracy": res_test,
            **averages,
        },
        "per_client": per_client_records,
    }

    save_attack_metrics_to_excel(metrics_payload, metrics_path)
    print(f"Attack metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
