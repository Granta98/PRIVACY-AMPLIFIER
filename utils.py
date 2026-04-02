import glob
import os
import pickle
import random
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import sklearn.metrics as metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from opacus import PrivacyEngine
from torch.utils.data import DataLoader, Subset

from model import create_model

warnings.filterwarnings("ignore")


def compute_p_value(target_value, observed_distribution):
    """Compute p-values element-wise."""
    return np.array(
        [scipy.stats.percentileofscore(observed_distribution, x) / 100 for x in target_value]
    )


def get_trend_slope(y):
    """Compute the slope across epochs."""
    y = y.T
    x = np.arange(1, y.shape[0] + 1)
    X = np.repeat(x[:, np.newaxis], y.shape[1], axis=1)
    slope = np.sum((X - np.mean(X, axis=0)) * (y - np.mean(y, axis=0)), axis=0) / np.sum(
        (X - np.mean(X, axis=0)) ** 2, axis=0
    )
    return slope


def get_roc(train, test):
    """Compute ROC points and AUC."""
    all_t = np.concatenate([train, test])
    all_t = np.append(all_t, [np.max(all_t) + 0.0001, np.min(all_t) - 0.0001])
    all_t.sort()
    tpr = []
    fpr = []
    for t in all_t:
        tpr.append(np.sum(train < t) / len(train))
        fpr.append(np.sum(test < t) / len(test))
    return tpr, fpr, metrics.auc(fpr, tpr)


def population_attack(train, test, pop):
    """Run a population-based attack from train/test/pop signals."""
    train_p = compute_p_value(train, pop)
    test_p = compute_p_value(test, pop)
    return get_roc(train_p, test_p)


def get_low(tpr_list, fpr_list, fpr_t=0.01):
    """Return TPR at a low-FPR threshold."""
    tpr_list = np.array(tpr_list)
    fpr_list = np.array(fpr_list)
    low = tpr_list[np.where(fpr_list < fpr_t)[0][-1]]
    tfpr = fpr_list[np.where(fpr_list < fpr_t)[0][-1]]
    return low, tfpr


def save_info_results_combined(
    alg,
    random_seed,
    client_idx,
    auc_pop,
    train_acc,
    test_acc,
    train_loss,
    test_loss,
    low1,
    low5,
    low10,
    low20,
    low50,
    config=None,
    results_dir=None,
    output_root=None,
):
    """Append attack results to a CSV file."""
    all_dict = {}
    all_dict["dataset"] = config.get("dataset", "cifar10") if config else "cifar10"
    all_dict["model_name"] = config.get("model_name", "resnet56") if config else "resnet56"
    all_dict["num_parties"] = config.get("num_parties", 4) if config else 4
    all_dict["partitioning"] = config.get("partitioning", "iidk") if config else "iidk"
    all_dict["algorithm"] = config.get("algorithm", "fedavg") if config else "fedavg"
    all_dict["attack_type"] = config.get("attack_type", "unknown") if config else "unknown"
    all_dict["poison_ratio"] = config.get("poison_ratio", 0.0) if config else 0.0
    all_dict["defense_method"] = config.get("defense_method", None) if config else None
    all_dict["enable_dp"] = config.get("enable_dp", False) if config else False
    all_dict["alg"] = alg
    all_dict["malicious_clients"] = str(config.get("malicious_clients", [])) if config else "[]"
    all_dict["random_seed"] = random_seed
    all_dict["client_idx"] = client_idx
    all_dict["train_acc"] = train_acc
    all_dict["test_acc"] = test_acc
    all_dict["train_loss"] = train_loss
    all_dict["test_loss"] = test_loss
    all_dict["auc"] = auc_pop
    all_dict["low_01"] = low1
    all_dict["low_05"] = low5
    all_dict["low_1"] = low10
    all_dict["low_2"] = low20
    all_dict["low_5"] = low50

    if output_root:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        if results_dir:
            csv_filename = output_root / f"auditing_results_{results_dir.name}.csv"
        else:
            csv_filename = output_root / "auditing_results.csv"
    else:
        if results_dir:
            csv_filename = f"auditing_results_{results_dir.name}.csv"
        else:
            csv_filename = "auditing_results.csv"

    df_to_append = pd.DataFrame([all_dict])
    df_to_append.to_csv(
        csv_filename,
        mode="a",
        header=not pd.io.common.file_exists(csv_filename),
        index=False,
    )
    return csv_filename


def get_results_directory_name(config_dict):
    """Build the result directory name from config."""
    attack_str = (
        f"{config_dict['attack_type']}_p{int(config_dict['poison_ratio'] * 100)}_"
        f"mal{len(config_dict['malicious_clients'])}"
    )
    defense_str = f"_{config_dict['defense_method']}" if config_dict.get("defense_method") else "_no_defense"
    dp_str = "_dp" if config_dict.get("enable_dp", False) else ""
    algo_str = f"_{config_dict.get('algorithm', 'fedavg')}"
    partition_str = f"_{config_dict.get('partitioning', 'iidk')}"
    model_str = f"_{config_dict.get('model_name', 'resnet56')}"
    dataset_str = f"_{config_dict.get('dataset', 'cifar10')}"
    mia_str = ""
    if config_dict.get("MIA_mode", 0) == 1:
        mia_source = config_dict.get("mia_model_source", "local")
        mia_str = f"_mia_{mia_source}"

    return (
        f"exp{model_str}{dataset_str}_p{config_dict['num_parties']}_r{config_dict['num_rounds']}_"
        f"e{config_dict['epochs_per_round']}{algo_str}{partition_str}_{attack_str}{defense_str}{dp_str}{mia_str}"
    )


def find_experiment_directory(output_dir="results"):
    """Find the newest experiment directory."""
    output_path = Path(output_dir)
    if not output_path.exists():
        return None

    exp_dirs = [d for d in output_path.iterdir() if d.is_dir() and d.name.startswith("exp_")]
    if not exp_dirs:
        return None

    latest_dir = max(exp_dirs, key=lambda x: x.stat().st_mtime)
    return latest_dir


def load_experiment_config(results_dir):
    """Load experiment config from the results directory."""
    experiment_info_file = results_dir / "experiment_info.pkl"
    if experiment_info_file.exists():
        with open(experiment_info_file, "rb") as f:
            experiment_info = pickle.load(f)
        return experiment_info.get("config", {})

    config_file = results_dir / "config.yaml"
    if config_file.exists():
        import yaml

        with open(config_file, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    attack_info_file = results_dir / "attack_info.pkl"
    if attack_info_file.exists():
        with open(attack_info_file, "rb") as f:
            return pickle.load(f)

    return {}


def load_clients_from_pkl(pkl_file_path, config_file_path=None):
    """Load client split info from a PKL file."""
    pkl_path = Path(pkl_file_path)
    if not pkl_path.exists():
        raise FileNotFoundError(f"PKL file not found: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data_splits = pickle.load(f)

    clients = {}
    malicious_clients = []
    if config_file_path and Path(config_file_path).exists():
        try:
            import yaml

            with open(config_file_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            malicious_clients = config.get("malicious_clients", [])
        except Exception as e:
            print(f"Warning: failed to load config: {e}")

    for client_id, splits in data_splits.items():
        clients[client_id] = {
            "client_id": client_id,
            "train_indices": splits.get("train", []),
            "test_indices": splits.get("test", []),
            "rest_indices": splits.get("rest", []),
            "is_malicious": client_id in malicious_clients,
            "poison_indices": splits.get("poison_indices", []),
            "train_count": len(splits.get("train", [])),
            "test_count": len(splits.get("test", [])),
            "rest_count": len(splits.get("rest", [])),
            "poison_count": len(splits.get("poison_indices", [])) if "poison_indices" in splits else 0,
        }

    return clients


def detect_mia_loss_template(base_dir: str, client_id=None):
    """Detect the MIA PKL template and available epochs."""
    sample_paths = glob.glob(os.path.join(base_dir, "client_*_losses_*_epoch*.pkl"))
    if not sample_paths:
        sample_paths = glob.glob(os.path.join(base_dir, "client_*_losses_epoch*.pkl"))
    if not sample_paths:
        return None, [], None

    epochs = []
    client_ids = set()
    tag_per_client = {}
    for p in sample_paths:
        fname = os.path.basename(p)
        m_tag = re.match(r"client_(\d+)_losses_(.+)_epoch(\d+)\.pkl", fname)
        m_notag = re.match(r"client_(\d+)_losses_epoch(\d+)\.pkl", fname)
        if m_tag:
            cid = int(m_tag.group(1))
            tag = m_tag.group(2)
            ep = int(m_tag.group(3))
            tag_per_client.setdefault(cid, set()).add(tag)
        elif m_notag:
            cid = int(m_notag.group(1))
            tag = None
            ep = int(m_notag.group(2))
        else:
            continue

        client_ids.add(cid)
        if client_id is None or cid == client_id:
            epochs.append(ep)

    if client_id is not None and client_id not in client_ids:
        return None, [], None
    if not epochs:
        return None, [], None

    attack_tag = None
    target_cid = client_id
    if target_cid is None and tag_per_client:
        target_cid = next(iter(tag_per_client.keys()))
    if target_cid is not None and target_cid in tag_per_client and tag_per_client[target_cid]:
        attack_tag = sorted(tag_per_client[target_cid])[0]

    if attack_tag:
        tmpl = os.path.join(base_dir, f"client_{{}}_losses_{attack_tag}_epoch{{}}.pkl")
    else:
        tmpl = os.path.join(base_dir, "client_{}_losses_epoch{}.pkl")

    return tmpl, sorted(set(epochs)), attack_tag


def resolve_client_id(base_dir, cli_client_id=None):
    """Use the CLI client_id first, otherwise read config values."""
    if cli_client_id is not None:
        return cli_client_id
    try:
        cfg = load_experiment_config(Path(base_dir))
    except Exception:
        cfg = {}
    cid = cfg.get("watch_client_id")
    if cid is None:
        cid = cfg.get("attack_client")
    return cid


def has_loss_pkls(base_dir: str) -> bool:
    """Check whether a directory contains loss PKL files."""
    patterns = [
        "client_*_losses_*_epoch*.pkl",
        "client_*_losses_epoch*.pkl",
    ]
    for pat in patterns:
        if glob.glob(os.path.join(base_dir, pat)):
            return True
    return False


def list_experiment_dirs(results_dir: str = "results"):
    """List experiment directories that contain loss PKLs."""
    if not os.path.exists(results_dir):
        return []
    dirs = []
    for d in glob.glob(os.path.join(results_dir, "exp_*")):
        if os.path.isdir(d) and has_loss_pkls(d):
            dirs.append(d)
    return sorted(dirs)


def mean_scores_over_epochs(path_tmpl, epochs, train_key, test_keys, client_id=0):
    """Average aligned scores across multiple epochs."""
    trains, tests = [], []
    ref_train, ref_test = None, None

    for ep in epochs:
        path = path_tmpl.format(client_id, ep)
        try:
            tr, te = load_train_test_scores(path, train_key=train_key, test_keys=test_keys)
        except Exception as e:
            print(f"[{path}] Load failed: {e}")
            continue

        if ref_train is None:
            ref_train, ref_test = len(tr), len(te)
        if len(tr) != ref_train or len(te) != ref_test:
            print(f"[{path}] Size mismatch train={len(tr)} test={len(te)}. Skip.")
            continue

        trains.append(tr)
        tests.append(te)

    if not trains or not tests:
        raise ValueError("No aligned scores found for the requested epochs.")

    return np.vstack(trains).mean(axis=0), np.vstack(tests).mean(axis=0)


def _tpr_at_fpr(fpr, tpr, thr_fpr: float):
    idx = np.sum(fpr < thr_fpr) - 1
    if idx < 0:
        idx = 0
    return tpr[idx]


def load_train_test_scores(pkl_path: str, train_key: str, test_keys=("test_cos", "val_cos")):
    """Load train and test scores from a saved PKL."""
    data = torch.load(pkl_path, map_location="cpu", weights_only=False)
    train = data.get(train_key, None)
    test = None
    for k in test_keys:
        if k in data and data[k] is not None:
            test = data[k]
            break
    if train is None or test is None:
        raise ValueError(f"Missing {train_key} or any of {test_keys}: {pkl_path}")
    train = np.array(train).reshape(-1)
    test = np.array(test).reshape(-1)
    return train, test


def aggregate_scores_over_epochs(path_tmpl: str, epochs, train_key: str, test_keys, client_id: int = 0):
    """Concatenate scores across multiple epochs."""
    trains, tests = [], []
    for ep in epochs:
        p = path_tmpl.format(client_id, ep)
        try:
            tr, te = load_train_test_scores(p, train_key=train_key, test_keys=test_keys)
        except Exception:
            continue
        trains.append(tr)
        tests.append(te)
    if not trains or not tests:
        raise ValueError("No valid scores found for the requested epochs.")
    return np.concatenate(trains), np.concatenate(tests)


def compute_cos_attack_scores(train_scores, test_scores):
    """Compute AUC, logAUC, and multi-threshold TPRs."""
    y_true = np.concatenate([np.zeros_like(test_scores), np.ones_like(train_scores)])
    y_score = np.concatenate([test_scores, train_scores])
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    auc = metrics.auc(fpr, tpr)
    log_auc = metrics.auc((np.log10(fpr + 1e-12) + 5) / 5, (np.log10(tpr + 1e-12) + 5) / 5)
    tprs = {k: _tpr_at_fpr(fpr, tpr, k) for k in [10, 1, 0.1, 0.02, 0.01, 0.001, 0.0001]}
    return {
        "auc": auc,
        "log_auc": log_auc,
        "tprs": tprs,
        "train_size": train_scores.size,
        "test_size": test_scores.size,
    }


def _sanitize_metric_value(value):
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (list, tuple)):
        return [_sanitize_metric_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_metric_value(v) for k, v in value.items()}
    return value


def save_attack_metrics_to_excel(metrics_data, file_path):
    """Save attack metrics to an Excel file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    summary_dict = metrics_data.get("summary") or {}
    summary_row = {k: _sanitize_metric_value(v) for k, v in summary_dict.items()}
    summary_df = pd.DataFrame([summary_row]) if summary_row else pd.DataFrame(columns=["metric", "value"])

    per_client_entries = metrics_data.get("per_client") or []
    per_client_rows = []
    for entry in per_client_entries:
        row = {
            "client_index": entry.get("client_index"),
            "client_id": entry.get("client_id"),
        }
        entry_metrics = entry.get("metrics") or {}
        for key, value in entry_metrics.items():
            row[key] = _sanitize_metric_value(value)
        per_client_rows.append(row)
    per_client_df = (
        pd.DataFrame(per_client_rows) if per_client_rows else pd.DataFrame(columns=["client_index", "client_id"])
    )

    with pd.ExcelWriter(file_path) as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        per_client_df.to_excel(writer, sheet_name="per_client", index=False)

    return str(file_path)


def get_all_losses(dataloader, model, criterion, device):
    model.eval()
    losses, logits, labels = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) >= 3:
                inputs, targets, _ = batch
            else:
                inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            losses.append(loss.detach().cpu().numpy())
            logits.append(outputs.detach().cpu())
            labels.append(targets.detach().cpu())
    if not losses:
        return {"loss": np.array([]), "logit": torch.empty(0), "labels": torch.empty(0, dtype=torch.long)}
    return {
        "loss": np.concatenate(losses),
        "logit": torch.cat(logits),
        "labels": torch.cat(labels),
    }


def get_all_losses_from_indexes(dataset, indexes, model, batch_size=200, num_workers=0, criterion=None, device=None):
    if indexes is None:
        indexes = []
    if len(indexes) == 0:
        return {"loss": np.array([]), "logit": torch.empty(0), "labels": torch.empty(0, dtype=torch.long)}
    if criterion is None:
        criterion = nn.CrossEntropyLoss(reduction="none")
    if device is None:
        device = next(model.parameters()).device
    loader = DataLoader(
        Subset(dataset, indexes),
        batch_size=min(batch_size, len(indexes)),
        shuffle=False,
        num_workers=num_workers,
    )
    return get_all_losses(loader, model, criterion, device)


def get_cos_score(samples_ldr, optimizer, cos_model, device, model_grads):
    model_grads = model_grads.to(torch.device("cuda"))
    cos_model.train()
    cos_scores = []
    grad_diffs = []

    model_diff_norm = torch.norm(model_grads, p=2, dim=0) ** 2
    for _, (x, y) in enumerate(samples_ldr):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        loss = torch.tensor(0.0).to(device)
        pred = cos_model(x)
        loss += F.cross_entropy(pred, y)
        loss.backward()

        sample_batch_grads = []
        for _, param in cos_model.named_parameters():
            if param.requires_grad is True:
                sample_batch_grads.append(param.grad_sample.flatten(start_dim=1))

        sample_batch_grads = torch.cat(sample_batch_grads, 1)
        for sample_grad in sample_batch_grads:
            cos_score = F.cosine_similarity(sample_grad, model_grads, dim=0)
            cos_scores.append(cos_score)

            grad_diff = model_diff_norm - torch.norm(model_grads - sample_grad, p=2, dim=0) ** 2
            grad_diffs.append(grad_diff)

    return torch.tensor(cos_scores).cpu(), torch.tensor(grad_diffs).cpu()


def get_all_cos(
    cos_model,
    test_dataloader,
    mia_dataset,
    train_idxs,
    val_idxs,
    mix_idxs,
    needed_test_indexs,
    model_grads,
    lr,
    optim_choice,
):
    device = torch.device("cuda")
    if optim_choice == "sgd":
        optimizer = optim.SGD(cos_model.parameters(), lr, momentum=0.9, weight_decay=0.0005)
    else:
        optimizer = optim.AdamW(cos_model.parameters(), lr, weight_decay=0.0005)

    privacy_engine = PrivacyEngine()
    cos_model, optimizer, _ = privacy_engine.make_private(
        module=cos_model,
        optimizer=optimizer,
        data_loader=test_dataloader,
        noise_multiplier=0,
        max_grad_norm=1e10,
    )

    train_loader = DataLoader(Subset(mia_dataset, list(train_idxs)), batch_size=10, shuffle=False)
    test_loader = DataLoader(Subset(mia_dataset, list(needed_test_indexs)), batch_size=10, shuffle=False)
    mix_loader = DataLoader(Subset(mia_dataset, list(mix_idxs)), batch_size=10, shuffle=False)

    train_cos, train_diffs = get_cos_score(train_loader, optimizer, cos_model, device, model_grads)
    val_cos, val_diffs = None, None
    test_cos, test_diffs = get_cos_score(test_loader, optimizer, cos_model, device, model_grads)
    mix_cos, mix_diffs = get_cos_score(mix_loader, optimizer, cos_model, device, model_grads)

    return (
        train_cos,
        train_diffs,
        val_cos,
        val_diffs,
        test_cos,
        test_diffs,
        mix_cos,
        mix_diffs,
    )


def save_mia_metrics(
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
    config,
    model=None,
):
    metrics_model = model if model is not None else client.model
    device = next(metrics_model.parameters()).device
    save_dict = {}

    train_indices = list_dict.get(watch_train_id, {}).get("train", [])
    val_indices = list_dict.get(watch_val_id, {}).get("train", [])

    dataset_name = str(getattr(config, "dataset", "")).lower()
    if dataset_name == "cifar100":
        data_num = max(1, int(len(testset_idx) / max(1, config.num_parties)))
        needed_test_indexs = random.sample(list(testset_idx), min(data_num, len(testset_idx)))
    elif dataset_name == "dermnet":
        data_num = min(300, len(testset_idx))
        needed_test_indexs = list(testset_idx)[:data_num]
    else:
        data_num = max(1, int(len(testset_idx) / max(1, config.num_parties)))
        needed_test_indexs = random.sample(list(testset_idx), min(data_num, len(testset_idx)))

    mixed_indices = []
    for c_id in range(0, config.num_parties):
        if c_id == watch_train_id:
            continue
        candidate = list_dict.get(c_id, {}).get("train", [])
        if candidate is None or len(candidate) == 0:
            continue
        candidate_list = list(candidate)
        take = min(data_num, len(candidate_list))
        mixed_indices.extend(random.sample(candidate_list, take))

    save_dict["mix_index"] = mixed_indices
    save_dict["needed_test_index"] = needed_test_indexs

    if config.cosine_attack:
        model_grads = []
        for name, local_param in metrics_model.named_parameters():
            if not local_param.requires_grad:
                continue
            global_param = global_state.get(name)
            if global_param is None:
                continue
            para_diff = global_param.to(local_param.device) - local_param
            model_grads.append(para_diff.detach().cpu().flatten())
        if model_grads:
            model_grads = torch.cat(model_grads, -1)
            cos_model = create_model(config.model_name, config.num_classes, config.input_channels).to(device)
            cos_model.load_state_dict(global_state)
            optim_choice = "sgd" if getattr(config, "algorithm", "").lower() == "fedsgd" else "adam"
            (
                train_cos,
                train_diffs,
                val_cos,
                val_diffs,
                test_cos,
                test_diffs,
                mix_cos,
                mix_diffs,
            ) = get_all_cos(
                cos_model,
                mia_test_loader,
                mia_dataset,
                train_indices,
                val_indices,
                mixed_indices,
                needed_test_indexs,
                model_grads,
                config.learning_rate,
                optim_choice,
            )

            save_dict["train_cos"] = train_cos
            save_dict["val_cos"] = val_cos
            save_dict["test_cos"] = test_cos
            save_dict["mix_cos"] = mix_cos
            save_dict["train_diffs"] = train_diffs
            save_dict["val_diffs"] = val_diffs
            save_dict["test_diffs"] = test_diffs
            save_dict["mix_diffs"] = mix_diffs
    results_dir.mkdir(parents=True, exist_ok=True)
    save_path = results_dir / f"client_{client_id}_losses_epoch{round_idx + 1}.pkl"
    torch.save(save_dict, save_path)


def _add_four_corner_trigger(img: torch.Tensor, amplitude: float = 0.5, size: int = 4) -> torch.Tensor:
    """Add a bright four-corner trigger to an image."""
    img = img.clone()
    _, h, w = img.shape
    s = size
    img[:, 0:s, 0:s] = torch.clamp(img[:, 0:s, 0:s] + amplitude, 0.0, 1.0)
    img[:, 0:s, w - s : w] = torch.clamp(img[:, 0:s, w - s : w] + amplitude, 0.0, 1.0)
    img[:, h - s : h, 0:s] = torch.clamp(img[:, h - s : h, 0:s] + amplitude, 0.0, 1.0)
    img[:, h - s : h, w - s : w] = torch.clamp(img[:, h - s : h, w - s : w] + amplitude, 0.0, 1.0)
    return img


def _l2_pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    """Simple L2-constrained PGD for clean-label triggers."""
    was_training = model.training
    model.eval()
    x_orig = x.detach().to(device)
    y = y.detach().to(device)

    x_adv = x_orig.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]

        grad_view = grad.view(grad.size(0), -1)
        grad_norm = torch.norm(grad_view, dim=1, keepdim=True) + 1e-8
        grad_normalized = (grad_view / grad_norm).view_as(grad)

        x_adv = x_adv + alpha * grad_normalized
        delta = x_adv - x_orig
        delta_view = delta.view(delta.size(0), -1)
        delta_norm = torch.norm(delta_view, dim=1, keepdim=True)
        factor = torch.clamp(delta_norm, max=eps) / (delta_norm + 1e-8)
        delta = (delta_view * factor).view_as(delta)
        x_adv = x_orig + delta
        x_adv = torch.clamp(x_adv, 0.0, 1.0).detach().requires_grad_(True)

    x_adv = x_adv.detach()
    if was_training:
        model.train()
    return x_adv
