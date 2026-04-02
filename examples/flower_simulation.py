import argparse
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from adapters.flower.app import build_client_app, build_server_app
from config import Config, set_seed
from data import (
    get_dirichlet_index,
    get_dirichlet_index_without_rest,
    get_iid_index_without_rest,
    get_iidk_index,
    load_dataset,
)
from model import create_model


def build_partitions(config):
    trainset, testset = load_dataset(config.dataset, data_augmentation=config.enable_data_augmentation)
    all_data = ConcatDataset([trainset, testset])
    all_index = torch.arange(len(all_data)).numpy()

    all_labels = []
    for idx in range(len(all_data)):
        label = all_data[idx][1]
        all_labels.append(label.item() if hasattr(label, "item") else label)

    if config.partitioning == "iidk":
        return all_data, get_iidk_index(all_index, config.num_parties, config.train_ratio, config.test_ratio)
    if config.partitioning == "iidk_without_res":
        return all_data, get_iid_index_without_rest(all_index, config.num_parties, config.train_ratio, config.test_ratio)
    if config.partitioning == "dirichlet_without_res":
        return all_data, get_dirichlet_index_without_rest(
            all_index,
            all_labels,
            config.num_parties,
            config.train_ratio,
            config.test_ratio,
            config.dirichlet_alpha,
        )
    return all_data, get_dirichlet_index(
        all_index,
        all_labels,
        config.num_parties,
        config.train_ratio,
        config.test_ratio,
        config.dirichlet_alpha,
    )


def build_dataloader_fn(all_data, list_dict, config):
    def dataloader_fn(client_id: int):
        splits = list_dict[client_id]
        train_indices = splits["train"]
        test_indices = splits["test"]
        if "rest" in splits:
            combined_indices = torch.cat(
                [
                    torch.as_tensor(train_indices),
                    torch.as_tensor(test_indices),
                    torch.as_tensor(splits["rest"]),
                ]
            ).numpy()
            test_subset = Subset(all_data, combined_indices)
        else:
            test_subset = Subset(all_data, test_indices)

        train_subset = Subset(all_data, train_indices)
        return {
            "train_loader": DataLoader(train_subset, batch_size=config.batch_size, shuffle=True),
            "test_loader": DataLoader(test_subset, batch_size=config.batch_size, shuffle=False),
        }

    return dataloader_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Run Flower simulation using the local attack/defense adapters.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to the experiment config YAML.")
    parser.add_argument("--num-supernodes", type=int, default=None, help="Override number of Flower supernodes.")
    parser.add_argument("--fraction-fit", type=float, default=1.0, help="Flower fraction_fit.")
    parser.add_argument("--fraction-evaluate", type=float, default=1.0, help="Flower fraction_evaluate.")
    parser.add_argument("--min-available-clients", type=int, default=None, help="Flower min_available_clients.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config().from_yaml(args.config)
    config.sync_nested_from_legacy()
    set_seed(config.seed)
    config.malicious_clients = config.resolve_malicious_clients()

    device = torch.device("cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu")
    all_data, list_dict = build_partitions(config)
    dataloader_fn = build_dataloader_fn(all_data, list_dict, config)

    def model_fn():
        return create_model(config.model_name, config.num_classes, config.input_channels).to(device)

    client_app = build_client_app(
        dataloader_fn=dataloader_fn,
        model_fn=model_fn,
        device=device,
        config=config,
    )
    server_app = build_server_app(
        model_fn=model_fn,
        config=config,
        device=device,
        results_dir=str(Path(config.output_dir) / f"{config.get_experiment_name()}_flower"),
        fraction_fit=args.fraction_fit,
        fraction_evaluate=args.fraction_evaluate,
        min_available_clients=args.min_available_clients or config.num_parties,
        min_fit_clients=config.min_participants,
        min_evaluate_clients=config.min_participants,
    )

    from flwr.simulation import run_simulation

    num_supernodes = args.num_supernodes or config.num_parties
    backend_config = {"client_resources": None}
    if device.type == "cuda":
        backend_config = {"client_resources": {"num_gpus": 1}}

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_supernodes,
        backend_config=backend_config,
    )


if __name__ == "__main__":
    main()
