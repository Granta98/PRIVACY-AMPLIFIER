import time

import pickle
import os
from pathlib import Path
import warnings
import argparse
import copy
import json

from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset

from attacklib.manager import AttackManager
from client import FederatedClient
from config import Config, set_seed
from data import *
from model import create_model
from server import FederatedServer
from utils import save_mia_metrics
from create_skin_dataset_separated import SkinDatasetSeparated

warnings.filterwarnings("ignore")


def _to_serializable(value):
    if isinstance(value, dict):
        return {str(key): _to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _save_inference_output(results_dir, attack_name, client_id, round_number, output):
    save_path = results_dir / f"mia_{attack_name}_client_{client_id}_round_{round_number}.json"
    payload = {
        "attack_name": attack_name,
        "client_id": client_id,
        "round": round_number,
        "metrics": _to_serializable(output.metrics),
        "scores": _to_serializable(output.scores),
        "extra": _to_serializable(output.extra),
    }
    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    print(f"Saved MIA output: {save_path}")


def _run_mia_inference(attack_manager, config, results_dir, client_id, round_number):
    if attack_manager is None or attack_manager.mia_attack is None or not config.mia_args.enable_attack:
        return None
    infer_rounds = set(int(item) for item in config.mia_args.infer_rounds)
    if infer_rounds and round_number not in infer_rounds:
        return None

    attack_name = str(config.mia_args.mia_name)
    normalized = attack_name.replace("-", "").replace("_", "").replace(" ", "").lower()
    if normalized in {"gradcosine", "graddiff"}:
        score_file = results_dir / f"client_{client_id}_losses_epoch{round_number}.pkl"
        if not score_file.exists():
            return None
        output = attack_manager.infer(score_file=score_file, metrics=config.mia_args.metrics)
    elif normalized == "avgcosine":
        output = attack_manager.infer(
            results_dir=results_dir,
            client_id=client_id,
            infer_round=round_number,
            metrics=config.mia_args.metrics,
        )
    elif normalized in {"fedloss", "fedlogit", "fedrescaled"}:
        output = attack_manager.infer(
            results_dir=results_dir,
            client_id=client_id,
            infer_round=round_number,
            metrics=config.mia_args.metrics,
        )
    else:
        return None

    _save_inference_output(results_dir, normalized, client_id, round_number, output)
    return output


def main():
    # Build config.
    config = Config()

    # Parse config path first.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, help="Path to config file")
    args, remaining = parser.parse_known_args()

    # Load config file if provided.
    if args.config and os.path.exists(args.config):
        config.from_yaml(args.config)
        print(f"Loaded config: {args.config}")
    elif args.config:
        print(f"Config file not found: {args.config}")

    # Rebuild parser with config defaults.
    parser = argparse.ArgumentParser(description="Federated learning experiment")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--num_parties", type=int, default=config.num_parties, help="Number of parties")
    parser.add_argument("--num_rounds", type=int, default=config.num_rounds, help="Number of rounds")
    parser.add_argument("--epochs_per_round", type=int, default=config.epochs_per_round, help="Local epochs per round")
    parser.add_argument("--algorithm", type=str, default=config.algorithm, choices=["fedavg", "fedsgd"],
                        help="Federated algorithm")
    parser.add_argument("--attack_type", type=str, default=config.attack_type,
                        choices=["label_flip", "badnets", "model_poisoning", "random_label", "targeted_flip",
                                 "sign_flipping", "clean_label_attack", "null"],
                        help="Attack type")
    parser.add_argument("--poison_ratio", type=float, default=config.poison_ratio, help="Poison ratio")
    parser.add_argument("--poison_frequency", type=int, default=config.poison_frequency,
                        help="Poisoning frequency in rounds")
    parser.add_argument("--malicious_clients", nargs='+', type=int, default=config.malicious_clients,
                        help="Malicious client IDs")
    parser.add_argument("--gaussian_noise_mean", type=float, default=config.gaussian_noise_mean, help="Gaussian noise mean")
    parser.add_argument("--gaussian_noise_std", type=float, default=config.gaussian_noise_std, help="Gaussian noise std")
    parser.add_argument("--gaussian_noise_scale", type=float, default=config.gaussian_noise_scale,
                        help="Gaussian noise scale")
    parser.add_argument("--sign_flipping_scale", type=float, default=config.sign_flipping_scale,
                        help="Sign-flip scale")
    parser.add_argument("--clean_label_eps", type=float, default=config.clean_label_eps, help="Clean-label PGD radius")
    parser.add_argument("--clean_label_alpha", type=float, default=config.clean_label_alpha,
                        help="Clean-label PGD step size")
    parser.add_argument("--clean_label_steps", type=int, default=config.clean_label_steps,
                        help="Clean-label PGD steps")
    parser.add_argument("--clean_label_trigger_amp", type=float, default=config.clean_label_trigger_amp,
                        help="Clean-label trigger amplitude")
    parser.add_argument("--clean_label_trigger_size", type=int, default=config.clean_label_trigger_size,
                        help="Clean-label trigger size")
    parser.add_argument("--defense_method", type=str, default=config.defense_method,
                        choices=["trimmed_mean", "median", "krum", "dnc"], help="Defense method")
    parser.add_argument("--participation_ratio", type=float, default=config.participation_ratio,
                        help="Client participation ratio")
    parser.add_argument("--min_participants", type=int, default=config.min_participants, help="Minimum participants")
    parser.add_argument("--max_participants", type=int, default=config.max_participants, help="Maximum participants")
    parser.add_argument("--dp", action="store_true", default=config.dp, help="Enable DP")
    parser.add_argument("--sigma", type=float, default=config.sigma, help="DP sigma")
    parser.add_argument("--clipping_norm", type=float, default=config.clipping_norm, help="DP clipping norm")
    parser.add_argument("--partitioning", type=str, default=config.partitioning,
                        choices=["iidk", "iidk_without_res", "dirichlet", "dirichlet_without_res"], help="Partitioning method")
    parser.add_argument("--model_name", type=str, default=config.model_name,
                        choices=["resnet56", "resnet18", "lenet5", "alexnet"],
                        help="Model name")
    parser.add_argument("--dataset", type=str, default=config.dataset,
                        choices=["cifar10", "cifar100", "mnist", "dermnet", "fer2013"],
                        help="Dataset name")
    parser.add_argument("--learning_rate", type=float, default=config.learning_rate, help="Learning rate")
    parser.add_argument("--adam_beta1", type=float, default=config.adam_beta1, help="Adam beta1")
    parser.add_argument("--adam_beta2", type=float, default=config.adam_beta2, help="Adam beta2")
    parser.add_argument("--adam_eps", type=float, default=config.adam_eps, help="Adam epsilon")
    parser.add_argument("--weight_decay", type=float, default=config.weight_decay, help="Weight decay")
    parser.add_argument("--output_dir", type=str, default=config.output_dir, help="Output directory")
    parser.add_argument("--seed", type=int, default=config.seed, help="Random seed")
    parser.add_argument("--enable_data_augmentation", action="store_true", default=config.enable_data_augmentation,
                        help="Enable data augmentation")
    parser.add_argument("--membership_attack", type=str, default=config.membership_attack,
                        choices=["passive_whitebox_attack", "fed-loss", "fed-logit", "fed-rescaled",
                                 "grad-cosine", "grad-diff", "avg-cosine"],
                        help="Membership attack")
    parser.add_argument("--attack_client", type=int, default=0, help="Attack client")


    parser.add_argument("--MIA_mode", type=int, default=config.MIA_mode,
                        help="Save MIA metrics when set to 1")
    parser.add_argument("--mia_model_source", type=str, default=config.mia_model_source,
                        choices=["local", "global"],
                        help="MIA model source: local or global")
    parser.add_argument("--watch_client_id", type=int, default=config.watch_client_id,
                        help="Target client for MIA")
    parser.add_argument("--cosine_attack", action="store_true", default=config.cosine_attack,
                        help="Save cosine-attack metrics")

    # Update config.
    final_args = parser.parse_args()

    # Refresh dataset params.
    config.num_parties = final_args.num_parties
    config.num_rounds = final_args.num_rounds
    config.epochs_per_round = final_args.epochs_per_round
    config.algorithm = final_args.algorithm
    config.attack_type = final_args.attack_type
    config.poison_ratio = final_args.poison_ratio
    config.poison_frequency = final_args.poison_frequency
    config.enable_data_augmentation = final_args.enable_data_augmentation
    config.malicious_clients = final_args.malicious_clients
    config.participation_ratio = final_args.participation_ratio
    config.min_participants = final_args.min_participants
    config.max_participants = final_args.max_participants
    config.gaussian_noise_mean = final_args.gaussian_noise_mean
    config.gaussian_noise_std = final_args.gaussian_noise_std
    config.gaussian_noise_scale = final_args.gaussian_noise_scale
    config.sign_flipping_scale = final_args.sign_flipping_scale
    config.clean_label_eps = final_args.clean_label_eps
    config.clean_label_alpha = final_args.clean_label_alpha
    config.clean_label_steps = final_args.clean_label_steps
    config.clean_label_trigger_amp = final_args.clean_label_trigger_amp
    config.clean_label_trigger_size = final_args.clean_label_trigger_size
    config.defense_method = final_args.defense_method
    config.dp = final_args.dp
    config.sigma = final_args.sigma
    config.clipping_norm = final_args.clipping_norm
    config.partitioning = final_args.partitioning
    config.model_name = final_args.model_name
    config.dataset = final_args.dataset
    config.learning_rate = final_args.learning_rate
    config.adam_beta1 = final_args.adam_beta1
    config.adam_beta2 = final_args.adam_beta2
    config.adam_eps = final_args.adam_eps
    config.weight_decay = final_args.weight_decay
    config.output_dir = final_args.output_dir
    config.seed = final_args.seed
    config.membership_attack = final_args.membership_attack
    config.attack_client = final_args.attack_client
    config.MIA_mode = final_args.MIA_mode
    config.mia_model_source = final_args.mia_model_source
    config.watch_client_id = final_args.watch_client_id
    config.cosine_attack = final_args.cosine_attack
    config.sync_nested_from_legacy()

    # Set seed and device.
    config._update_dataset_params()

    # 
    set_seed(config.seed)
    config.malicious_clients = config.resolve_malicious_clients()
    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    print("Federated learning run")
    print(f"Device: {device}")
    print(f"Setup: parties={config.num_parties}, rounds={config.num_rounds}, local_epochs={config.epochs_per_round}")
    print(f"Algorithm: {config.algorithm.upper()}, model: {config.model_name.upper()}, dataset: {config.dataset.upper()}")
    print(f"Data: classes={config.num_classes}, channels={config.input_channels}, size={config.input_size}x{config.input_size}")
    print(
        f"Optimizer: Adam (lr={config.learning_rate}, beta1={config.adam_beta1}, "
        f"beta2={config.adam_beta2}, eps={config.adam_eps}, weight_decay={config.weight_decay})"
    )
    print(f"Attack: malicious_clients={config.malicious_clients}, poison_ratio={config.poison_ratio:.2f}, type={config.attack_type}")
    if config.attack_type == "model_poisoning":
        print(
            f"  Gaussian noise: mean={config.gaussian_noise_mean}, std={config.gaussian_noise_std}, scale={config.gaussian_noise_scale}")
    elif config.attack_type == "sign_flipping":
        print(f"  Sign-flip scale: {config.sign_flipping_scale}")
    print(f"  Poison frequency: every {config.poison_frequency} rounds")
    print(f"Defense: {config.defense_method if config.defense_method else 'none'}")
    if config.dp:
        print(f"DP: sigma={config.sigma}, clipping_norm={config.clipping_norm}")

    # Build experiment name.
    experiment_name = config.get_experiment_name()
    print(f"Experiment: {experiment_name}")

    # Load data.
    print(f"Loading dataset: {config.dataset}")
    trainset, testset = load_dataset(config.dataset, data_augmentation=config.enable_data_augmentation)

    # Merge datasets for partitioning.
    all_data = torch.utils.data.ConcatDataset([trainset, testset])
    all_index = np.arange(len(all_data))

    # Build a non-augmented dataset for MIA.
    trainset_mia, testset_mia = load_dataset(config.dataset, data_augmentation=False)
    mia_dataset = torch.utils.data.ConcatDataset([trainset_mia, testset_mia])

    # Collect labels.
    all_labels = []
    for i in range(len(all_data)):
        label = all_data[i][1]
        if hasattr(label, 'item'):
            all_labels.append(label.item())
        else:
            all_labels.append(label)

    # Split data.
    if config.partitioning == "iidk":
        list_dict = get_iidk_index(all_index, config.num_parties, config.train_ratio, config.test_ratio)
    elif config.partitioning == "iidk_without_res":
        list_dict = get_iid_index_without_rest(all_index, config.num_parties, config.train_ratio, config.test_ratio)
    elif config.partitioning == "dirichlet_without_res":
        list_dict = get_dirichlet_index_without_rest(all_index, all_labels, config.num_parties, config.train_ratio,
                                        config.test_ratio, config.dirichlet_alpha)
    else:
        list_dict = get_dirichlet_index(all_index, all_labels, config.num_parties, config.train_ratio,
                                        config.test_ratio, config.dirichlet_alpha)

    print(f"Partitioning done with strategy: {config.partitioning}")

    # Build global model.
    print(f"Creating model: {config.model_name}")
    global_model = create_model(config.model_name, config.num_classes, config.input_channels).to(device)


    # Collect all test indices.
    testset_idx = []
    for i in range(config.num_parties):
        testset_idx.extend(list_dict[i]["test"])
    testset_idx = np.array(testset_idx)
    mia_test_loader = DataLoader(Subset(mia_dataset, testset_idx), batch_size=config.batch_size, shuffle=False)

    # Create clients.
    clients = []
    for i in range(config.num_parties):
        # Copy the global model into each client model.
        model = create_model(config.model_name, config.num_classes, config.input_channels).to(device)
        model.load_state_dict(global_model.state_dict())


        if config.partitioning in ("iidk_without_res", "dirichlet_without_res"):
            train_indices = list_dict[i]["train"]
            test_indices = list_dict[i]["test"]
            train_data = torch.utils.data.Subset(all_data, train_indices)
            test_data = torch.utils.data.Subset(all_data, test_indices)
            train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False)
        else:
            # Keep order: train -> test -> rest.
            train_indices = list_dict[i]["train"]
            test_indices = list_dict[i]["test"]
            rest_indices = list_dict[i]["rest"]
            combined_indices = np.concatenate([train_indices, test_indices, rest_indices])

            # Build subsets.
            train_data = torch.utils.data.Subset(all_data, train_indices)
            test_data = torch.utils.data.Subset(all_data, test_indices)
            combined_data = torch.utils.data.Subset(all_data, combined_indices)

            # Build DataLoaders.
            train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
            test_loader = DataLoader(combined_data, batch_size=config.batch_size, shuffle=False)

        # Create the client.
        client = FederatedClient(
            client_id=i,
            model=model,
            train_data=train_loader,
            test_data=test_loader,
            device=device,
            config=config
        )
        clients.append(client)

    client_map = {client.client_id: client for client in clients}
    target_client_ids = set(config.get_target_clients())
    watch_client = client_map.get(config.watch_client_id)
    server_attack_manager = AttackManager(config)

    # Build the server.
    server = FederatedServer(global_model, device, config)

    # Prepare the results directory.
    results_dir = Path(config.output_dir) / experiment_name
    results_dir.mkdir(parents=True, exist_ok=True)
    cleanup_patterns = [
        "*_pred.jsonl",
        "data_splits.pkl",
        "experiment_info.pkl",
        "final_model.pth",
        "config.yaml",
    ]
    for pattern in cleanup_patterns:
        for existing_file in results_dir.glob(pattern):
            if existing_file.is_file():
                existing_file.unlink()

    # Save config to the results directory.
    config.save_yaml(results_dir / "config.yaml")

    print(f"Results dir: {results_dir}")

    # Start federated training.
    print("\nStart federated training...")
    print(
        f"Client sampling: ratio={config.participation_ratio:.2f}, "
        f"min={config.min_participants}, max={config.max_participants}"
    )

    # Training loop.
    print("\nTraining...")
    start_time = time.time()
    for round_idx in range(config.num_rounds):
        print(f"\n=== Round {round_idx + 1} ===")

        global_state_before_round = copy.deepcopy(server.global_model.state_dict())

        round_number = round_idx + 1
        should_collect_mia = config.should_collect_mia_for_round(round_number)

        # Local training.
        client_models = []
        client_ids = []
        for client in clients:
            # Train one client.
            weights = client.train(epochs=config.epochs_per_round, current_round=round_idx)
            client_models.append(weights)
            client_ids.append(client.client_id)

            # Evaluate and save outputs.
            eval_metrics = client.test(client.test_data, is_test=True)
            test_tot_correct, test_num_sample, test_loss = (
                eval_metrics["test_correct"],
                eval_metrics["test_total"],
                eval_metrics["test_loss"],
            )

            malicious_tag = "[malicious]" if client.is_malicious else "[normal]"
            print(f"Client {client.client_id} {malicious_tag}: eval_loss={test_loss:.4f}, samples={test_num_sample}")

            # Save metrics to file.
            if "save_information" in eval_metrics:
                file_path = results_dir / f"{client.client_id}_pred.jsonl"
                data_to_append = {round_idx: eval_metrics["save_information"]}
                append_to_jsonl(file_path, data_to_append)

            if (
                config.mia_args.enable_attack
                and client.client_id in target_client_ids
                and config.membership_attack in {"fed-loss", "fed-logit", "fed-rescaled"}
            ):
                _run_mia_inference(
                    attack_manager=server_attack_manager,
                    config=config,
                    results_dir=results_dir,
                    client_id=client.client_id,
                    round_number=round_number,
                )

            if should_collect_mia and config.mia_model_source == "local" and client.client_id in target_client_ids:
                save_mia_metrics(
                    client=client,
                    client_id=client.client_id,
                    round_idx=round_idx,
                    global_state=global_state_before_round,
                    list_dict=list_dict,
                    mia_dataset=mia_dataset,
                    mia_test_loader=mia_test_loader,
                    testset_idx=testset_idx,
                    results_dir=results_dir,
                    watch_train_id=client.client_id,
                    watch_val_id=1,
                    config=config
                )
                _run_mia_inference(
                    attack_manager=server_attack_manager,
                    config=config,
                    results_dir=results_dir,
                    client_id=client.client_id,
                    round_number=round_number,
                )

        # Server aggregation.
        server.aggregate_models(client_models, client_ids)

        if should_collect_mia and config.mia_model_source == "global":
            for target_client_id in target_client_ids:
                target_client = client_map.get(target_client_id)
                if target_client is None:
                    continue
                save_mia_metrics(
                    client=target_client,
                    client_id=target_client.client_id,
                    round_idx=round_idx,
                    global_state=global_state_before_round,
                    list_dict=list_dict,
                    mia_dataset=mia_dataset,
                    mia_test_loader=mia_test_loader,
                    testset_idx=testset_idx,
                    results_dir=results_dir,
                    watch_train_id=target_client_id,
                    watch_val_id=1,
                    config=config,
                    model=server.global_model
                )
                _run_mia_inference(
                    attack_manager=server_attack_manager,
                    config=config,
                    results_dir=results_dir,
                    client_id=target_client_id,
                    round_number=round_number,
                )

        # Sync client models.
        global_state = server.global_model.state_dict()

        for client in clients:
            client.model.load_state_dict(global_state)

    print("Training complete")
    end_time = time.time()
    print(f"Runtime (min): {(end_time - start_time) / 60:.2f}")

    # Add poisoned indices for malicious clients.
    for client in clients:
        if getattr(client, "is_malicious", False):
            poisoned_indices = sorted(int(idx) for idx in getattr(client, "poisoned_sample_indices", []))
            entry = list_dict.get(client.client_id, {})
            entry["poison_indices"] = poisoned_indices
            list_dict[client.client_id] = entry

    # Save split info.
    data_split_file = results_dir / "data_splits.pkl"
    with open(data_split_file, "wb") as f:
        pickle.dump(list_dict, f)

    # Save experiment info.
    experiment_info = {
        "config": config.to_dict(),
        "experiment_name": experiment_name,
        "device": str(device),
        "results_dir": str(results_dir)
    }

    experiment_info_file = results_dir / "experiment_info.pkl"
    with open(experiment_info_file, "wb") as f:
        pickle.dump(experiment_info, f)

    # Save final model.
    model_file = results_dir / "final_model.pth"
    torch.save(server.global_model.state_dict(), model_file)

    print(f"Training artifacts saved to: {results_dir}")
    print(f"Experiment info saved to: {experiment_info_file}")
    print(f"Final model saved to: {model_file}")
    print("Run complete")


if __name__ == "__main__":
    main()


