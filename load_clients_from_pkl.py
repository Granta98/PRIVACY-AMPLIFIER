import argparse
import pickle
from pathlib import Path

import numpy as np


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
        client_info = {
            "client_id": client_id,
            "train_indices": splits.get("train", []),
            "test_indices": splits.get("test", []),
            "rest_indices": splits.get("rest", []),
            "is_malicious": client_id in malicious_clients,
            "train_count": len(splits.get("train", [])),
            "test_count": len(splits.get("test", [])),
            "rest_count": len(splits.get("rest", [])),
        }
        clients[client_id] = client_info

    return clients


def display_clients_info(clients):
    """Print client split info."""
    print("Client info")
    print("=" * 60)
    print(f"Total clients: {len(clients)}")
    print("-" * 60)

    for client_id, info in clients.items():
        malicious_tag = "[malicious]" if info["is_malicious"] else "[normal]"
        print(f"Client {client_id} {malicious_tag}:")
        print(f"  Train samples: {info['train_count']}")
        print(f"  Test samples: {info['test_count']}")
        print(f"  Rest samples: {info['rest_count']}")
        print(f"  Total samples: {info['train_count'] + info['test_count'] + info['rest_count']}")
        print("-" * 30)


def save_clients_to_file(clients, output_file):
    """Save client split info to a text file."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Client info\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total clients: {len(clients)}\n")
        f.write("-" * 60 + "\n")

        for client_id, info in clients.items():
            malicious_tag = "[malicious]" if info["is_malicious"] else "[normal]"
            f.write(f"Client {client_id} {malicious_tag}:\n")
            f.write(f"  Train samples: {info['train_count']}\n")
            f.write(f"  Test samples: {info['test_count']}\n")
            f.write(f"  Rest samples: {info['rest_count']}\n")
            f.write(f"  Total samples: {info['train_count'] + info['test_count'] + info['rest_count']}\n")
            f.write("-" * 30 + "\n")

    print(f"Client info saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Load client info from data_splits.pkl")
    parser.add_argument(
        "--pkl_file",
        type=str,
        default="results/exp_resnet18_cifar10_p4_r100_e1_fedavg_iidk_without_res_null_p0_mal0_no_defenseno_augmentation_1/data_splits.pkl",
        help="Path to data_splits.pkl",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default="results/exp_resnet18_cifar10_p4_r100_e1_fedavg_iidk_without_res_null_p0_mal0_no_defenseno_augmentation_1/config.yaml",
        help="Optional path to config.yaml",
    )
    parser.add_argument("--output", type=str, default="clients_info.txt", help="Output file path")

    args = parser.parse_args()

    try:
        clients = load_clients_from_pkl(args.pkl_file, args.config_file)
        display_clients_info(clients)
        save_clients_to_file(clients, args.output)
        print("\nDone.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
