import os
import numpy as np
import torch
import sys
import pickle
import jsonlines
from pathlib import Path
from sklearn.metrics import roc_curve, auc
import sklearn.metrics as metrics
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils import *

def main():
    """Run the FTA membership inference script."""
    import argparse
    
    # Parse CLI args.
    parser = argparse.ArgumentParser(description="Membership inference attack script")
    parser.add_argument("--results_dir", type=str, help="Path to results directory")
    parser.add_argument("--output_dir", type=str, default="results", help="Root output directory")
    parser.add_argument("--start_round", type=int, default=0, help="Start round")
    parser.add_argument("--target_round", type=int, help="Target round")
    args = parser.parse_args()
    
    # Set random seed.
    random_seed = 42
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Resolve results directory.
    if args.results_dir:
        results_dir = Path(args.results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(args.output_dir) / results_dir
    else:
        # Find the newest experiment directory.
        results_dir = find_experiment_directory(args.output_dir)
        if results_dir is None:
            print(f"Error: no experiment directory found in {args.output_dir}")
            print("Run federated_learning_training.py first, or pass --results_dir.")
            return
    
    print(f"Target directory: {results_dir}")
    
    if not results_dir.exists():
        print(f"Error: directory does not exist: {results_dir}")
        return
    
    # Load experiment config.
    config = load_experiment_config(results_dir)
    if not config:
        print("Warning: failed to load config. Using defaults.")
        config = {
            'num_parties': 4,
            'num_rounds': 100,
            'epochs_per_round': 1,
            'malicious_clients': [1, 3],
            'attack_type': 'label_flip',
            'poison_ratio': 0.4,
            'defense_method': None,
            'algorithm': 'fedavg',
            'partitioning': 'iidk',
            'model_name': 'resnet56',
            'dataset': 'cifar10'
        }
    
    # Extract config values.
    num_parties = config.get('num_parties', 4)
    num_rounds = config.get('num_rounds', 100)
    epochs_per_round = config.get('epochs_per_round', 1)
    malicious_clients = config.get('malicious_clients', [1, 3])
    attack_type = config.get('attack_type', 'label_flip')
    poison_ratio = config.get('poison_ratio', 0.4)
    defense_method = config.get('defense_method', None)
    algorithm = config.get('algorithm', 'fedavg')
    partitioning = config.get('partitioning', 'iidk')
    enable_dp = config.get('enable_dp', False)
    model_name = config.get('model_name', 'resnet56')
    dataset = config.get('dataset', 'cifar10')
    
    # Set round range.
    start_round = args.start_round
    # start_round=50
    target_round = args.target_round if args.target_round is not None else num_rounds
    # target_round=100
    
    print("Experiment config:")
    print(f"  - Parties: {num_parties}")
    print(f"  - Rounds: {num_rounds} (analyzed: {start_round}-{target_round})")
    print(f"  - Algorithm: {algorithm}")
    print(f"  - Model: {model_name}")
    print(f"  - Dataset: {dataset}")
    print(f"  - Partitioning: {partitioning}")
    print(f"  - Malicious clients: {malicious_clients}")
    print(f"  - Attack type: {attack_type}")
    print(f"  - Poison ratio: {poison_ratio}")
    print(f"  - Defense: {defense_method or 'none'}")
    print(f"  - DP: {'enabled' if enable_dp else 'disabled'}")
    
    # Load split info.
    data_split_file = results_dir / "data_splits.pkl"
    if not data_split_file.exists():
        print(f"Error: file not found: {data_split_file}")
        return
        
    with open(data_split_file, "rb") as f:
        list_dict = pickle.load(f)
    
    print("Start membership inference attack...")
    
    # Attack all clients.
    clients_list = [i for i in range(num_parties)]
    
    # Only keep three algorithms.
    all_alg = [
        "our_loss",      # Loss trend slope
        "our_conf",      # Confidence trend slope
        "our_rescaled"   # Rescaled trend slope
        # "01-loss",
        # "back-front-diff",
        # "back-front-ratio",
        # "fed-loss",
        # "fed-conf",
        # "fed-rescaled",
        # "delta-diff",
        # "delta-ratio"
    ]
    
    for c_idx in clients_list:
        print(f"\nAttack client {c_idx}:")
        
        # Load prediction file.
        file_path = results_dir / f"{c_idx}_pred.jsonl"
        
        if os.path.exists(file_path):
            # Store metrics for each sample.
            all_loss = []
            all_conf = []
            all_rescaled = []
            all_acc = []
            
            # Read the file in 3_run_audit.py format.
            with jsonlines.open(file_path) as reader:
                for obj in reader:
                    t = int(list(obj.keys())[0])
                    if start_round > t:
                        continue
                    elif target_round < t:
                        break
                    all_loss.append(obj[str(t)]["loss"])
                    all_conf.append(obj[str(t)]["conf"])
                    all_rescaled.append(obj[str(t)]["rescaled"])
                    all_acc.append(obj[str(t)]["acc"])

            print(f"    Raw shape - all_loss: {len(all_loss)}x{len(all_loss[0]) if all_loss else 0}")
            print(f"    Split sizes - train: {len(list_dict[c_idx]['train'])}, test: {len(list_dict[c_idx]['test'])}, rest: {len(list_dict[c_idx]['rest'])}")
            
            # Convert using the 3_run_audit.py layout.
            all_loss = np.array(all_loss).T
            all_conf = -np.array(all_conf).T
            all_rescaled = -np.array(all_rescaled).T
            all_acc = np.array(all_acc).T
            
            print(f"    Converted shape - all_loss: {all_loss.shape}")
            
            # Build membership labels.
            membership = np.concatenate(
                [
                    len(list_dict[c_idx]["train"]) * [1],
                    len(list_dict[c_idx]["test"]) * [0],
                    len(list_dict[c_idx]["rest"]) * [-1],
                ]
            )
            
            print(
                f"    Membership size: {len(membership)}, "
                f"train={np.sum(membership==1)}, test={np.sum(membership==0)}, rest={np.sum(membership==-1)}"
            )
            
            # Run each attack algorithm.
            for alg in all_alg:
                print(f"  Running {alg}...")
                
                if alg == "our_loss":
                    target_signal = get_trend_slope(all_loss)
                elif alg == "our_conf":
                    target_signal = get_trend_slope(all_conf)
                elif alg == "our_rescaled":
                    target_signal = get_trend_slope(all_rescaled)
                elif alg == "01-loss":
                    target_signal = all_loss[:, -1]
                elif alg == "back-front-diff":
                    loss = all_loss[:, -1]
                    loss_init = all_loss[:, 0]
                    loss_diff = loss - loss_init
                    target_signal = loss_diff
                elif alg == "back-front-ratio":
                    loss_init = all_loss[:, 0]
                    loss = all_loss[:, -1]
                    target_signal = (loss + 1e-45) / (loss_init + 1e-45)
                # multiple case
                elif alg == "fed-loss":
                    target_signal = np.mean(all_loss, axis=1)
                elif alg == "fed-conf":
                    target_signal = np.mean(all_conf, axis=1)
                elif alg == "fed-rescaled":
                    target_signal = np.mean(all_rescaled, axis=1)
                elif "delta" in alg:
                    # f1-f0
                    if alg == "delta-diff":
                        loss_diff = all_loss[:, 1:] - all_loss[:, :-1]
                    elif alg == "delta-ratio":
                        loss_diff = (all_loss[:, 1:] + 1e-45) / (
                                all_loss[:, :-1] + 1e-45
                        )

                    target_diff = loss_diff[membership != -1]
                    target_membership = membership[membership != -1]
                    pop_diff = loss_diff[membership == -1]
                    # Clamp the valid iteration range.
                    valid_range = min(target_round - start_round, loss_diff.shape[1])
                    target_p = np.array(
                        [
                            compute_p_value(target_diff[:, t], pop_diff[:, t])
                            for t in range(valid_range)
                        ]
                    ).T

                    pop_p = np.array(
                        [
                            compute_p_value(pop_diff[:, t], pop_diff[:, t])
                            for t in range(valid_range)
                        ]
                    ).T

                    target_min_p = np.min(target_p, axis=1)
                    pop_min_p = np.min(pop_p, axis=1)
                    target_signal = np.concatenate(
                        [target_min_p, pop_min_p], axis=0
                    )
                    assert (
                            np.mean(
                                np.concatenate(
                                    [target_membership, np.ones(len(pop_diff)) * -1],
                                    axis=0,
                                )
                                - membership
                            )
                            == 0
                    )
                else:
                    raise ValueError(f"Unsupported algorithm: {alg}")

                print(
                    f"    Signal stats - min: {target_signal.min():.6f}, "
                    f"max: {target_signal.max():.6f}, std: {target_signal.std():.6f}"
                )
                train_signals = target_signal[membership == 1]
                test_signals = target_signal[membership == 0]
                pop_signals = target_signal[membership == -1]
                print(f"    Train signal: mean={train_signals.mean():.6f}, std={train_signals.std():.6f}")
                print(f"    Test signal: mean={test_signals.mean():.6f}, std={test_signals.std():.6f}")
                print(f"    Pop signal: mean={pop_signals.mean():.6f}, std={pop_signals.std():.6f}")

                # Run the population attack.
                train_acc = all_acc[membership == 1].mean()
                test_acc = all_acc[membership == 0].mean()
                train_loss = all_loss[membership == 1].mean()
                test_loss = all_loss[membership == 0].mean()
                
                # 
                tpr, fpr, auc_pop = population_attack(
                    train_signals,
                    test_signals,
                    pop_signals,
                )

                # Compute low-FPR TPRs.
                low1, _ = get_low(tpr, fpr, 0.001)
                low5, _ = get_low(tpr, fpr, 0.005)
                low10, _ = get_low(tpr, fpr, 0.01)
                low20, _ = get_low(tpr, fpr, 0.02)
                low50, _ = get_low(tpr, fpr, 0.05)

                # Save results.
                csv_filename = save_info_results_combined(
                    alg, random_seed, c_idx, auc_pop, train_acc, test_acc,
                    train_loss, test_loss, low1, low5, low10, low20, low50,
                    config, results_dir
                )
                
                print(f"    AUC: {auc_pop:.4f}")
                print(f"    TPR@FPR=0.01: {low10:.4f}")
                print(
                    f"    Sample counts: train={np.sum(membership == 1)}, "
                    f"test={np.sum(membership == 0)}, pop={np.sum(membership == -1)}"
                )
        else:
            print(f"  File not found: {file_path}")
    
    print("\nMembership inference attack complete")
    
    # Determine the CSV file name.
    csv_filename = f"auditing_results_{results_dir.name}.csv"
    print(f"Saved results to: {csv_filename}")
    
    # Load and print a short summary.
    if os.path.exists(csv_filename):
        results_df = pd.read_csv(csv_filename)
        print("\nAttack summary:")
        print("=" * 60)
        
        # Show experiment settings.
        if not results_df.empty:
            first_row = results_df.iloc[0]
            print(f"Setup: {first_row['algorithm']} + {first_row['partitioning']} + {first_row['attack_type']}")
            if first_row['defense_method']:
                print(f"Defense: {first_row['defense_method']}")
            if first_row['enable_dp']:
                print("DP: enabled")
        
        print("\nAverage performance by algorithm:")
        for alg in all_alg:
            alg_results = results_df[results_df['alg'] == alg]
            if not alg_results.empty:
                avg_auc = alg_results['auc'].mean()
                avg_tpr_01 = alg_results['low_1'].mean()
                print(f"{alg:15s}: AUC = {avg_auc:.4f}, TPR@FPR=0.01 = {avg_tpr_01:.4f}")
        
        # Show per-client results.
        print("\nPer-client results:")
        for c_idx in clients_list:
            client_results = results_df[results_df['client_idx'] == c_idx]
            if not client_results.empty:
                malicious_tag = "[malicious]" if c_idx in malicious_clients else "[normal]"
                print(f"\nClient {c_idx} {malicious_tag}:")
                for alg in all_alg:
                    alg_client_result = client_results[client_results['alg'] == alg]
                    if not alg_client_result.empty:
                        auc = alg_client_result['auc'].iloc[0]
                        tpr_01 = alg_client_result['low_1'].iloc[0]
                        print(f"  {alg:12s}: AUC = {auc:.4f}, TPR@FPR=0.01 = {tpr_01:.4f}")
    
    # Plot attack results.
    plot_attack_results(results_dir, all_alg, clients_list, csv_filename, malicious_clients)


def plot_attack_results(results_dir, all_alg, clients_list, csv_filename, malicious_clients_from_main=None):
    """Plot attack AUC by client."""
    if not os.path.exists(csv_filename):
        print(f"Skip plot: CSV not found: {csv_filename}")
        return

    results_df = pd.read_csv(csv_filename)

    if results_df.empty:
        print("Skip plot: empty results")
        return

    # Keep at most three algorithms for plotting.
    plot_algorithms = all_alg[:3] if len(all_alg) >= 3 else all_alg
    
    # Create subplots.
    n_plots = len(plot_algorithms)
    if n_plots == 0:
        print("Skip plot: no algorithms to draw")
        return
    elif n_plots == 1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 6))

    # Resolve malicious client info.
    malicious_clients = []

    # 1. Prefer the value passed from main.
    if malicious_clients_from_main is not None and isinstance(malicious_clients_from_main, list):
        malicious_clients = malicious_clients_from_main
        print(f"Using malicious clients from main: {malicious_clients}")

    # 2. Fallback to the CSV column.
    elif not results_df.empty and 'malicious_clients' in results_df.columns:
        first_row = results_df.iloc[0]
        try:
            malicious_str = str(first_row['malicious_clients'])
            malicious_str = malicious_str.strip()
            if malicious_str and malicious_str != 'nan' and malicious_str != '[]':
                malicious_clients = eval(malicious_str)
                print(f"Using malicious clients from CSV: {malicious_clients}")
            else:
                print(f"CSV malicious client field is empty: '{malicious_str}'")
        except Exception as e:
            print(f"Failed to parse CSV malicious clients: {e}")

    # 3. Last fallback: reload config.
    if not malicious_clients and not results_df.empty:
        try:
            config = load_experiment_config(results_dir)
            malicious_clients = config.get('malicious_clients', [])
            if malicious_clients:
                print(f"Using malicious clients from config: {malicious_clients}")
            else:
                print("Config does not define malicious clients")
        except Exception as e:
            print(f"Failed to reload config: {e}")

    # Ensure list type.
    if not isinstance(malicious_clients, list):
        malicious_clients = []

    print(f"Final malicious client list: {malicious_clients}")

    # Show debug info if still missing.
    if not malicious_clients:
        print("Malicious client info not found. All clients will be shown as normal.")

        print(f"  - CSV columns: {list(results_df.columns)}")
        if not results_df.empty:
            print(f"  - First row: {results_df.iloc[0].to_dict()}")

    for i, alg in enumerate(plot_algorithms):
        ax = axes[i] if n_plots > 1 else axes[0]
        alg_results = results_df[results_df['alg'] == alg].sort_values('client_idx')

        if not alg_results.empty:
            client_ids = alg_results['client_idx'].values
            aucs = alg_results['auc'].values

            # Set bar colors by client type.
            colors = []
            for cid in client_ids:
                if cid in malicious_clients:
                    colors.append('red')
                else:
                    colors.append('skyblue')

            # Draw bars.
            bars = ax.bar(range(len(client_ids)), aucs, color=colors, alpha=0.7)

            # Set title and labels.
            alg_name_map = {
                'our_loss': 'Loss Trend',
                'our_conf': 'Confidence Trend',
                'our_rescaled': 'Rescaled Trend'
            }
            ax.set_title(f'{alg_name_map.get(alg, alg)} Attack AUC', fontsize=12, fontweight='bold')
            ax.set_xlabel('Client ID')
            ax.set_ylabel('AUC')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)

            # Set x tick labels.
            ax.set_xticks(range(len(client_ids)))
            labels = []
            for cid in client_ids:
                if cid in malicious_clients:
                    labels.append(f'C{cid}')
                else:
                    labels.append(f'C{cid}')
            ax.set_xticklabels(labels, fontsize=10)

            # Add value labels.
            for j, (bar, auc_val) in enumerate(zip(bars, aucs)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                        f'{auc_val:.3f}', ha='center', va='bottom', fontsize=9)

            # Add the random-guess baseline.
            ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Guess')
            ax.legend(fontsize=8)

    # Add a global title.
    experiment_info = ""
    if not results_df.empty:
        first_row = results_df.iloc[0]
        experiment_info = f"{first_row['algorithm'].upper()} + {first_row['attack_type']} Attack"
        if first_row.get('defense_method'):
            experiment_info += f" + {first_row['defense_method']} Defense"
        if first_row.get('enable_dp'):
            experiment_info += " + DP"

    fig.suptitle(f'Membership Inference Attack Results\n{experiment_info}',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    # Save the figure.
    png_filename = f'membership_attack_{results_dir.name}.png'
    plt.savefig(png_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved plot to: {png_filename}")

    # Print a short interpretation guide.
    print("\nInterpretation:")
    print("- AUC > 0.7: strong attack")
    print("- AUC = 0.5: random guess")
    print("- AUC < 0.5: weak attack")
    print("- red = malicious client, blue = normal client")

if __name__ == "__main__":
    main() 
