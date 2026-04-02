# PRIVACY-AMPLIFIER

Official codebase for the `PRIVACY-AMPLIFIER` paper.

This repository implements federated learning experiments with:

- poisoning attacks
- membership inference attacks
- aggregation defenses

The attack library is intended for convenient exploration of how poisoning attacks and membership inference attacks interact within the same federated learning setting.

## Overview

Main entry:

```bash
python federated_learning_training.py --config config.yaml
```

The codebase is organized as follows:

- `federated_learning_training.py`: main training script
- `attacklib/`: attack implementations used by the training pipeline
- `defenselib/`: aggregation defenses
- `attacks/`: standalone analysis scripts
- `adapters/`: framework adapters

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

`requirements.txt` covers the main local training and evaluation pipeline.

## Datasets

Supported datasets:

- `cifar10`
- `cifar100`
- `mnist`
- `dermnet`
- `fer2013`

For `dermnet`, preprocess the dataset first:

```bash
python create_skin_dataset_separated.py
```

## Running Experiments

Run with the default config:

```bash
python federated_learning_training.py --config config.yaml
```

Override selected options from the command line:

```bash
python federated_learning_training.py --config config.yaml --num_rounds 50 --dataset cifar10
```

## Configuration

Experiments are controlled through `config.yaml`.

Minimal example:

```yaml
num_parties: 5
num_rounds: 200
epochs_per_round: 1
algorithm: "fedavg"

model_name: "resnet18"
dataset: "fer2013"
partitioning: "iidk_without_res"

batch_size: 128
learning_rate: 0.001
device: "auto"
output_dir: "results"
```

Poisoning attacks are configured through `poison_args`:

```yaml
poison_args:
  enable_attack: true
  attack_type: data_poisoning
  attack_name: BadNets
  malicious_client_percent: 10%
  poison_rate: 0.4
  source_label: 2
  target_label: 7
```

Membership inference attacks are configured through `mia_args`:

```yaml
mia_args:
  enable_attack: true
  attacker_role: server
  mia_name: Grad-Cosine
  visibility: per_client_update
  target_client: [0]
  infer_rounds: [100]
  metrics: [AUC, TPR]
```

Supported poisoning attacks:

- `LabelFlip`
- `RandomLabel`
- `TargetedFlip`
- `BadNets`
- `CleanLabel`
- `SignFlipping`
- `ModelPoisoning`

Supported membership inference attacks:

- `Grad-Cosine`
- `Grad-Diff`
- `Avg-Cosine`
- `PassiveWhiteBox`
- `fed-loss`
- `fed-logit`
- `fed-rescaled`

Supported defenses:

- `null`
- `trimmed_mean`
- `median`
- `krum`
- `dnc`

## Outputs

Results are saved to:

```text
results/<experiment_name>/
```

Typical files:

- `config.yaml`
- `data_splits.pkl`
- `experiment_info.pkl`
- `final_model.pth`
- `*_pred.jsonl`
- `client_*_losses_epoch*.pkl`

## Evaluation Scripts

Standalone scripts are provided in `attacks/`, for example:

- `attacks/FTA.py`
- `attacks/grad_cosine.py`
- `attacks/grad_diff.py`
- `attacks/avg_cosine.py`
- `attacks/passive_whitebox_attack.py`

These scripts are intended for post-hoc analysis on saved experiment outputs.
