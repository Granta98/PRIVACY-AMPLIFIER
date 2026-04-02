import jsonlines
import numpy as np
import pickle
from pathlib import Path

from attacklib.base import AttackOutput, BaseAttack
from utils import compute_cos_attack_scores, get_low, get_trend_slope, population_attack


def filter_metrics(result, metrics):
    if not metrics:
        return result
    requested = {str(metric).upper() for metric in metrics}
    filtered = {}
    if "AUC" in requested:
        filtered["auc"] = result.get("auc")
    if "LOGAUC" in requested and "log_auc" in result:
        filtered["log_auc"] = result.get("log_auc")
    if "TPR" in requested:
        filtered["tprs"] = result.get("tprs", {})
    if not filtered:
        return result
    return filtered


class BaseMIAAttack(BaseAttack):
    category = "mia"


class BaseTrajectoryAttack(BaseMIAAttack):
    signal_key = "loss"
    negate_signal = False
    aggregate = "mean"

    def _load_signal(self, results_dir, client_id, infer_round=None):
        results_dir = Path(results_dir)
        file_path = results_dir / f"{client_id}_pred.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(f"Prediction trace not found: {file_path}")
        sequences = []
        with jsonlines.open(file_path) as reader:
            for obj in reader:
                current_round = int(list(obj.keys())[0])
                if infer_round is not None and current_round > int(infer_round):
                    break
                sequences.append(obj[str(current_round)][self.signal_key])
        if not sequences:
            raise ValueError(f"No trace values found in {file_path} for {self.signal_key}.")
        values = np.array(sequences).T
        if self.negate_signal:
            values = -values
        if self.aggregate == "trend":
            return get_trend_slope(values)
        return np.mean(values, axis=1)

    def _load_membership(self, results_dir, client_id):
        split_path = Path(results_dir) / "data_splits.pkl"
        with open(split_path, "rb") as file:
            list_dict = pickle.load(file)
        client_splits = list_dict[client_id]
        membership = np.concatenate(
            [
                len(client_splits["train"]) * [1],
                len(client_splits["test"]) * [0],
                len(client_splits.get("rest", [])) * [-1],
            ]
        )
        return membership

    def infer(self, results_dir, client_id, infer_round=None, metrics=None, **kwargs):
        signals = self._load_signal(results_dir, client_id, infer_round=infer_round)
        membership = self._load_membership(results_dir, client_id)
        train_signals = signals[membership == 1]
        test_signals = signals[membership == 0]
        pop_signals = signals[membership == -1]
        if pop_signals.size > 0:
            tpr, fpr, auc_score = population_attack(train_signals, test_signals, pop_signals)
            result = {
                "auc": auc_score,
                "tprs": {
                    0.001: get_low(tpr, fpr, 0.001)[0],
                    0.005: get_low(tpr, fpr, 0.005)[0],
                    0.01: get_low(tpr, fpr, 0.01)[0],
                },
            }
        else:
            result = compute_cos_attack_scores(train_signals, test_signals)
        return AttackOutput(scores=result, metrics=filter_metrics(result, metrics))
