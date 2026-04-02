from pathlib import Path

from attacklib.base import AttackOutput
from attacklib.mia.base import BaseMIAAttack, filter_metrics
from utils import compute_cos_attack_scores, detect_mia_loss_template, mean_scores_over_epochs


class AvgCosineAttack(BaseMIAAttack):
    name = "Avg-Cosine"

    def infer(self, results_dir, client_id, infer_round=None, metrics=None, **kwargs):
        results_dir = Path(results_dir)
        tmpl, epochs, _ = detect_mia_loss_template(str(results_dir), client_id=client_id)
        if not tmpl or not epochs:
            raise FileNotFoundError(f"No MIA score files found under {results_dir}.")
        use_epochs = [epoch for epoch in epochs if infer_round is None or epoch <= int(infer_round)]
        if not use_epochs:
            raise ValueError(f"No score epochs available for infer_round={infer_round}.")
        train, test = mean_scores_over_epochs(
            tmpl,
            use_epochs,
            train_key="train_cos",
            test_keys=("test_cos", "val_cos"),
            client_id=client_id,
        )
        result = {"test": filter_metrics(compute_cos_attack_scores(train, test), metrics)}
        train, mix = mean_scores_over_epochs(
            tmpl,
            use_epochs,
            train_key="train_cos",
            test_keys=("mix_cos", "val_cos"),
            client_id=client_id,
        )
        result["mix"] = filter_metrics(compute_cos_attack_scores(train, mix), metrics)
        return AttackOutput(scores=result, metrics=result.get("test", {}), extra={"epochs": use_epochs})
