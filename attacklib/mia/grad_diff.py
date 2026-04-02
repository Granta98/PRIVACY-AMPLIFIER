from pathlib import Path

from attacklib.base import AttackOutput
from attacklib.mia.base import BaseMIAAttack, filter_metrics
from utils import compute_cos_attack_scores, load_train_test_scores


class GradDiffAttack(BaseMIAAttack):
    name = "Grad-Diff"

    def infer(self, score_file, metrics=None, include_mix=True, **kwargs):
        score_file = Path(score_file)
        train, test = load_train_test_scores(str(score_file), train_key="train_diffs", test_keys=("test_diffs", "val_diffs"))
        result = {"test": filter_metrics(compute_cos_attack_scores(train, test), metrics)}
        if include_mix:
            train, mix = load_train_test_scores(str(score_file), train_key="train_diffs", test_keys=("mix_diffs", "val_diffs"))
            result["mix"] = filter_metrics(compute_cos_attack_scores(train, mix), metrics)
        return AttackOutput(scores=result, metrics=result.get("test", {}), extra={"score_file": str(score_file)})
