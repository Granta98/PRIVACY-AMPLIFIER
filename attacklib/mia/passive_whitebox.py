from attacklib.base import AttackOutput
from attacklib.mia.base import BaseMIAAttack
from whitebox_utils import format_metric, run_meminf_attack


class PassiveWhiteBoxAttack(BaseMIAAttack):
    name = "PassiveWhiteBox"

    def infer(self, **kwargs):
        res_train, res_test, attack_model, class_dim = run_meminf_attack(**kwargs)
        result = {
            "train_attack_accuracy": format_metric(res_train),
            "test_attack_accuracy": format_metric(res_test),
            "class_dim": class_dim,
        }
        return AttackOutput(metrics=result, extra={"attack_model": attack_model})
