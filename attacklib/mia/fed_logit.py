from attacklib.mia.base import BaseTrajectoryAttack


class FedLogitAttack(BaseTrajectoryAttack):
    name = "fed-logit"
    signal_key = "logits"
