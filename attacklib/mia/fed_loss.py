from attacklib.mia.base import BaseTrajectoryAttack


class FedLossAttack(BaseTrajectoryAttack):
    name = "fed-loss"
    signal_key = "loss"
