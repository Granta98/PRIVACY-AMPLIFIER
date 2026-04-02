from attacklib.mia.base import BaseTrajectoryAttack


class FedRescaledAttack(BaseTrajectoryAttack):
    name = "fed-rescaled"
    signal_key = "rescaled"
    negate_signal = True
