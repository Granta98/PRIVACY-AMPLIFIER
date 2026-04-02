from pathlib import Path
from typing import Callable, List, Optional, Tuple

from attacklib.manager import AttackManager
from defenselib import DefenseManager

from .utils import (
    clone_state_dict,
    ndarrays_to_state_dict,
    require_flwr,
    save_round_updates,
    state_dict_to_ndarrays,
)


try:
    import flwr as fl
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
except ImportError:  # pragma: no cover - optional dependency
    fl = None
    ndarrays_to_parameters = None
    parameters_to_ndarrays = None


class AttackAwareFedAvg(fl.server.strategy.FedAvg if fl is not None else object):
    def __init__(
        self,
        model_fn: Callable[[], object],
        config,
        device,
        results_dir: Optional[str] = None,
        *args,
        **kwargs,
    ):
        require_flwr()
        super().__init__(*args, **kwargs)
        self.model_fn = model_fn
        self.config = config
        self.device = device
        self.results_dir = Path(results_dir) if results_dir is not None else None
        self.defense_manager = DefenseManager(config)
        self.attack_manager = AttackManager(config)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        template_model = self.model_fn().to(self.device)
        client_states = []
        client_ids = []

        for client_proxy, fit_res in results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            state_dict = ndarrays_to_state_dict(template_model, ndarrays)
            client_states.append(state_dict)
            cid = fit_res.metrics.get("client_id", getattr(client_proxy, "cid", len(client_ids)))
            client_ids.append(int(cid))

        defense_model = self.model_fn().to(self.device)
        aggregated_state = self.defense_manager.aggregate(client_states, defense_model, self.device)
        if aggregated_state is None:
            return None, {}

        aggregated_parameters = ndarrays_to_parameters(state_dict_to_ndarrays(defense_model.state_dict()))
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn is not None:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        self._maybe_handle_server_mia(server_round, defense_model, client_states, client_ids)
        return aggregated_parameters, metrics_aggregated

    def _maybe_handle_server_mia(self, server_round, global_model, client_states, client_ids):
        if not getattr(self.config, "mia_args", None) or not self.config.mia_args.enable_attack:
            return

        if self.results_dir is not None and self.config.mia_args.visibility == "per_client_update":
            save_path = save_round_updates(self.results_dir, server_round, client_states, client_ids)
            print(f"Flower saved per-client updates: {save_path}")

        mia_attack = self.attack_manager.mia_attack
        if mia_attack is None:
            return

        infer_rounds = set(int(item) for item in self.config.mia_args.infer_rounds)
        if infer_rounds and server_round not in infer_rounds:
            return

        if hasattr(mia_attack, "infer_from_updates"):
            output = mia_attack.infer_from_updates(
                round_number=server_round,
                client_states=client_states,
                client_ids=client_ids,
                global_model=global_model,
                metrics=self.config.mia_args.metrics,
            )
            if self.results_dir is not None and output is not None:
                save_path = self.results_dir / f"flower_mia_round_{server_round}.pkl"
                with open(save_path, "wb") as file:
                    import pickle

                    pickle.dump(output, file)
                print(f"Flower saved MIA output: {save_path}")

    def configure_fit(self, server_round, parameters, client_manager):
        fit_ins_list = super().configure_fit(server_round, parameters, client_manager)
        patched = []
        for client_proxy, fit_ins in fit_ins_list:
            fit_ins.config["server_round"] = server_round
            fit_ins.config.setdefault("local_epochs", self.config.epochs_per_round)
            patched.append((client_proxy, fit_ins))
        return patched
