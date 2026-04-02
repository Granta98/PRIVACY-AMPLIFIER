import torch

from defenselib.base import BaseDefense


class FedAvgDefense(BaseDefense):
    name = "fedavg"

    def aggregate(self, client_models, global_model, device):
        with torch.no_grad():
            avg_weight = 1.0 / len(client_models)
            w_avg = {}
            for name in client_models[0].keys():
                w_avg[name] = client_models[0][name] * avg_weight

            for i in range(1, len(client_models)):
                for name in client_models[i].keys():
                    if name in w_avg:
                        client_param = client_models[i][name]
                        if client_param.device != w_avg[name].device:
                            client_param = client_param.to(w_avg[name].device)
                        w_avg[name] += client_param * avg_weight

            global_model.load_state_dict(w_avg)
            return w_avg
