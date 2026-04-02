import torch

from defenselib.base import BaseDefense


class TrimmedMeanDefense(BaseDefense):
    name = "trimmed_mean"

    def aggregate(self, client_models, global_model, device):
        beta = getattr(self.config, "trim_beta", getattr(self.config, "trim_ratio", 0.1))
        with torch.no_grad():
            w_avg = {}
            ref_model = client_models[0]
            for name in ref_model.keys():
                dtype = ref_model[name].dtype
                param_stack = [client_model_state[name].to(device) for client_model_state in client_models]
                param_tensor = torch.stack(param_stack, dim=0)
                if dtype.is_floating_point:
                    n_clients = len(param_stack)
                    n_excluded = int(n_clients * beta)
                    if n_clients - 2 * n_excluded < 1:
                        w_avg[name] = torch.mean(param_tensor, dim=0)
                    else:
                        sorted_params, _ = torch.sort(param_tensor, dim=0)
                        trimmed_params = sorted_params[n_excluded: n_clients - n_excluded] if n_excluded > 0 else sorted_params
                        w_avg[name] = torch.mean(trimmed_params, dim=0)
                else:
                    w_avg[name] = torch.mean(param_tensor.float(), dim=0).to(dtype)
            global_model.load_state_dict(w_avg)
            return w_avg
