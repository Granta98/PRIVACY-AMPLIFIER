import torch

from defenselib.base import BaseDefense


class MedianDefense(BaseDefense):
    name = "median"

    def aggregate(self, client_models, global_model, device):
        if not client_models:
            return None
        with torch.no_grad():
            w_avg = {}
            for name in client_models[0].keys():
                base_param = client_models[0][name]
                if base_param.dtype.is_floating_point:
                    param_stack = []
                    for client_model_state in client_models:
                        client_param = client_model_state.get(name)
                        if client_param is None:
                            continue
                        if client_param.device != base_param.device:
                            client_param = client_param.to(base_param.device)
                        param_stack.append(client_param.detach())
                    w_avg[name] = torch.median(torch.stack(param_stack, dim=0), dim=0)[0] if param_stack else base_param.detach()
                else:
                    w_avg[name] = base_param.detach()
            global_model.load_state_dict(w_avg)
            return w_avg
