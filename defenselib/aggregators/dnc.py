import numpy as np
import torch

from defenselib.aggregators.fedavg import FedAvgDefense
from defenselib.base import BaseDefense


class DnCDefense(BaseDefense):
    name = "dnc"

    def aggregate(self, client_models, global_model, device):
        n = len(client_models)
        if n == 0:
            return None
        if n <= 2:
            return FedAvgDefense(self.config).aggregate(client_models, global_model, device)

        global_state = global_model.state_dict()
        param_names = [
            name for name, p in global_state.items()
            if torch.is_tensor(p) and p.dtype.is_floating_point
        ]
        total_dim = sum(global_state[name].numel() for name in param_names)
        gradient_updates = torch.zeros((n, total_dim), dtype=torch.float32)

        with torch.no_grad():
            for i, client_sd in enumerate(client_models):
                offset = 0
                for name in param_names:
                    g_param = global_state[name].detach()
                    c_param = client_sd[name].detach().to(g_param.device)
                    diff = (c_param - g_param).view(-1)
                    dim = diff.numel()
                    gradient_updates[i, offset:offset + dim] = diff.to(gradient_updates.device)
                    offset += dim

        gradient_updates = gradient_updates.cpu().numpy()
        num_clients, num_param = gradient_updates.shape

        subsample_frac = getattr(self.config, "subsample_frac", 0.2)
        num_iters = getattr(self.config, "num_iters", 5)
        fliter_frac = getattr(self.config, "fliter_frac", 1.0)
        num_adv = getattr(self.config, "num_adv", 1)
        k = int(num_clients - fliter_frac * num_adv)
        k = max(1, min(k, num_clients))
        benign_idx = set(range(num_clients))

        for _ in range(num_iters):
            subsample_dim = max(1, int(subsample_frac * num_param))
            subsample_dim = min(subsample_dim, num_param)
            param_idx = np.random.choice(np.arange(num_param), subsample_dim, replace=False)
            sampled_grads = gradient_updates[:, param_idx]
            mu = np.mean(sampled_grads, axis=0)
            centered_grads = sampled_grads - mu
            try:
                _, _, matrix_v = np.linalg.svd(centered_grads, full_matrices=False)
            except np.linalg.LinAlgError:
                return FedAvgDefense(self.config).aggregate(client_models, global_model, device)
            v = matrix_v[0, :]
            proj = np.dot(centered_grads, v)
            score = proj ** 2
            dnc_idx = np.argpartition(score, k - 1, axis=0)[:k] if k < len(score) else np.arange(len(score))
            new_benign = set(dnc_idx)
            benign_idx = benign_idx.intersection(new_benign) if benign_idx else new_benign
            if not benign_idx:
                benign_idx = new_benign
                break

        benign_models = [client_models[i] for i in sorted(list(benign_idx))]
        return FedAvgDefense(self.config).aggregate(benign_models, global_model, device)
