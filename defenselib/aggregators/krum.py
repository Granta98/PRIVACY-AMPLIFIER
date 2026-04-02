import torch

from defenselib.aggregators.fedavg import FedAvgDefense
from defenselib.base import BaseDefense


class KrumDefense(BaseDefense):
    name = "krum"

    def aggregate(self, client_models, global_model, device):
        n = len(client_models)
        if n == 0:
            return global_model.state_dict()

        f = max(0, int(getattr(self.config, "krum_f", 0)))
        if f > (n - 2) // 2 or 2 * f + 2 >= n:
            return FedAvgDefense(self.config).aggregate(client_models, global_model, device)

        param_names = [k for k, v in client_models[0].items() if hasattr(v, "dtype") and v.dtype.is_floating_point]
        base_shapes = {name: client_models[0][name].shape for name in param_names}

        client_vectors = []
        valid_indices = []
        for idx, client_model_state in enumerate(client_models):
            vector_parts = []
            ok = True
            for name in param_names:
                if name not in client_model_state:
                    ok = False
                    break
                tensor = client_model_state[name]
                if not tensor.dtype.is_floating_point or tensor.shape != base_shapes[name]:
                    ok = False
                    break
                vector_parts.append(tensor.flatten())
            if not ok:
                continue
            client_vectors.append(torch.cat(vector_parts).detach().to(device))
            valid_indices.append(idx)

        m = len(client_vectors)
        if m == 0 or 2 * f + 2 >= m:
            return FedAvgDefense(self.config).aggregate(client_models, global_model, device)

        neighbor_count = m - f - 2
        if neighbor_count <= 0 or neighbor_count > m - 1:
            return FedAvgDefense(self.config).aggregate(client_models, global_model, device)

        stacked = torch.stack(client_vectors, dim=0)
        dist_matrix = torch.cdist(stacked, stacked, p=2)
        dist_matrix.fill_diagonal_(float("inf"))

        scores = []
        for i in range(m):
            distances_i = dist_matrix[i].topk(k=neighbor_count, largest=False).values
            scores.append(distances_i.sum().item())

        local_idx = min(range(m), key=lambda i: scores[i])
        selected_global_idx = valid_indices[local_idx]
        selected_model = client_models[selected_global_idx]
        global_model.load_state_dict(selected_model)
        return selected_model
