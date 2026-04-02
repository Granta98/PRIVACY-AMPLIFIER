class BaseDefense:
    name = "base"

    def __init__(self, config=None):
        self.config = config

    def aggregate(self, client_models, global_model, device):
        raise NotImplementedError
