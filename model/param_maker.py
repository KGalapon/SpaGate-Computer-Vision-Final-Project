import torch
import torch.nn as nn

from config import PARAM_HIDDEN_DIM

IDENTITY_NOISE = 0.1


class ParamMaker(nn.Module):

    def __init__(self, emb, filters, hidden=PARAM_HIDDEN_DIM):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(emb, hidden), nn.ReLU())

        # one head per filter that has parameters, keyed by the filter index
        self.heads = nn.ModuleDict()
        for i, f in enumerate(filters):
            if f.n_params > 0:
                head = nn.Linear(hidden, f.n_params)
                nn.init.zeros_(head.weight)
                with torch.no_grad():
                    bias = f.init_bias().clone()

                    # a head that starts at exactly zero gets a little noise, so its gate has something to learn from
                    if bool((bias == 0).all()):
                        bias += IDENTITY_NOISE * torch.randn_like(bias)
                    head.bias.copy_(bias)
                self.heads[str(i)] = head

    def forward(self, e):
        z = self.trunk(e)
        return {int(key): head(z) for key, head in self.heads.items()}