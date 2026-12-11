import torch
import torch.nn as nn

from model.filters import ContrastStretch, LocalKernel, DarkChannelDefog, Homomorphic, HistEq, AODFilter
from model.encoder import Encoder
from model.param_maker import ParamMaker
from model.gate import Gate

from config import EMB, DEFOG_MAX_OMEGA


class SpaGate(nn.Module):

    def __init__(self):
        super().__init__()
        self.names = ["tone", "kernel", "defog", "homomorphic", "histeq", "aod"]
        self.filters = nn.ModuleList([ContrastStretch(), LocalKernel(), DarkChannelDefog(), Homomorphic(), HistEq(), AODFilter()])
        self.enc = Encoder()
        self.pm = ParamMaker(EMB, self.filters)
        self.gates = nn.ModuleList([Gate() for _ in self.names])

    def forward(self, x):
        e = self.enc(x)
        raw = self.pm(e)

        # histeq has no parameters, so raw.get gives None for it
        outs = [f(x, raw.get(i)) for i, f in enumerate(self.filters)]
        G = torch.cat([gate(x, t, e) for gate, t in zip(self.gates, outs)], dim=1)

        # out = x + sum_i Gn_i * (t_i - x), Gn = G / max(1, sum G), so the gates only shrink where they add up to more than 1
        Gn = G / torch.clamp(G.sum(dim=1, keepdim=True), min=1.0)
        out = x
        for i, t in enumerate(outs):
            out = out + Gn[:, i:i + 1] * (t - x)
        return out.clamp(0, 1), G

    @torch.no_grad()
    def defog_omega(self, x):
        raw = self.pm(self.enc(x))[self.names.index("defog")]
        return (DEFOG_MAX_OMEGA * torch.sigmoid(raw)).mean().item()