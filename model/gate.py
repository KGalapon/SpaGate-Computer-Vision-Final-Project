import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import EMB, GATE_CHANNELS, GATE_SCALE, GATE_DETACH_FILTER

GATE_LOGIT_LIMIT = 4.0
GATE_INIT_PROB = 0.2


class Gate(nn.Module):

    def __init__(self, emb=EMB, ch=GATE_CHANNELS, scale=GATE_SCALE, detach_filter=GATE_DETACH_FILTER):
        super().__init__()
        self.ch = ch
        self.scale = scale
        self.detach_filter = detach_filter

        # three convs on [x, t, t - x] (9 channels), each one gets a film layer made from the embedding
        self.convs = nn.ModuleList()
        self.films = nn.ModuleList()
        for c_in in (9, ch, ch):
            self.convs.append(nn.Conv2d(c_in, ch, kernel_size=3, padding=1))
            film = nn.Linear(emb, 2 * ch)
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
            self.films.append(film)

        # every gate starts at GATE_INIT_PROB
        self.out = nn.Conv2d(ch, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, math.log(GATE_INIT_PROB / (1 - GATE_INIT_PROB)))

    def forward(self, x, t, e):
        """
        x = image (B, 3, H, W)
        t = output of the filter (B, 3, H, W)
        e = embedding (B, emb)
        """
        batch_size = x.shape[0]
        height, width = x.shape[-2:]

        if self.detach_filter:
            t = t.detach()

        h = torch.cat([x, t, t - x], dim=1)
        if self.scale != 1:
            h = F.interpolate(h, scale_factor=self.scale, mode="bilinear", align_corners=False)

        for conv, film in zip(self.convs, self.films):
            film_g, film_b = film(e).chunk(2, dim=1)
            film_g = film_g.view(batch_size, self.ch, 1, 1)
            film_b = film_b.view(batch_size, self.ch, 1, 1)

            # the embedding scales and shifts every feature map
            h = F.relu(conv(h) * (1 + film_g) + film_b)

        # sigmoid(4 tanh(z / 4)) stays in (0.018, 0.982), so the gate can never saturate to a dead 0 or 1
        g = torch.sigmoid(GATE_LOGIT_LIMIT * torch.tanh(self.out(h) / GATE_LOGIT_LIMIT))

        if self.scale != 1:
            g = F.interpolate(g, size=(height, width), mode="bilinear", align_corners=False)
        return g