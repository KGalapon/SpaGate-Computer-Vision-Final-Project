import torch.nn as nn
import torch.nn.functional as F

from config import EMB, ENCODER_INPUT_SIZE, ENCODER_CHANNELS, LEAKY_SLOPE


class Encoder(nn.Module):

    def __init__(self, emb=EMB):
        super().__init__()
        layers = []
        for c_in, c_out in zip(ENCODER_CHANNELS[:-1], ENCODER_CHANNELS[1:]):
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1))
            layers.append(nn.LeakyReLU(LEAKY_SLOPE, inplace=True))
        self.net = nn.Sequential(*layers)
        self.fc = nn.Linear(ENCODER_CHANNELS[-1], emb)

    def forward(self, x):
        # (B, 3, H, W) -> (B, 3, 256, 256) -> (B, 32, 8, 8) -> (B, 32) -> (B, emb)
        x = F.interpolate(x, size=(ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE), mode="bilinear", align_corners=False)
        pooled = self.net(x).mean(dim=(2, 3))
        return F.leaky_relu(self.fc(pooled), LEAKY_SLOPE)