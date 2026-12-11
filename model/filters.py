import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    CONTRAST_NUM_SEGMENTS,
    KERNEL_SIZE, KERNEL_SCALE,
    DEFOG_PATCH_SIZE, DEFOG_MIN_TRANSMISSION, DEFOG_MIN_AIRLIGHT, DEFOG_TOP_FRACTION,
    DEFOG_MAX_OMEGA, DEFOG_INIT_RAW,
    HOMO_PAD, HOMO_CUTOFF_RANGE, HOMO_GAIN_LOW_RANGE, HOMO_GAIN_HIGH_RANGE,
    HOMO_INIT_CUTOFF, HOMO_INIT_GAIN_LOW, HOMO_INIT_GAIN_HIGH,
    HIST_NUM_BINS,
    AOD_CHANNELS, AOD_K_MAX, AOD_B_RANGE,
)


def luminance(image):
    # Y = 0.27 R + 0.67 G + 0.06 B
    return 0.27 * image[:, 0:1] + 0.67 * image[:, 1:2] + 0.06 * image[:, 2:3]


def squash_to_range(raw_value, low, high):
    return low + (high - low) * torch.sigmoid(raw_value)


def raw_value_for_target(target, low, high):
    # inverse of squash_to_range at raw = this value
    fraction = (target - low) / (high - low)
    return math.log(fraction / (1 - fraction))


class ContrastStretch(nn.Module):
    n_params = 3 * CONTRAST_NUM_SEGMENTS

    def __init__(self):
        super().__init__()
        self.register_buffer("r", torch.linspace(0, 1, CONTRAST_NUM_SEGMENTS + 1))

    def init_bias(self):
        # equal heights, s = r, a straight line
        return torch.zeros(self.n_params)

    def output_knots(self, raw):
        batch_size = raw.shape[0]
        logits = raw.view(batch_size, 3, CONTRAST_NUM_SEGMENTS)

        # s_k = cumulative sum of the softmax heights, so s_0 = 0, s_K = 1 and the curve never goes down
        heights = torch.softmax(logits, dim=-1)
        zero = torch.zeros(batch_size, 3, 1, device=raw.device, dtype=raw.dtype)
        return torch.cat([zero, torch.cumsum(heights, dim=-1)], dim=-1)

    def channel_contrast_stretch(self, x_channel, s_values):
        batch_size = x_channel.shape[0]
        result = torch.zeros_like(x_channel)

        for k in range(CONTRAST_NUM_SEGMENTS):
            r_left, r_right = self.r[k], self.r[k + 1]
            s_left = s_values[:, k].view(batch_size, 1, 1)
            s_right = s_values[:, k + 1].view(batch_size, 1, 1)

            # straight line between the two knots
            slope = (s_right - s_left) / (r_right - r_left)
            value = s_left + slope * (x_channel - r_left)

            if k < CONTRAST_NUM_SEGMENTS - 1:
                in_segment = (x_channel >= r_left) & (x_channel < r_right)
            else:
                in_segment = x_channel >= r_left
            result = torch.where(in_segment, value, result)
        return result

    def forward(self, x, raw):
        s = self.output_knots(raw)
        channels = [self.channel_contrast_stretch(x[:, c], s[:, c]) for c in range(3)]
        return torch.stack(channels, dim=1)


class LocalKernel(nn.Module):
    # out = x * (k1 * x) + (k2 * x) + x, zero kernels give x
    n_params = 2 * 3 * KERNEL_SIZE * KERNEL_SIZE

    def init_bias(self):
        return torch.zeros(self.n_params)

    def make_kernels(self, raw):
        # tanh bounds the kernels, the scale keeps the 81 taps from blowing up
        kernels = torch.tanh(raw) * KERNEL_SCALE
        return kernels.view(raw.shape[0], 2, 3, KERNEL_SIZE, KERNEL_SIZE)

    def channel_local_filter(self, x_channel, kernel_1, kernel_2):
        half = KERNEL_SIZE // 2

        outputs = []
        for b in range(x_channel.shape[0]):
            image = x_channel[b].unsqueeze(0).unsqueeze(0)
            padded = F.pad(image, [half, half, half, half], mode="reflect")

            response_1 = F.conv2d(padded, kernel_1[b].view(1, 1, KERNEL_SIZE, KERNEL_SIZE))
            response_2 = F.conv2d(padded, kernel_2[b].view(1, 1, KERNEL_SIZE, KERNEL_SIZE))
            outputs.append((image * response_1 + response_2 + image)[0, 0])
        return torch.stack(outputs, dim=0)

    def forward(self, x, raw):
        kernels = self.make_kernels(raw)
        channels = [self.channel_local_filter(x[:, c], kernels[:, 0, c], kernels[:, 1, c]) for c in range(3)]
        return torch.clamp(torch.stack(channels, dim=1), 0, 1)


class DarkChannelDefog(nn.Module):
    # I = J * T + A * (1 - T)  =>  J = (I - A) / T + A
    # dark(I / A) = 1 - T for a clear scene, so T = 1 - omega * dark(I / A), omega is the only learned value
    n_params = 1

    def init_bias(self):
        return torch.tensor([DEFOG_INIT_RAW])

    def dark(self, x):
        # min over the colours, then a min-pool (max-pool of the negative) over a patch
        x_min = torch.min(x, dim=1, keepdim=True).values
        pooled = F.max_pool2d(-x_min, kernel_size=DEFOG_PATCH_SIZE, stride=1, padding=DEFOG_PATCH_SIZE // 2)
        return -pooled

    def estimate_A(self, I, fog_mask):
        batch_size, _, height, width = I.shape
        num_top_pixels = max(1, int(DEFOG_TOP_FRACTION * height * width))

        # A = average colour of the foggiest pixels
        A_list = []
        for b in range(batch_size):
            top_indices = torch.topk(fog_mask[b].flatten(), num_top_pixels).indices
            A_list.append(I[b].reshape(3, height * width)[:, top_indices].mean(dim=1))

        A = torch.stack(A_list, dim=0).view(batch_size, 3, 1, 1)
        return torch.clamp(A, min=DEFOG_MIN_AIRLIGHT).detach()

    def estimate_T(self, I, A, omega):
        T = 1 - omega * self.dark(I / A)
        return torch.clamp(T, min=DEFOG_MIN_TRANSMISSION)

    def forward(self, I, raw):
        omega = (DEFOG_MAX_OMEGA * torch.sigmoid(raw)).view(I.shape[0], 1, 1, 1)

        A = self.estimate_A(I, self.dark(I))
        T = self.estimate_T(I, A, omega)
        return torch.clamp((I - A) / T + A, 0, 1)


class Homomorphic(nn.Module):
    # filter the log luminance in the frequency domain with a high pass gaussian
    # H(f) = gain_low + (gain_high - gain_low) * (1 - exp(-|f|^2 / (2 cutoff^2)))
    n_params = 3
    EPS = 1e-3

    def init_bias(self):
        # starts with both gains at 1, so H is all ones
        return torch.tensor([
            raw_value_for_target(HOMO_INIT_CUTOFF, *HOMO_CUTOFF_RANGE),
            raw_value_for_target(HOMO_INIT_GAIN_LOW, *HOMO_GAIN_LOW_RANGE),
            raw_value_for_target(HOMO_INIT_GAIN_HIGH, *HOMO_GAIN_HIGH_RANGE),
        ])

    def get_settings(self, raw):
        batch_size = raw.shape[0]
        cutoff = squash_to_range(raw[:, 0], *HOMO_CUTOFF_RANGE).view(batch_size, 1, 1, 1)
        gain_low = squash_to_range(raw[:, 1], *HOMO_GAIN_LOW_RANGE).view(batch_size, 1, 1, 1)
        gain_high = squash_to_range(raw[:, 2], *HOMO_GAIN_HIGH_RANGE).view(batch_size, 1, 1, 1)
        return cutoff, gain_low, gain_high

    def make_frequency_filter(self, padded_height, padded_width, cutoff, gain_low, gain_high, device):
        freq_y = torch.fft.fftfreq(padded_height, device=device).view(padded_height, 1)
        freq_x = torch.fft.fftfreq(padded_width, device=device).view(1, padded_width)
        freq_squared = freq_x ** 2 + freq_y ** 2

        high_pass = 1 - torch.exp(-freq_squared / (2 * cutoff ** 2))
        return gain_low + (gain_high - gain_low) * high_pass

    def filter_log_luminance(self, log_lum, cutoff, gain_low, gain_high):
        height, width = log_lum.shape[2], log_lum.shape[3]

        # reflect padding so the fft does not wrap the edges around
        padded = F.pad(log_lum, [HOMO_PAD] * 4, mode="reflect")
        freq_filter = self.make_frequency_filter(padded.shape[2], padded.shape[3], cutoff, gain_low, gain_high, log_lum.device)

        filtered = torch.fft.ifft2(torch.fft.fft2(padded) * freq_filter).real
        return filtered[:, :, HOMO_PAD:HOMO_PAD + height, HOMO_PAD:HOMO_PAD + width]

    def forward(self, x, raw):
        cutoff, gain_low, gain_high = self.get_settings(raw)

        lum = luminance(x)
        filtered = self.filter_log_luminance(torch.log(lum + self.EPS), cutoff, gain_low, gain_high)

        # out = x * exp(s) / (Y + eps), the same ratio on r, g and b keeps the colours
        ratio = torch.exp(filtered) / (lum + self.EPS)
        return torch.clamp(x * ratio, 0, 1)


class HistEq(nn.Module):
    n_params = 0
    EPS = 1e-3

    def init_bias(self):
        return torch.zeros(0)

    def equalise_one_image(self, image):
        lum = luminance(image.unsqueeze(0))[0]
        lum_flat = lum.flatten()

        # new luminance = cdf of the old one
        histogram = torch.histc(lum_flat, bins=HIST_NUM_BINS, min=0, max=1)
        cdf = torch.cumsum(histogram, dim=0) / lum_flat.numel()

        bin_index = torch.clamp((lum_flat * (HIST_NUM_BINS - 1)).long(), 0, HIST_NUM_BINS - 1)
        new_lum = cdf[bin_index].view_as(lum)

        # out = x * Y_new / (Y + eps), equalising r, g and b separately would destroy the colour ratios
        return image * (new_lum / (lum + self.EPS))

    @torch.no_grad()
    def forward(self, x, raw=None):
        result = torch.stack([self.equalise_one_image(x[b]) for b in range(x.shape[0])], dim=0)
        return torch.clamp(result, 0, 1)


class AODFilter(nn.Module):
    # J = K(x) * I - K(x) + b, the dehazing formula folded into one expression (AOD-Net)
    # K = [(I - A) / T + (A - b)] / (I - 1), so K = 1 / T when A = b = 1
    n_params = 3 + AOD_CHANNELS

    def __init__(self, ch=AOD_CHANNELS):
        super().__init__()
        self.ch = ch
        self.log_k_max = math.log(AOD_K_MAX)
        self.conv1 = nn.Conv2d(3, ch, kernel_size=1)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(2 * ch, ch, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(2 * ch, ch, kernel_size=7, padding=3)
        self.conv5 = nn.Conv2d(4 * ch, 3, kernel_size=3, padding=1)

        # zero output layer, so K = 1 and the filter starts as the identity
        nn.init.zeros_(self.conv5.weight)
        nn.init.zeros_(self.conv5.bias)

    def init_bias(self):
        return torch.zeros(self.n_params)

    def forward(self, x, raw):
        """
        x = image (B, 3, H, W)
        raw = b (3 values) and a shift for the hidden layer (ch values), from the parameter maker
        """
        batch_size = x.shape[0]
        b = 1 + AOD_B_RANGE * torch.tanh(raw[:, :3]).view(batch_size, 3, 1, 1)
        shift = raw[:, 3:].view(batch_size, self.ch, 1, 1)

        # K is smooth like the fog, so it is estimated at half resolution
        h = F.avg_pool2d(x, 2)
        x1 = F.relu(self.conv1(h))
        x2 = F.relu(self.conv2(x1) + shift)
        x3 = F.relu(self.conv3(torch.cat([x1, x2], dim=1)))
        x4 = F.relu(self.conv4(torch.cat([x2, x3], dim=1)))
        k_raw = self.conv5(torch.cat([x1, x2, x3, x4], dim=1))

        # K between 1 / AOD_K_MAX and AOD_K_MAX, K = 1 when k_raw = 0
        k = torch.exp(self.log_k_max * torch.tanh(k_raw))
        k = F.interpolate(k, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.clamp(k * x - k + b, 0, 1)