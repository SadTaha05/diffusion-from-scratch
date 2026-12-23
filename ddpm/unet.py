"""The denoising network: a small U-Net that knows the time step and the class."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def time_features(t, dim):
    """Sines and cosines of t at many frequencies, as in the Transformer paper."""
    freqs = torch.exp(-math.log(10_000) * torch.arange(dim // 2) / (dim // 2))
    angles = t.float()[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    """Two convolutions with a skip connection. The condition shifts the features."""

    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.condition = nn.Linear(cond_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)       # each block starts as (almost) the identity
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.condition(cond)[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class Attention(nn.Module):
    """Every position looks at every other one. Used at 7x7, where this is cheap."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        n, c, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(n, 3, self.heads, c // self.heads, height * width)
        q, k, v = qkv.transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(h.transpose(-1, -2).reshape(n, c, height, width))


class UNet(nn.Module):
    """28x28 -> 14x14 -> 7x7 -> 14x14 -> 28x28, with skip connections across."""

    def __init__(self, width=32, num_classes=10):
        super().__init__()
        self.no_label = num_classes             # one extra "class" that means "no label"
        self.width = width
        w1, w2, w3 = width, width * 2, width * 2
        cond = width * 4
        self.time_mlp = nn.Sequential(nn.Linear(width, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.label_embedding = nn.Embedding(num_classes + 1, cond)

        self.stem = nn.Conv2d(1, w1, 3, padding=1)
        self.down1 = ResBlock(w1, w1, cond)
        self.shrink1 = nn.Conv2d(w1, w1, 3, stride=2, padding=1)
        self.down2 = ResBlock(w1, w2, cond)
        self.shrink2 = nn.Conv2d(w2, w2, 3, stride=2, padding=1)
        self.middle1 = ResBlock(w2, w3, cond)
        self.attention = Attention(w3)
        self.middle2 = ResBlock(w3, w3, cond)
        self.up2 = ResBlock(w3 + w2, w2, cond)
        self.up1 = ResBlock(w2 + w1, w1, cond)
        self.out_norm, self.out = nn.GroupNorm(8, w1), nn.Conv2d(w1, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, labels):
        cond = F.silu(self.time_mlp(time_features(t, self.width)) + self.label_embedding(labels))
        h1 = self.down1(self.stem(x), cond)                              # 28x28
        h2 = self.down2(self.shrink1(h1), cond)                          # 14x14
        h = self.middle1(self.shrink2(h2), cond)                         # 7x7
        h = self.middle2(self.attention(h), cond)
        h = self.up2(torch.cat([F.interpolate(h, scale_factor=2), h2], 1), cond)
        h = self.up1(torch.cat([F.interpolate(h, scale_factor=2), h1], 1), cond)
        return self.out(F.silu(self.out_norm(h)))
