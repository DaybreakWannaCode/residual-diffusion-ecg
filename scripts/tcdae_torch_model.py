#!/usr/bin/env python3
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KS = 13


def _bn(channels: int) -> nn.BatchNorm1d:
    return nn.BatchNorm1d(channels, eps=1e-3)


class KerasConvT1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int):
        super().__init__()
        self.ct = nn.ConvTranspose1d(in_ch, out_ch, k, stride=stride, padding=0)
        self.crop = (k - stride) // 2
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        return self.ct(x)[..., self.crop : self.crop + L * self.stride]


def _same_pad_stride2(x: torch.Tensor, k: int) -> torch.Tensor:
    L = x.shape[-1]
    out = (L + 1) // 2
    pad_total = max((out - 1) * 2 + k - L, 0)
    return F.pad(x, (pad_total // 2, pad_total - pad_total // 2))


class AddGatedNoise(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return x * (1.0 + (torch.rand_like(x) * 2.0 - 1.0))
        return x


class GatedDownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, value_elu: bool):
        super().__init__()
        self.gate = nn.Conv1d(in_ch, out_ch, KS, stride=2)
        self.noise = AddGatedNoise()
        self.value = nn.Conv1d(in_ch, out_ch, KS, stride=2)
        self.value_elu = value_elu
        self.bn = _bn(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = _same_pad_stride2(x, KS)
        g = torch.sigmoid(self.noise(self.gate(xp)))
        v = self.value(xp)
        if self.value_elu:
            v = F.elu(v)
        return self.bn(g * v)


class KerasMHA(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, key_dim: int):
        super().__init__()
        self.h, self.d = num_heads, key_dim
        self.q = nn.Linear(embed_dim, num_heads * key_dim)
        self.k = nn.Linear(embed_dim, num_heads * key_dim)
        self.v = nn.Linear(embed_dim, num_heads * key_dim)
        self.o = nn.Linear(num_heads * key_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        def split(t):
            return t.view(B, L, self.h, self.d).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.d), dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, L, self.h * self.d)
        return self.o(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, key_dim: int, ff_dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = KerasMHA(dim, num_heads, key_dim)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ff1 = nn.Linear(dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x + self.attn(self.ln1(x))
        h = self.ff2(F.relu(self.ff1(self.ln2(res))))
        return h + res


def _sinusoidal_pe(length: int, channels: int, ref_channels: int, device) -> torch.Tensor:
    c = int(math.ceil(ref_channels / 2) * 2)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, c, 2, dtype=torch.float32, device=device) / c))
    pos = torch.arange(length, dtype=torch.float32, device=device)
    sin_inp = torch.einsum("i,j->ij", pos, inv_freq)
    emb = torch.stack((sin_inp.sin(), sin_inp.cos()), dim=-1).reshape(length, -1)
    return emb[:, :channels]


class TCDAE(nn.Module):
    def __init__(self, signal_size: int = 512, head_size: int = 64, num_heads: int = 8,
                 ff_dim: int = 64, num_transformer_blocks: int = 6):
        super().__init__()
        self.enc0 = GatedDownBlock(1, 16, value_elu=False)
        self.enc1 = GatedDownBlock(16, 32, value_elu=False)
        self.enc2 = GatedDownBlock(32, 64, value_elu=True)
        self.signal_size = signal_size
        self.tblocks = nn.ModuleList([TransformerBlock(64, num_heads, head_size, ff_dim) for _ in range(num_transformer_blocks)])
        self.dec0 = KerasConvT1d(64, 64, KS, 1)
        self.dec1 = KerasConvT1d(64, 32, KS, 2)
        self.dec2 = KerasConvT1d(32, 16, KS, 2)
        self.out = KerasConvT1d(16, 1, KS, 2)
        self.bn0 = _bn(64)
        self.bn1 = _bn(32)
        self.bn2 = _bn(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xmul0 = self.enc0(x)
        xmul1 = self.enc1(xmul0)
        xmul2 = self.enc2(xmul1)
        h = xmul2.transpose(1, 2)
        h = h + _sinusoidal_pe(h.shape[1], h.shape[2], self.signal_size, h.device)[None]
        for blk in self.tblocks:
            h = blk(h)
        h = h.transpose(1, 2)
        d0 = self.bn0(F.elu(self.dec0(h)) + xmul2)
        d1 = self.bn1(F.elu(self.dec1(d0)) + xmul1)
        d2 = self.bn2(F.elu(self.dec2(d1)) + xmul0)
        return self.out(d2)


if __name__ == "__main__":
    m = TCDAE()
    x = torch.zeros(4, 1, 512)
    y = m(x)
    print("TCDAE params:", f"{sum(p.numel() for p in m.parameters()):,}", "out:", tuple(y.shape))
