#!/usr/bin/env python3
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        y = self.ct(x)
        return y[..., self.crop : self.crop + L * self.stride]


class _MultiBranchConv(nn.Module):
    def __init__(self, in_ch: int, per_branch: int, linear_kernels: List[int], relu_kernels: List[int], dilation: int = 1):
        super().__init__()
        self.linear_branches = nn.ModuleList(
            [nn.Conv1d(in_ch, per_branch, k, padding="same", dilation=dilation) for k in linear_kernels]
        )
        self.relu_branches = nn.ModuleList(
            [nn.Conv1d(in_ch, per_branch, k, padding="same", dilation=dilation) for k in relu_kernels]
        )
        self.out_channels = per_branch * (len(linear_kernels) + len(relu_kernels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [branch(x) for branch in self.linear_branches]
        outs += [F.relu(branch(x)) for branch in self.relu_branches]
        return torch.cat(outs, dim=1)


def _lanl_module(in_ch: int, layers: int) -> _MultiBranchConv:
    per = int(layers / 8)
    return _MultiBranchConv(in_ch, per, [3, 5, 9, 15], [3, 5, 9, 15], dilation=1)


def _lanl_dilated_module(in_ch: int, layers: int) -> _MultiBranchConv:
    per = int(layers / 6)
    return _MultiBranchConv(in_ch, per, [5, 9, 15], [5, 9, 15], dilation=3)


class DeepFilterLANLD(nn.Module):
    def __init__(self, dropout: float = 0.4):
        super().__init__()
        widths = [64, 64, 32, 32, 16, 16]
        builders = [_lanl_module, _lanl_dilated_module, _lanl_module, _lanl_dilated_module, _lanl_module, _lanl_dilated_module]
        blocks: List[nn.Module] = []
        ch = 1
        for build, w in zip(builders, widths):
            mod = build(ch, w)
            blocks.append(mod)
            blocks.append(nn.Dropout(dropout))
            blocks.append(_bn(mod.out_channels))
            ch = mod.out_channels
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv1d(ch, 1, kernel_size=9, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class FCN_DAE(nn.Module):
    def __init__(self):
        super().__init__()

        def enc_down(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 16, stride=2, padding=7), nn.ELU(), _bn(o))

        def dec_t(i, o, stride):
            return nn.Sequential(KerasConvT1d(i, o, 16, stride), nn.ELU(), _bn(o))

        self.enc = nn.Sequential(
            enc_down(1, 40),
            enc_down(40, 20),
            enc_down(20, 20),
            enc_down(20, 20),
            enc_down(20, 40),
            nn.Sequential(nn.Conv1d(40, 1, 16, stride=1, padding="same"), nn.ELU(), _bn(1)),
        )
        self.dec = nn.Sequential(
            dec_t(1, 1, 1),
            dec_t(1, 40, 2),
            dec_t(40, 20, 2),
            dec_t(20, 20, 2),
            dec_t(20, 20, 2),
            dec_t(20, 40, 2),
        )
        self.out = KerasConvT1d(40, 1, 16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.dec(self.enc(x)))


class DRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.transpose(1, 2)
        h, _ = self.lstm(seq)
        y = self.mlp(h)
        return y.transpose(1, 2)


def _tcdae():
    try:
        from tcdae_torch_model import TCDAE
    except ImportError:
        from .tcdae_torch_model import TCDAE
    return TCDAE()


MODELS = {"deepfilter": DeepFilterLANLD, "fcn_dae": FCN_DAE, "drnn": DRNN, "tcdae": _tcdae}


def build_model(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown DeepFilter-zoo model {name!r}; choices: {sorted(MODELS)}")
    return MODELS[name]()


if __name__ == "__main__":
    for name in MODELS:
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        x = torch.zeros(4, 1, 512)
        y = m(x)
        print(f"{name:11s} params={n:,} out={tuple(y.shape)}")
