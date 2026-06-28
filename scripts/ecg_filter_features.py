#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct, idct
from scipy.signal import butter, filtfilt, savgol_filter

try:
    from model_parameter_utils import count_trainable_parameters
except ImportError:
    from .model_parameter_utils import count_trainable_parameters

try:
    from released_dataset_io import EXACT_SCHEMA, LEGACY_SCHEMA, append_public_test_evaluation, detect_schema, load_legacy_test_arrays, load_role_noise, require_public_test_evaluation
except ImportError:
    from .released_dataset_io import EXACT_SCHEMA, LEGACY_SCHEMA, append_public_test_evaluation, detect_schema, load_legacy_test_arrays, load_role_noise, require_public_test_evaluation


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA was explicitly requested, but torch.cuda.is_available() is false")
    if name == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError(
            "MPS was explicitly requested, but torch.backends.mps.is_available() is false. "
            "Run outside the sandbox or use a PyTorch build/session with Apple Metal access."
        )
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def robust_scale(y: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    lo = np.percentile(np.abs(y), 5, axis=1, keepdims=True)
    hi = np.percentile(np.abs(y), 95, axis=1, keepdims=True)
    return np.maximum(hi - lo, eps)


def iir_batch(x: np.ndarray, fs: float = 360.0, hp: float = 0.67, order: int = 4) -> np.ndarray:
    b, a = butter(int(order), float(hp) / (float(fs) / 2.0), "highpass", analog=False)
    out = filtfilt(b, a, x, axis=1)
    b, a = butter(int(order), 150.0 / (float(fs) / 2.0), "lowpass", analog=False)
    return np.asarray(filtfilt(b, a, out, axis=1), dtype=np.float32)


def dct_shrink_batch(x: np.ndarray, fs: float = 360.0, low_hz: float = 0.5, high_hz: float = 45.0, threshold_scale: float = 1.5) -> np.ndarray:
    coeff = dct(x, type=2, norm="ortho", axis=1)
    n = x.shape[1]
    freqs = np.arange(n, dtype=np.float64) * float(fs) / (2.0 * float(n))
    passband = (freqs >= float(low_hz)) & (freqs <= float(high_hz))
    high = coeff[:, freqs > min(float(high_hz), float(fs) * 0.25)]
    sigma = np.median(np.abs(high), axis=1, keepdims=True) / 0.6745 if high.size else np.median(np.abs(coeff), axis=1, keepdims=True) / 0.6745
    thr = float(threshold_scale) * sigma
    shrunk = np.sign(coeff) * np.maximum(np.abs(coeff) - thr, 0.0)
    shrunk[:, ~passband] *= 0.2
    return np.asarray(idct(shrunk, type=2, norm="ortho", axis=1), dtype=np.float32)


def savgol_candidate(x: np.ndarray, window: int = 201, poly: int = 3) -> np.ndarray:
    baseline = savgol_filter(x, window_length=int(window), polyorder=int(poly), axis=1, mode="mirror")
    return np.asarray(x - baseline, dtype=np.float32)


def wavelet_candidate(x: np.ndarray) -> np.ndarray:
    try:
        import pywt
    except Exception:
        return savgol_candidate(x, window=151, poly=3)
    outs = []
    for row in x:
        coeffs = pywt.wavedec(row, "db4", level=4, mode="symmetric")
        detail = np.concatenate([c.ravel() for c in coeffs[1:]]) if len(coeffs) > 1 else row
        sigma = np.median(np.abs(detail)) / 0.6745 if detail.size else 0.0
        thr = 0.5 * sigma
        new_coeffs = [coeffs[0]]
        for c in coeffs[1:]:
            new_coeffs.append(pywt.threshold(c, thr, mode="soft"))
        rec = pywt.waverec(new_coeffs, "db4", mode="symmetric")[: row.shape[0]]
        outs.append(rec.astype(np.float32))
    return np.stack(outs, axis=0)


def local_rms(x: np.ndarray, window: int = 33) -> np.ndarray:
    pad = window // 2
    xp = np.pad(x**2, ((0, 0), (pad, pad)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    out = np.stack([np.convolve(row, kernel, mode="valid") for row in xp], axis=0)
    return np.sqrt(np.maximum(out, 0.0)).astype(np.float32)


def load_track_a_arrays(
    npz_path: str,
    noise_version: str,
    max_rows: int = 0,
    role: str = "train",
    allow_legacy_npz: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    schema = detect_schema(npz_path)
    if schema == EXACT_SCHEMA:
        data = np.load(npz_path, allow_pickle=True)
        versions = [int(x) for x in data["noise_versions"].tolist()]
        if noise_version == "both":
            loaded = [load_role_noise(npz_path, role=role, noise_version=nv) for nv in versions]
            clean = np.concatenate([np.asarray(item["clean"], dtype=np.float32) for item in loaded], axis=0)
            noisy = np.concatenate([np.asarray(item["noisy"], dtype=np.float32) for item in loaded], axis=0)
        else:
            loaded = load_role_noise(npz_path, role=role, noise_version=noise_version)
            clean = np.asarray(loaded["clean"], dtype=np.float32)
            noisy = np.asarray(loaded["noisy"], dtype=np.float32)
    elif schema == LEGACY_SCHEMA:
        if not bool(allow_legacy_npz):
            raise ValueError("Legacy clean/noisy NPZ requires --allow_legacy_npz; this CLI is DEBUG/OVERFIT ONLY and not frozen Track A training")
        print("DEBUG/OVERFIT CLI ONLY - legacy clean/noisy NPZ is not frozen Track A training", flush=True)
        data = np.load(npz_path, allow_pickle=True)
        versions = [int(x) for x in data["noise_versions"].tolist()]
        if noise_version == "both":
            loaded = [load_legacy_test_arrays(npz_path, noise_version=nv) for nv in versions]
            clean = np.concatenate([np.asarray(item["clean"], dtype=np.float32) for item in loaded], axis=0)
            noisy = np.concatenate([np.asarray(item["noisy"], dtype=np.float32) for item in loaded], axis=0)
        else:
            loaded = load_legacy_test_arrays(npz_path, noise_version=noise_version)
            clean = np.asarray(loaded["clean"], dtype=np.float32)
            noisy = np.asarray(loaded["noisy"], dtype=np.float32)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported schema {schema!r}")
    if max_rows > 0:
        clean = clean[: int(max_rows)]
        noisy = noisy[: int(max_rows)]
    return clean.astype(np.float32), noisy.astype(np.float32)


def build_feature_tensor(clean: np.ndarray, noisy: np.ndarray, fs: float) -> Dict[str, np.ndarray]:
    iir = iir_batch(noisy, fs=fs)
    fir_proxy = iir_batch(noisy, fs=fs, hp=0.5, order=6)
    dct_c = dct_shrink_batch(noisy, fs=fs)
    wav = wavelet_candidate(noisy)
    dy = np.zeros_like(noisy, dtype=np.float32)
    dy[:, 1:] = noisy[:, 1:] - noisy[:, :-1]
    rms = local_rms(noisy)
    pos = np.linspace(0.0, 1.0, noisy.shape[1], dtype=np.float32)[None, :].repeat(noisy.shape[0], axis=0)
    scale = robust_scale(noisy).astype(np.float32)
    channels = np.stack([noisy, iir, fir_proxy, dct_c, wav, noisy - iir, noisy - dct_c, dy, rms, pos * scale], axis=1)
    channels[:, :9, :] = channels[:, :9, :] / scale[:, None, :]
    channels[:, 9, :] = pos
    return {
        "features": channels.astype(np.float32),
        "clean_norm": (clean / scale).astype(np.float32),
        "iir_norm": (iir / scale).astype(np.float32),
        "noisy_norm": (noisy / scale).astype(np.float32),
        "scale": scale.astype(np.float32),
        "clean": clean.astype(np.float32),
        "noisy": noisy.astype(np.float32),
        "iir": iir.astype(np.float32),
    }


def dct_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=dtype)
    k = idx.view(-1, 1)
    mat = torch.cos(math.pi / float(n) * (idx.view(1, -1) + 0.5) * k)
    mat[0, :] *= math.sqrt(1.0 / float(n))
    if n > 1:
        mat[1:, :] *= math.sqrt(2.0 / float(n))
    return mat


class DSBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int) -> None:
        super().__init__()
        pad = (kernel // 2) * dilation
        self.norm = nn.GroupNorm(8, channels)
        self.dw = nn.Conv1d(channels, channels, kernel_size=kernel, padding=pad, dilation=dilation, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw2 = nn.Conv1d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(x))
        h = self.dw(h)
        h = F.silu(self.pw1(h))
        h = self.pw2(h)
        return x + h


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(int(preferred), int(channels)), 0, -1):
        if int(channels) % groups == 0:
            return groups
    return 1


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8, init_gate: float = 0.98) -> None:
        super().__init__()
        hidden = max(4, int(channels) // max(1, int(reduction)))
        self.fc1 = nn.Linear(int(channels), hidden)
        self.fc2 = nn.Linear(hidden, int(channels))
        self.last_gate: torch.Tensor | None = None
        nn.init.zeros_(self.fc2.weight)
        init_gate = min(max(float(init_gate), 1e-4), 1.0 - 1e-4)
        nn.init.constant_(self.fc2.bias, math.log(init_gate / (1.0 - init_gate)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.mean(x, dim=-1)
        gate = F.silu(self.fc1(gate))
        gate = torch.sigmoid(self.fc2(gate)).unsqueeze(-1)
        self.last_gate = gate.detach()
        return x * gate


class LANLMultibranchBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernels: Tuple[int, ...],
        dilation: int,
        residual_scale: float = 0.2,
        dropout: float = 0.0,
        use_se: bool = False,
        se_reduction: int = 8,
        se_init_gate: float = 0.98,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        branch_count = len(kernels) * 2
        branch_width = max(1, int(channels) // branch_count)
        self.pre_norm = nn.GroupNorm(_group_count(channels), channels)
        linear_branches: List[nn.Module] = []
        nonlinear_branches: List[nn.Module] = []
        for kernel in kernels:
            pad = (int(kernel) // 2) * int(dilation)
            linear_branches.append(nn.Conv1d(channels, branch_width, kernel_size=int(kernel), padding=pad, dilation=int(dilation)))
            nonlinear_branches.append(
                nn.Sequential(
                    nn.Conv1d(channels, branch_width, kernel_size=int(kernel), padding=pad, dilation=int(dilation)),
                    nn.SiLU(),
                )
            )
        self.linear_branches = nn.ModuleList(linear_branches)
        self.nonlinear_branches = nn.ModuleList(nonlinear_branches)
        merged = branch_width * branch_count
        self.post_norm = nn.GroupNorm(_group_count(merged), merged)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.proj = nn.Conv1d(merged, channels, kernel_size=1)
        self.se = SEBlock(channels, reduction=se_reduction, init_gate=se_init_gate) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_norm(x)
        parts = [branch(h) for branch in self.linear_branches]
        parts.extend(branch(h) for branch in self.nonlinear_branches)
        u = torch.cat(parts, dim=1)
        u = F.silu(self.post_norm(u))
        u = self.dropout(u)
        u = self.proj(u)
        u = self.se(u)
        return x + self.residual_scale * u


@dataclasses.dataclass
class PlanCV2Config:
    in_channels: int = 10
    width: int = 96
    time_blocks: int = 10
    freq_width: int = 64
    freq_blocks: int = 6
    fusion_blocks: int = 4
    correction_scale: float = 0.5
    use_se: bool = False
    se_reduction: int = 8
    se_init_gate: float = 0.98
    use_mb: bool = False
    mb_blocks: int = 2
    mb_position: str = "fusion_pre"
    mb_dropout: float = 0.0
    mb_residual_scale: float = 0.2
    mb_use_se: bool = False

    def to_mapping(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


class PlanCV2IIRResidual(nn.Module):
    def __init__(self, config: PlanCV2Config) -> None:
        super().__init__()
        self.config = config
        self.time_stem = nn.Sequential(
            nn.Conv1d(config.in_channels, config.width, kernel_size=9, padding=4),
            nn.GroupNorm(8, config.width),
            nn.SiLU(),
        )
        dilations = [1, 2, 4, 8, 16] * 2
        self.time_blocks = nn.ModuleList([DSBlock(config.width, kernel=15, dilation=dilations[i]) for i in range(config.time_blocks)])
        self.time_se = SEBlock(config.width, config.se_reduction, config.se_init_gate) if config.use_se else nn.Identity()
        self.time_head = nn.Conv1d(config.width, 1, kernel_size=9, padding=4)

        self.freq_stem = nn.Sequential(nn.Conv1d(5, config.freq_width, kernel_size=7, padding=3), nn.SiLU())
        self.freq_blocks = nn.ModuleList([DSBlock(config.freq_width, kernel=15, dilation=1) for _ in range(config.freq_blocks)])
        self.freq_se = SEBlock(config.freq_width, config.se_reduction, config.se_init_gate) if config.use_se else nn.Identity()
        self.freq_head = nn.Conv1d(config.freq_width, 1, kernel_size=7, padding=3)

        self.fusion_stem = nn.Conv1d(10, config.width, kernel_size=5, padding=2)
        mb_modules: List[nn.Module] = []
        if config.use_mb:
            if str(config.mb_position) != "fusion_pre":
                raise ValueError(f"Unsupported MB position {config.mb_position!r}; only 'fusion_pre' is implemented")
            block_specs = [
                ((3, 5, 9, 15), 1),
                ((5, 9, 15), 3),
            ]
            for i in range(int(config.mb_blocks)):
                kernels, dilation = block_specs[i % len(block_specs)]
                mb_modules.append(
                    LANLMultibranchBlock(
                        config.width,
                        kernels=kernels,
                        dilation=dilation,
                        residual_scale=float(config.mb_residual_scale),
                        dropout=float(config.mb_dropout),
                        use_se=bool(config.mb_use_se),
                        se_reduction=int(config.se_reduction),
                        se_init_gate=float(config.se_init_gate),
                    )
                )
        self.mb_blocks = nn.ModuleList(mb_modules)
        self.fusion_blocks = nn.ModuleList([DSBlock(config.width, kernel=9, dilation=[1, 2, 4, 8][i % 4]) for i in range(config.fusion_blocks)])
        self.fusion_se = SEBlock(config.width, config.se_reduction, config.se_init_gate) if config.use_se else nn.Identity()
        self.fusion_head = nn.Conv1d(config.width, 1, kernel_size=9, padding=4)
        self.register_buffer("basis", torch.empty(0), persistent=False)
        self.reset_to_iir()

    def reset_to_iir(self) -> None:
        nn.init.zeros_(self.time_head.weight)
        nn.init.zeros_(self.time_head.bias)
        nn.init.zeros_(self.freq_head.weight)
        nn.init.zeros_(self.freq_head.bias)
        nn.init.zeros_(self.fusion_head.weight)
        nn.init.zeros_(self.fusion_head.bias)

    def _basis(self, length: int, x: torch.Tensor) -> torch.Tensor:
        if self.basis.numel() == 0 or self.basis.shape[0] != length or self.basis.device != x.device or self.basis.dtype != x.dtype:
            self.basis = dct_matrix(length, device=x.device, dtype=x.dtype)
        return self.basis

    def forward(self, features: torch.Tensor, iir_norm: torch.Tensor, return_details: bool = False):
        y = features[:, 0:1, :]
        iir = features[:, 1:2, :]
        fir = features[:, 2:3, :]
        dct_c = features[:, 3:4, :]
        wav = features[:, 4:5, :]
        y_minus_iir = features[:, 5:6, :]
        rms = features[:, 8:9, :]
        pos = features[:, 9:10, :]

        h = self.time_stem(features)
        for block in self.time_blocks:
            h = block(h)
        h_pre_se = h
        h = self.time_se(h)
        h_post_se = h
        time_corr = self.time_head(h)

        basis = self._basis(features.shape[-1], features)
        coeff_inputs = torch.cat(
            [
                torch.matmul(y[:, 0, :], basis.t()).unsqueeze(1),
                torch.matmul(iir[:, 0, :], basis.t()).unsqueeze(1),
                torch.matmul(dct_c[:, 0, :], basis.t()).unsqueeze(1),
                torch.matmul(y_minus_iir[:, 0, :], basis.t()).unsqueeze(1),
                pos,
            ],
            dim=1,
        )
        fh = self.freq_stem(coeff_inputs)
        for block in self.freq_blocks:
            fh = block(fh)
        fh_pre_se = fh
        fh = self.freq_se(fh)
        fh_post_se = fh
        freq_coeff = self.freq_head(fh)
        freq_corr = torch.matmul(freq_coeff[:, 0, :], basis).unsqueeze(1)

        fusion_in = torch.cat([y, iir, fir, dct_c, wav, time_corr, freq_corr, y_minus_iir, rms, pos], dim=1)
        z = self.fusion_stem(fusion_in)
        z_after_stem = z
        mb_rms: Dict[str, torch.Tensor] = {}
        for mb_i, block in enumerate(self.mb_blocks):
            z_pre_mb = z
            z = block(z)
            if return_details:
                update = z - z_pre_mb
                mb_rms[f"mb_block_{mb_i}_pre_rms"] = torch.sqrt(torch.mean(z_pre_mb**2, dim=(1, 2)) + 1e-12)
                mb_rms[f"mb_block_{mb_i}_post_rms"] = torch.sqrt(torch.mean(z**2, dim=(1, 2)) + 1e-12)
                mb_rms[f"mb_block_{mb_i}_update_rms"] = torch.sqrt(torch.mean(update**2, dim=(1, 2)) + 1e-12)
        z_after_mb = z
        for block in self.fusion_blocks:
            z = block(z)
        z_pre_se = z
        z = self.fusion_se(z)
        z_post_se = z
        raw_delta = self.fusion_head(z)
        delta = float(self.config.correction_scale) * torch.tanh(raw_delta / max(float(self.config.correction_scale), 1e-6))
        out = iir_norm + delta
        if return_details:
            details = {"x_hat_norm": out, "delta_norm": delta, "raw_delta_norm": raw_delta, "time_corr": time_corr, "freq_corr": freq_corr}
            if self.config.use_mb:
                details["fusion_stem_rms"] = torch.sqrt(torch.mean(z_after_stem**2, dim=(1, 2)) + 1e-12)
                details["fusion_blocks_pre_rms"] = torch.sqrt(torch.mean(z_after_mb**2, dim=(1, 2)) + 1e-12)
                details.update(mb_rms)
            if self.config.use_se:
                for name, module in (("time", self.time_se), ("freq", self.freq_se), ("fusion", self.fusion_se)):
                    if isinstance(module, SEBlock) and module.last_gate is not None:
                        details[f"{name}_se_gate"] = module.last_gate
                details["time_se_pre_rms"] = torch.sqrt(torch.mean(h_pre_se**2, dim=(1, 2)) + 1e-12)
                details["time_se_post_rms"] = torch.sqrt(torch.mean(h_post_se**2, dim=(1, 2)) + 1e-12)
                details["freq_se_pre_rms"] = torch.sqrt(torch.mean(fh_pre_se**2, dim=(1, 2)) + 1e-12)
                details["freq_se_post_rms"] = torch.sqrt(torch.mean(fh_post_se**2, dim=(1, 2)) + 1e-12)
                details["fusion_se_pre_rms"] = torch.sqrt(torch.mean(z_pre_se**2, dim=(1, 2)) + 1e-12)
                details["fusion_se_post_rms"] = torch.sqrt(torch.mean(z_post_se**2, dim=(1, 2)) + 1e-12)
            return details
        return out


def deepfilter_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    err2 = (pred - target) ** 2
    return torch.mean(torch.sum(err2, dim=-1) + 50.0 * torch.amax(err2, dim=-1))


def training_loss(
    details: Dict[str, torch.Tensor],
    target: torch.Tensor,
    basis: torch.Tensor,
    dct_weight: float = 0.03,
    grad_weight: float = 0.02,
    residual_l2_weight: float = 0.001,
    delta_trust_weight: float = 0.0,
    delta_trust_rmax: float = 0.35,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred = details["x_hat_norm"]
    delta = details["delta_norm"]
    loss_df = deepfilter_loss(pred[:, 0, :], target[:, 0, :])
    pred_coeff = torch.matmul(pred[:, 0, :], basis.t())
    target_coeff = torch.matmul(target[:, 0, :], basis.t())
    loss_dct = F.mse_loss(pred_coeff, target_coeff)
    loss_deriv = F.l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])
    loss_delta = torch.mean(delta**2)
    if float(delta_trust_weight) > 0.0:
        iir = pred - delta
        denom = torch.clamp(torch.sum(iir[:, 0, :] ** 2, dim=1), min=1e-8)
        ratio2 = torch.clamp(torch.sum(delta[:, 0, :] ** 2, dim=1) / denom, min=0.0, max=1e8)
        loss_delta_trust = torch.mean(torch.clamp(ratio2 - float(delta_trust_rmax) ** 2, min=0.0) ** 2)
    else:
        loss_delta_trust = torch.zeros((), device=pred.device, dtype=pred.dtype)
    total = (
        loss_df
        + float(dct_weight) * loss_dct
        + float(grad_weight) * loss_deriv
        + float(residual_l2_weight) * loss_delta
        + float(delta_trust_weight) * loss_delta_trust
    )
    return total, {
        "df": float(loss_df.detach().cpu()),
        "dct": float(loss_dct.detach().cpu()),
        "derivative": float(loss_deriv.detach().cpu()),
        "delta_l2": float(loss_delta.detach().cpu()),
        "delta_trust": float(loss_delta_trust.detach().cpu()),
    }


def exact_metrics(clean: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    mean_clean = float(np.mean(clean))
    err = pred - clean
    prd = np.sqrt(np.sum(err**2, axis=1) / (np.sum((pred - mean_clean) ** 2, axis=1) + 1e-12)) * 100.0
    cos = np.sum(clean * pred, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(pred**2, axis=1)) + 1e-12)
    ssd = np.sum(err**2, axis=1)
    return {"prd": float(np.mean(prd)), "cosine": float(np.mean(cos)), "ssd": float(np.mean(ssd))}


def run_training(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(int(args.seed))
    device = pick_device(args.device)
    if args.role == "test":
        require_public_test_evaluation(split="test", ack=bool(args.ack_public_test_evaluation), evaluation_log=str(args.evaluation_log))
    clean, noisy = load_track_a_arrays(
        args.npz,
        noise_version=args.noise_version,
        max_rows=int(args.subset),
        role=str(args.role),
        allow_legacy_npz=bool(args.allow_legacy_npz),
    )
    data = build_feature_tensor(clean, noisy, fs=float(args.fs))
    features = torch.tensor(data["features"], dtype=torch.float32, device=device)
    target = torch.tensor(data["clean_norm"], dtype=torch.float32, device=device)[:, None, :]
    iir_norm = torch.tensor(data["iir_norm"], dtype=torch.float32, device=device)[:, None, :]
    scale = torch.tensor(data["scale"], dtype=torch.float32, device=device)[:, None, :]

    cfg = PlanCV2Config(
        width=int(args.width),
        time_blocks=int(args.time_blocks),
        freq_width=int(args.freq_width),
        freq_blocks=int(args.freq_blocks),
        fusion_blocks=int(args.fusion_blocks),
        correction_scale=float(args.correction_scale),
        use_se=bool(args.use_se),
        se_reduction=int(args.se_reduction),
        se_init_gate=float(args.se_init_gate),
        use_mb=bool(args.use_mb),
        mb_blocks=int(args.mb_blocks),
        mb_position=str(args.mb_position),
        mb_dropout=float(args.mb_dropout),
        mb_residual_scale=float(args.mb_residual_scale),
        mb_use_se=bool(args.mb_use_se),
    )
    model = PlanCV2IIRResidual(cfg).to(device)
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state)
    params = count_trainable_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    basis = dct_matrix(features.shape[-1], device=device, dtype=torch.float32)
    history: List[Dict[str, float]] = []
    best_entry: Dict[str, float] | None = None
    best_state: Dict[str, torch.Tensor] | None = None
    n = features.shape[0]

    def evaluate(step: int, loss_value: float = 0.0, parts: Dict[str, float] | None = None) -> Dict[str, float]:
        with torch.no_grad():
            out_norm = []
            for start in range(0, n, int(args.eval_batch_size)):
                out_norm.append(model(features[start : start + int(args.eval_batch_size)], iir_norm[start : start + int(args.eval_batch_size)]).detach().cpu())
            out_norm_np = torch.cat(out_norm, dim=0).numpy()[:, 0, :]
            pred = out_norm_np * data["scale"]
            metrics = exact_metrics(data["clean"], pred)
            iir_metrics = exact_metrics(data["clean"], data["iir"])
            max_abs_from_iir = float(np.max(np.abs(pred - data["iir"])))
        return {
            "step": float(step),
            "loss": float(loss_value),
            **(parts or {}),
            **{f"model_{k}": v for k, v in metrics.items()},
            **{f"iir_{k}": v for k, v in iir_metrics.items()},
            "max_abs_model_minus_iir": max_abs_from_iir,
        }

    entry0 = evaluate(step=0)
    history.append(entry0)
    best_entry = entry0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    print(json.dumps(entry0))
    for step in range(1, int(args.steps) + 1):
        idx = torch.randint(0, n, (min(int(args.batch_size), n),), device=device)
        opt.zero_grad(set_to_none=True)
        details = model(features[idx], iir_norm[idx], return_details=True)
        loss, parts = training_loss(
            details,
            target[idx],
            basis=basis,
            dct_weight=float(args.dct_weight),
            grad_weight=float(args.grad_weight),
            residual_l2_weight=float(args.residual_l2_weight),
            delta_trust_weight=float(args.delta_trust_weight),
            delta_trust_rmax=float(args.delta_trust_rmax),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        opt.step()
        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            entry = evaluate(step=step, loss_value=float(loss.detach().cpu()), parts=parts)
            history.append(entry)
            if best_entry is None or entry["model_prd"] < best_entry["model_prd"]:
                best_entry = entry
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            print(json.dumps(entry))

    result = {
        "config": cfg.to_mapping(),
        "params": params,
        "device": str(device),
        "npz": args.npz,
        "role": str(args.role),
        "allow_legacy_npz": bool(args.allow_legacy_npz),
        "noise_version": args.noise_version,
        "subset": int(args.subset),
        "history": history,
        "best": best_entry,
    }
    if args.out_checkpoint:
        ckpt = {"model": best_state if best_state is not None else model.state_dict(), "last_model": model.state_dict(), "config": cfg.to_mapping(), "params": params, "result": result}
        Path(args.out_checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, args.out_checkpoint)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n")
    if args.role == "test":
        append_public_test_evaluation(
            str(args.evaluation_log),
            script=Path(__file__).name,
            npz=args.npz,
            role=args.role,
            noise_versions=[args.noise_version],
            methods=["PlanCV2IIRResidual_debug_cli"],
            checkpoint=args.init_checkpoint,
            reason=args.evaluation_reason,
            metrics_summary=best_entry or {},
        )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Plan C v2 IIR-initialized residual denoiser.")
    p.add_argument("--npz", required=True)
    p.add_argument("--role", default="train", choices=["train", "test"])
    p.add_argument("--allow_legacy_npz", action="store_true", help="Allow legacy clean/noisy NPZ for debug/overfit only.")
    p.add_argument("--noise_version", default="1", choices=["1", "2", "both"])
    p.add_argument("--fs", type=float, default=360.0)
    p.add_argument("--subset", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="auto")
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--time_blocks", type=int, default=10)
    p.add_argument("--freq_width", type=int, default=64)
    p.add_argument("--freq_blocks", type=int, default=6)
    p.add_argument("--fusion_blocks", type=int, default=4)
    p.add_argument("--correction_scale", type=float, default=0.5)
    p.add_argument("--dct_weight", type=float, default=0.03)
    p.add_argument("--grad_weight", type=float, default=0.02)
    p.add_argument("--residual_l2_weight", type=float, default=0.001)
    p.add_argument("--delta_trust_weight", type=float, default=0.0)
    p.add_argument("--delta_trust_rmax", type=float, default=0.35)
    p.add_argument("--use_se", action="store_true")
    p.add_argument("--se_reduction", type=int, default=8)
    p.add_argument("--se_init_gate", type=float, default=0.98)
    p.add_argument("--use_mb", action="store_true")
    p.add_argument("--mb_blocks", type=int, default=2)
    p.add_argument("--mb_position", default="fusion_pre")
    p.add_argument("--mb_dropout", type=float, default=0.0)
    p.add_argument("--mb_residual_scale", type=float, default=0.2)
    p.add_argument("--mb_use_se", action="store_true")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--out_checkpoint", default="")
    p.add_argument("--init_checkpoint", default="")
    p.add_argument("--out_json", default="")
    p.add_argument("--ack_public_test_evaluation", action="store_true")
    p.add_argument("--evaluation_log", default="")
    p.add_argument("--evaluation_reason", default="")
    args = p.parse_args()
    result = run_training(args)
    print(json.dumps({"params": result["params"], "last": result["history"][-1] if result["history"] else {}}, indent=2))


if __name__ == "__main__":
    main()
