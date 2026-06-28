#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

_DEFAULT_CPU_THREADS = str(min(10, os.cpu_count() or 1))
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("NUMEXPR_NUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from deepfilter_dataset_io import (
        DEFAULT_NPZ,
        evaluation_exact_npz,
        file_sha256,
        load_record_list,
        load_role_arrays,
        save_validation_records,
        subset_indices,
        train_val_indices,
    )
    from model_parameter_utils import count_trainable_parameters
    from ecg_filter_features import dct_shrink_batch, iir_batch, local_rms, pick_device, robust_scale, savgol_candidate, wavelet_candidate
except ImportError:
    from .deepfilter_dataset_io import (
        DEFAULT_NPZ,
        evaluation_exact_npz,
        file_sha256,
        load_record_list,
        load_role_arrays,
        save_validation_records,
        subset_indices,
        train_val_indices,
    )
    from .model_parameter_utils import count_trainable_parameters
    from .ecg_filter_features import dct_shrink_batch, iir_batch, local_rms, pick_device, robust_scale, savgol_candidate, wavelet_candidate


CANDIDATE_NAMES = ("identity", "iir", "fir_proxy", "dct_shrink", "wavelet", "savgol")
ANCHOR_MODES = ("iir", "train_convex", "oracle_candidate_diagnostic", "identity")
ANCHOR_MODE_ALIASES = {
    "best_train_convex": "train_convex",
    "oracle_train_candidate_selection": "oracle_candidate_diagnostic",
}
TARGET_MODES = ("anchor_residual", "noise_component", "anchored_noise_delta", "lowrank_baseline", "lowrank_coeff", "split_baseline_local")
TARGET_MODE_ALIASES = {
    "residual": "anchor_residual",
    "clean_residual": "anchor_residual",
}


def log(msg: str) -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} [card-diff] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(int(preferred), int(channels)), 0, -1):
        if int(channels) % groups == 0:
            return groups
    return 1


def build_candidates(noisy: np.ndarray, fs: float = 360.0) -> Dict[str, np.ndarray]:
    noisy = np.asarray(noisy, dtype=np.float32)
    candidates: Dict[str, np.ndarray] = {
        "identity": noisy.copy(),
        "iir": iir_batch(noisy, fs=float(fs)),
        # This matches the existing Plan C "FIR-compatible" proxy: a stricter zero-phase
        # filter path that is vectorized enough for training-scale use.
        "fir_proxy": iir_batch(noisy, fs=float(fs), hp=0.5, order=6),
        "dct_shrink": dct_shrink_batch(noisy, fs=float(fs)),
        "wavelet": wavelet_candidate(noisy),
        "savgol": savgol_candidate(noisy),
    }
    for key, value in list(candidates.items()):
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape != noisy.shape or not np.all(np.isfinite(arr)):
            log(f"candidate {key} was invalid; replacing with identity")
            candidates[key] = noisy.copy()
        else:
            candidates[key] = arr
    return candidates


def simplex_projection(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("Cannot project empty vector onto simplex")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        out = np.zeros_like(v)
        out[int(np.argmax(v))] = 1.0
        return out
    rho = np.flatnonzero(cond)[-1]
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def fit_anchor_weights(clean: np.ndarray, candidates: Dict[str, np.ndarray], names: Sequence[str]) -> Dict[str, float]:
    clean64 = np.asarray(clean, dtype=np.float64)
    mats = [np.asarray(candidates[name], dtype=np.float64) for name in names]
    k = len(mats)
    gram = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros(k, dtype=np.float64)
    for i, ci in enumerate(mats):
        rhs[i] = float(np.sum(ci * clean64))
        for j in range(i, k):
            value = float(np.sum(ci * mats[j]))
            gram[i, j] = value
            gram[j, i] = value
    try:
        raw = np.linalg.solve(gram + 1e-8 * np.eye(k), rhs)
    except np.linalg.LinAlgError:
        raw = np.linalg.lstsq(gram + 1e-6 * np.eye(k), rhs, rcond=None)[0]
    weights = simplex_projection(raw)
    if not np.all(np.isfinite(weights)) or float(weights.sum()) <= 0.0:
        weights = np.zeros(k, dtype=np.float64)
        weights[list(names).index("iir") if "iir" in names else 0] = 1.0
    weights = weights / float(weights.sum())
    # The simplex-projected least-squares solution can be numerically legal but
    # worse than a single deterministic candidate when candidates are strongly
    # correlated. Keep the learned convex anchor only if it beats every one-hot
    # candidate on the training rows used to fit it; never let the anchor drift
    # below the best available deterministic starting point.
    projected = sum(float(w) * mats[i] for i, w in enumerate(weights))
    best_weights = weights
    best_mse = float(np.mean((projected - clean64) ** 2))
    for i in range(k):
        mse_i = float(np.mean((mats[i] - clean64) ** 2))
        if mse_i < best_mse:
            one_hot = np.zeros(k, dtype=np.float64)
            one_hot[i] = 1.0
            best_weights = one_hot
            best_mse = mse_i
    weights = best_weights
    return {str(name): float(w) for name, w in zip(names, weights)}


def anchor_from_weights(candidates: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    anchor = None
    for name, weight in weights.items():
        if abs(float(weight)) < 1e-12:
            continue
        arr = np.asarray(candidates[name], dtype=np.float32)
        anchor = float(weight) * arr if anchor is None else anchor + float(weight) * arr
    if anchor is None:
        anchor = np.asarray(candidates["iir"], dtype=np.float32).copy()
    return np.asarray(anchor, dtype=np.float32)


def one_hot_anchor_weights(name: str, names: Sequence[str] = CANDIDATE_NAMES) -> Dict[str, float]:
    name = str(name)
    if name not in set(str(x) for x in names):
        raise ValueError(f"Unknown anchor candidate {name!r}; choices are {list(names)}")
    return {str(candidate): float(str(candidate) == name) for candidate in names}


def canonical_anchor_mode(anchor_mode: str) -> str:
    mode = str(anchor_mode)
    return str(ANCHOR_MODE_ALIASES.get(mode, mode))


def canonical_target_mode(target_mode: str) -> str:
    mode = str(target_mode or "anchor_residual")
    return str(TARGET_MODE_ALIASES.get(mode, mode))


def dct_lowrank_projection(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    k = int(k)
    if k <= 0 or k >= x.shape[1]:
        return x.copy()
    from scipy.fft import dct as scipy_dct
    from scipy.fft import idct as scipy_idct

    coeff = scipy_dct(x, type=2, norm="ortho", axis=1)
    coeff[:, k:] = 0.0
    return scipy_idct(coeff, type=2, norm="ortho", axis=1).astype(np.float32)


def dct_coefficients(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    k = int(k)
    if k <= 0 or k > x.shape[1]:
        raise ValueError(f"DCT coefficient rank must be in [1, {x.shape[1]}], got {k}")
    from scipy.fft import dct as scipy_dct

    return scipy_dct(x, type=2, norm="ortho", axis=1)[:, :k].astype(np.float32)


def dct_basis_np(k: int, n: int = 512) -> np.ndarray:
    k = int(k)
    n = int(n)
    pos = np.arange(n, dtype=np.float32)
    basis = []
    for i in range(k):
        scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
        basis.append(scale * np.cos(math.pi * (pos + 0.5) * float(i) / float(n)))
    return np.stack(basis, axis=0).astype(np.float32)


def lowrank_from_coefficients(coeff: np.ndarray, n: int = 512) -> np.ndarray:
    coeff = np.asarray(coeff, dtype=np.float32)
    return np.matmul(coeff, dct_basis_np(coeff.shape[1], n=int(n))).astype(np.float32)


def fit_lowrank_coeff_normalizer(coeff: np.ndarray, mode: str = "standard") -> Tuple[np.ndarray, np.ndarray]:
    coeff = np.asarray(coeff, dtype=np.float32)
    mode = str(mode or "standard")
    if mode == "none":
        return np.zeros((coeff.shape[1],), dtype=np.float32), np.ones((coeff.shape[1],), dtype=np.float32)
    if mode != "standard":
        raise ValueError(f"Unsupported coeff_norm {mode!r}; choices are standard, none")
    mean = np.mean(coeff, axis=0).astype(np.float32)
    std = np.std(coeff, axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    return mean, std


def apply_lowrank_coeff_targets(
    arrays: Dict[str, np.ndarray],
    *,
    k: int,
    coeff_mean: np.ndarray,
    coeff_std: np.ndarray,
    coeff_norm: str,
) -> Dict[str, object]:
    k = int(k)
    if k <= 0:
        raise ValueError("--target_mode lowrank_coeff requires --target_lowrank_k/--lowrank_k > 0")
    scale = np.asarray(arrays["scale"], dtype=np.float32)
    full_baseline_norm = normalized(np.asarray(arrays["noisy"], dtype=np.float32) - np.asarray(arrays["clean"], dtype=np.float32), scale)
    coeff = dct_coefficients(full_baseline_norm, k)
    coeff_mean = np.asarray(coeff_mean, dtype=np.float32)
    coeff_std = np.asarray(coeff_std, dtype=np.float32)
    if coeff_mean.shape != (k,) or coeff_std.shape != (k,):
        raise ValueError(f"Coefficient normalizer shapes must be {(k,)}, got {coeff_mean.shape} and {coeff_std.shape}")
    coeff_target_norm = ((coeff - coeff_mean[None, :]) / np.maximum(coeff_std[None, :], 1e-6)).astype(np.float32)
    lowrank_target_norm = lowrank_from_coefficients(coeff, n=full_baseline_norm.shape[1])
    arrays["residual_norm"] = coeff_target_norm
    arrays["coeff_target_norm"] = coeff_target_norm
    arrays["coeff_target"] = coeff
    arrays["coeff_mean"] = coeff_mean
    arrays["coeff_std"] = coeff_std
    arrays["coeff_basis"] = dct_basis_np(k, n=full_baseline_norm.shape[1])
    arrays["lowrank_target_norm"] = lowrank_target_norm[:, None, :].astype(np.float32)
    arrays["target_meta"] = {
        **dict(arrays.get("target_meta", {})),
        "target_mode": "lowrank_coeff",
        "target_lowrank_k": int(k),
        "coeff_norm": str(coeff_norm),
        "coefficient_target_units": "DCT coefficients of (noisy-clean)/robust_scale(noisy)",
        "reconstruction": "noisy_minus_dct_coeff_baseline",
        "uses_clean_for_training_target": True,
        "uses_record_id": False,
        "uses_annotations": False,
    }
    return {
        "target_mode": "lowrank_coeff",
        "target_lowrank_k": int(k),
        "coeff_norm": str(coeff_norm),
        "coeff_mean": coeff_mean.astype(float).tolist(),
        "coeff_std": coeff_std.astype(float).tolist(),
        "coeff_target_shape": list(coeff.shape),
        "coeff_target_mean": float(np.mean(coeff)),
        "coeff_target_std": float(np.std(coeff)),
        "coeff_target_norm_mean": float(np.mean(coeff_target_norm)),
        "coeff_target_norm_std": float(np.std(coeff_target_norm)),
    }


def apply_split_baseline_local_targets(
    arrays: Dict[str, np.ndarray],
    *,
    k: int,
    coeff_mean: np.ndarray,
    coeff_std: np.ndarray,
    coeff_norm: str,
) -> Dict[str, object]:
    k = int(k)
    if k <= 0:
        raise ValueError("--target_mode split_baseline_local requires --target_lowrank_k/--lowrank_k > 0")
    scale = np.asarray(arrays["scale"], dtype=np.float32)
    full_baseline_norm = normalized(np.asarray(arrays["noisy"], dtype=np.float32) - np.asarray(arrays["clean"], dtype=np.float32), scale)
    coeff = dct_coefficients(full_baseline_norm, k)
    coeff_mean = np.asarray(coeff_mean, dtype=np.float32)
    coeff_std = np.asarray(coeff_std, dtype=np.float32)
    if coeff_mean.shape != (k,) or coeff_std.shape != (k,):
        raise ValueError(f"Coefficient normalizer shapes must be {(k,)}, got {coeff_mean.shape} and {coeff_std.shape}")
    coeff_target_norm = ((coeff - coeff_mean[None, :]) / np.maximum(coeff_std[None, :], 1e-6)).astype(np.float32)
    lowrank_target_norm = lowrank_from_coefficients(coeff, n=full_baseline_norm.shape[1])
    local_target_norm = (lowrank_target_norm - full_baseline_norm).astype(np.float32)
    arrays["residual_norm"] = local_target_norm
    arrays["coeff_target_norm"] = coeff_target_norm
    arrays["coeff_target"] = coeff
    arrays["coeff_mean"] = coeff_mean
    arrays["coeff_std"] = coeff_std
    arrays["coeff_basis"] = dct_basis_np(k, n=full_baseline_norm.shape[1])
    arrays["lowrank_target_norm"] = lowrank_target_norm[:, None, :].astype(np.float32)
    arrays["local_target_norm"] = local_target_norm[:, None, :].astype(np.float32)
    arrays["target_meta"] = {
        **dict(arrays.get("target_meta", {})),
        "target_mode": "split_baseline_local",
        "target_lowrank_k": int(k),
        "coeff_norm": str(coeff_norm),
        "coefficient_target_units": "DCT coefficients of (noisy-clean)/robust_scale(noisy)",
        "local_target_units": "clean_norm - (noisy_norm - lowrank_baseline_norm)",
        "reconstruction": "noisy_minus_dct_coeff_baseline_plus_local_residual",
        "local_branch_constraint": "supervised to high-pass local residual and penalized by local amplitude during training",
        "uses_clean_for_training_target": True,
        "uses_record_id": False,
        "uses_annotations": False,
    }
    local_abs = np.abs(local_target_norm)
    return {
        "target_mode": "split_baseline_local",
        "target_lowrank_k": int(k),
        "coeff_norm": str(coeff_norm),
        "coeff_mean": coeff_mean.astype(float).tolist(),
        "coeff_std": coeff_std.astype(float).tolist(),
        "coeff_target_shape": list(coeff.shape),
        "coeff_target_mean": float(np.mean(coeff)),
        "coeff_target_std": float(np.std(coeff)),
        "coeff_target_norm_mean": float(np.mean(coeff_target_norm)),
        "coeff_target_norm_std": float(np.std(coeff_target_norm)),
        "local_target_rms": float(np.sqrt(np.mean(local_target_norm**2))),
        "local_target_mean_abs": float(np.mean(local_abs)),
        "local_target_p95_abs": float(np.percentile(local_abs, 95.0)),
    }


def target_from_mode(
    clean: np.ndarray,
    noisy: np.ndarray,
    anchor: np.ndarray,
    iir: np.ndarray,
    *,
    target_mode: str,
    target_lowrank_k: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    mode = canonical_target_mode(target_mode)
    if mode not in TARGET_MODES:
        raise ValueError(f"Unsupported target_mode {mode!r}; choices are {TARGET_MODES}")
    clean = np.asarray(clean, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    anchor = np.asarray(anchor, dtype=np.float32)
    iir = np.asarray(iir, dtype=np.float32)
    if mode == "anchor_residual":
        target = clean - anchor
        reconstruction = "anchor_plus_target"
    elif mode == "noise_component":
        target = noisy - clean
        reconstruction = "noisy_minus_target"
    elif mode == "anchored_noise_delta":
        target = iir - clean
        reconstruction = "iir_minus_target"
    elif mode == "lowrank_baseline":
        full_noise = noisy - clean
        target = dct_lowrank_projection(full_noise, int(target_lowrank_k))
        reconstruction = "noisy_minus_target"
    elif mode == "lowrank_coeff":
        full_noise = noisy - clean
        target = dct_lowrank_projection(full_noise, int(target_lowrank_k))
        reconstruction = "noisy_minus_dct_coeff_baseline"
    elif mode == "split_baseline_local":
        full_noise = noisy - clean
        target = dct_lowrank_projection(full_noise, int(target_lowrank_k))
        reconstruction = "noisy_minus_dct_coeff_baseline_plus_local_residual"
    else:
        raise AssertionError(mode)
    meta = {
        "target_mode": mode,
        "target_lowrank_k": int(target_lowrank_k),
        "reconstruction": reconstruction,
        "uses_clean_for_training_target": True,
        "uses_record_id": False,
        "uses_annotations": False,
    }
    return np.asarray(target, dtype=np.float32), meta


def choose_oracle_candidate_anchor(
    clean: np.ndarray,
    candidates: Dict[str, np.ndarray],
    names: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, object]]:
    clean64 = np.asarray(clean, dtype=np.float64)
    losses = []
    for name in names:
        pred = np.asarray(candidates[str(name)], dtype=np.float64)
        losses.append(np.mean((pred - clean64) ** 2, axis=1))
    loss_mat = np.stack(losses, axis=1)
    choice = np.argmin(loss_mat, axis=1)
    anchor = np.empty_like(np.asarray(candidates[str(names[0])], dtype=np.float32))
    counts: Dict[str, int] = {}
    for i, name in enumerate(names):
        mask = choice == i
        counts[str(name)] = int(np.sum(mask))
        if np.any(mask):
            anchor[mask] = np.asarray(candidates[str(name)], dtype=np.float32)[mask]
    meta = {
        "oracle_candidate_counts": counts,
        "anchor_uses_clean_labels": True,
        "warning": "Diagnostic only: oracle_candidate_diagnostic uses clean labels and is not a valid final method.",
    }
    return anchor.astype(np.float32), meta


def make_anchor(
    clean: np.ndarray,
    candidates: Dict[str, np.ndarray],
    *,
    anchor_mode: str,
    anchor_weights: Dict[str, float] | None,
    candidate_names: Sequence[str] = CANDIDATE_NAMES,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, object]]:
    mode = str(anchor_mode)
    mode = canonical_anchor_mode(mode)
    if mode not in ANCHOR_MODES:
        raise ValueError(f"Unsupported anchor_mode {mode!r}; choices are {ANCHOR_MODES}")
    if mode == "iir":
        weights = one_hot_anchor_weights("iir", candidate_names)
        return anchor_from_weights(candidates, weights), weights, {"anchor_uses_clean_labels": False}
    if mode == "identity":
        # Ablation: no classical prior -- anchor is the noisy signal itself, so the
        # network must learn the full correction (residual = clean - noisy).
        weights = one_hot_anchor_weights("identity", candidate_names)
        return anchor_from_weights(candidates, weights), weights, {"anchor_uses_clean_labels": False}
    if mode == "train_convex":
        weights = anchor_weights if anchor_weights is not None else fit_anchor_weights(clean, candidates, candidate_names)
        return anchor_from_weights(candidates, weights), {str(k): float(v) for k, v in weights.items()}, {"anchor_uses_clean_labels": False}
    weights = one_hot_anchor_weights("iir", candidate_names)
    anchor, meta = choose_oracle_candidate_anchor(clean, candidates, candidate_names)
    return anchor, weights, meta


def normalized(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) / np.asarray(scale, dtype=np.float32)).astype(np.float32)


def normalized_with_center(x: np.ndarray, scale: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    if center is None:
        return normalized(x, scale)
    return ((np.asarray(x, dtype=np.float32) - np.asarray(center, dtype=np.float32)) / np.asarray(scale, dtype=np.float32)).astype(np.float32)


def array_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def noisy_feature_for_sampling(noisy: np.ndarray, feature: str, fs: float) -> np.ndarray:
    feature = str(feature or "").strip()
    noisy = np.asarray(noisy, dtype=np.float32)
    if not feature:
        raise ValueError("hard sampling feature is empty")
    if feature in {"derivative_energy", "second_derivative_energy"}:
        diff = np.diff(noisy, n=1 if feature == "derivative_energy" else 2, axis=1)
        return np.mean(diff**2, axis=1).astype(np.float64)
    if feature in {"low_frequency_dct_energy_ratio", "very_low_frequency_dct_energy_ratio", "mid_frequency_dct_energy_ratio", "spectral_slope_proxy", "baseline_drift_proxy"}:
        from scipy.fft import dct as scipy_dct

        coeff = scipy_dct(noisy, type=2, norm="ortho", axis=1)
        power = coeff**2
        total = np.sum(power[:, 1:], axis=1) + 1e-12
        if feature == "low_frequency_dct_energy_ratio":
            return (np.sum(power[:, 1:17], axis=1) / total).astype(np.float64)
        if feature == "very_low_frequency_dct_energy_ratio":
            return (np.sum(power[:, 1:5], axis=1) / total).astype(np.float64)
        if feature == "mid_frequency_dct_energy_ratio":
            return (np.sum(power[:, 17:65], axis=1) / total).astype(np.float64)
        if feature == "baseline_drift_proxy":
            return np.sqrt(np.sum(power[:, 1:5], axis=1) / float(noisy.shape[1])).astype(np.float64)
        bins = np.arange(1, min(129, noisy.shape[1]), dtype=np.float64)
        x = np.log(bins)
        x_centered = x - np.mean(x)
        y = np.log(power[:, 1 : 1 + bins.size] + 1e-12)
        y_centered = y - np.mean(y, axis=1, keepdims=True)
        return (np.sum(y_centered * x_centered[None, :], axis=1) / (np.sum(x_centered**2) + 1e-12)).astype(np.float64)
    if feature in {"iir_residual_rms", "candidate_iir_dct_rms", "candidate_disagreement_rms"}:
        iir = iir_batch(noisy, fs=float(fs))
        if feature == "iir_residual_rms":
            return np.sqrt(np.mean((noisy - iir) ** 2, axis=1)).astype(np.float64)
        dct_pred = dct_shrink_batch(noisy, fs=float(fs))
        if feature == "candidate_iir_dct_rms":
            return np.sqrt(np.mean((iir - dct_pred) ** 2, axis=1)).astype(np.float64)
        sav = savgol_candidate(noisy)
        wav = wavelet_candidate(noisy)
        candidates = np.stack([noisy, iir, dct_pred, sav, wav], axis=0)
        disagreement = np.std(candidates, axis=0)
        return np.sqrt(np.mean(disagreement**2, axis=1)).astype(np.float64)
    raise ValueError(f"Unsupported hard_sampling_feature {feature!r}")


def build_hard_sampling_weights(
    noisy: np.ndarray,
    *,
    feature: str,
    quantile: float,
    weight: float,
    tail: str,
    fs: float,
) -> Tuple[np.ndarray | None, Dict[str, object]]:
    if not str(feature or "").strip() or float(weight) <= 1.0:
        return None, {"enabled": False}
    values = noisy_feature_for_sampling(noisy, str(feature), fs=float(fs))
    q = min(0.999, max(0.501, float(quantile)))
    tail = str(tail or "high").lower()
    if tail not in {"high", "low"}:
        raise ValueError("--hard_sampling_tail must be high or low")
    threshold = float(np.quantile(values, q if tail == "high" else 1.0 - q))
    hard = values >= threshold if tail == "high" else values <= threshold
    weights = np.ones(values.shape[0], dtype=np.float32)
    weights[hard] = float(weight)
    return weights, {
        "enabled": True,
        "feature": str(feature),
        "quantile": float(q),
        "tail": tail,
        "weight": float(weight),
        "threshold": threshold,
        "hard_rows": int(hard.sum()),
        "hard_fraction": float(np.mean(hard)),
        "feature_mean": float(np.mean(values)),
        "feature_std": float(np.std(values)),
        "feature_p05": float(np.percentile(values, 5.0)),
        "feature_p50": float(np.percentile(values, 50.0)),
        "feature_p95": float(np.percentile(values, 95.0)),
        "uses_clean_signal": False,
        "uses_record_id": False,
    }


def build_card_arrays(
    clean: np.ndarray,
    noisy: np.ndarray,
    *,
    fs: float,
    anchor_weights: Dict[str, float] | None,
    candidate_names: Sequence[str] = CANDIDATE_NAMES,
    condition_mode: str = "full",
    anchor_mode: str = "iir",
    target_mode: str = "anchor_residual",
    target_lowrank_k: int = 0,
    input_norm: str = "scale_only",
) -> Dict[str, np.ndarray]:
    clean = np.asarray(clean, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    input_norm = str(input_norm or "scale_only")
    if input_norm not in {"scale_only", "robust_noisy"}:
        raise ValueError(f"Unsupported input_norm {input_norm!r}; choices are scale_only, robust_noisy")
    candidates = build_candidates(noisy, fs=float(fs))
    anchor, resolved_weights, anchor_meta = make_anchor(
        clean,
        candidates,
        anchor_mode=str(anchor_mode),
        anchor_weights=anchor_weights,
        candidate_names=candidate_names,
    )
    scale = robust_scale(noisy).astype(np.float32)
    center = (
        np.median(noisy, axis=1, keepdims=True).astype(np.float32)
        if input_norm == "robust_noisy"
        else np.zeros((noisy.shape[0], 1), dtype=np.float32)
    )

    def norm_abs(x: np.ndarray) -> np.ndarray:
        return normalized_with_center(x, scale, center)

    def norm_delta(x: np.ndarray) -> np.ndarray:
        return normalized(x, scale)

    dy = np.zeros_like(noisy, dtype=np.float32)
    dy[:, 1:] = noisy[:, 1:] - noisy[:, :-1]
    rms = local_rms(noisy).astype(np.float32)
    pos = np.linspace(0.0, 1.0, noisy.shape[1], dtype=np.float32)[None, :].repeat(noisy.shape[0], axis=0)

    if str(condition_mode) == "noisy_anchor":
        channels = [norm_abs(noisy), norm_abs(anchor)]
    elif str(condition_mode) == "full":
        channels = [norm_abs(noisy), norm_abs(anchor)]
        for name in candidate_names:
            channels.append(norm_abs(candidates[name]))
        channels.append(norm_delta(noisy - anchor))
        for name in candidate_names:
            if name != "identity":
                channels.append(norm_delta(candidates[name] - anchor))
        channels.extend([norm_delta(dy), norm_delta(rms), pos.astype(np.float32)])
    else:
        raise ValueError(f"Unsupported condition_mode {condition_mode!r}")
    condition = np.stack(channels, axis=1).astype(np.float32)
    canonical_mode = canonical_anchor_mode(str(anchor_mode))
    canonical_target = canonical_target_mode(str(target_mode))
    target, target_meta = target_from_mode(
        clean,
        noisy,
        anchor,
        candidates["iir"],
        target_mode=canonical_target,
        target_lowrank_k=int(target_lowrank_k),
    )
    return {
        "condition": condition,
        "residual_norm": norm_delta(target),
        "target_norm": norm_delta(target),
        "target": target,
        "clean_norm": norm_abs(clean),
        "noisy_norm": norm_abs(noisy),
        "anchor_norm": norm_abs(anchor),
        "scale": scale.astype(np.float32),
        "center": center.astype(np.float32),
        "clean": clean,
        "noisy": noisy,
        "anchor": anchor,
        "iir": np.asarray(candidates["iir"], dtype=np.float32),
        "candidates": {name: np.asarray(candidates[name], dtype=np.float32) for name in candidate_names},
        "candidate_names": np.asarray(list(candidate_names), dtype=object),
        "condition_mode": np.asarray(str(condition_mode), dtype=object),
        "anchor_mode": np.asarray(canonical_mode, dtype=object),
        "target_mode": np.asarray(canonical_target, dtype=object),
        "target_lowrank_k": np.asarray(int(target_lowrank_k), dtype=np.int64),
        "input_norm": np.asarray(input_norm, dtype=object),
        "normalization_meta": {
            "input_norm": input_norm,
            "scale_source": "robust_scale(noisy)",
            "center_source": "median(noisy)" if input_norm == "robust_noisy" else "zero",
            "uses_clean": False,
            "invertible_output_normalization": True,
        },
        "target_meta": target_meta,
        "anchor_weights": {str(k): float(v) for k, v in resolved_weights.items()},
        "anchor_meta": anchor_meta,
    }


def _attach_twinnoise_view(base: Dict[str, np.ndarray], suffix: str, arrays: Dict[str, np.ndarray]) -> None:
    center = np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float32)
    base[f"condition_{suffix}"] = np.asarray(arrays["condition"], dtype=np.float32)
    base[f"residual_norm_{suffix}"] = np.asarray(arrays["residual_norm"], dtype=np.float32)
    base[f"clean_norm_{suffix}"] = np.asarray(arrays["clean_norm"], dtype=np.float32)
    base[f"noisy_norm_{suffix}"] = np.asarray(arrays["noisy_norm"], dtype=np.float32)
    base[f"anchor_norm_{suffix}"] = np.asarray(arrays["anchor_norm"], dtype=np.float32)
    base[f"iir_norm_{suffix}"] = normalized_with_center(arrays["iir"], arrays["scale"], center)
    base[f"scale_{suffix}"] = np.asarray(arrays["scale"], dtype=np.float32)
    base[f"center_{suffix}"] = center


def _recordwise_remix_indices(
    *,
    target_records: np.ndarray,
    bank_records: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, object]]:
    target_records = np.asarray(target_records, dtype=object).astype(str)
    bank_records = np.asarray(bank_records, dtype=object).astype(str)
    all_bank = np.arange(bank_records.shape[0], dtype=np.int64)
    by_record: Dict[str, np.ndarray] = {
        record: np.flatnonzero(bank_records == record).astype(np.int64)
        for record in sorted(set(bank_records.tolist()))
    }
    chosen = np.empty((target_records.shape[0],), dtype=np.int64)
    same_record = 0
    for i, record in enumerate(target_records.tolist()):
        if bank_records.shape[0] <= 1:
            chosen[i] = 0
            same_record += 1
            continue
        # Try a few cheap draws before falling back to a filtered pool. This is
        # deterministic under rng and keeps the common case fast.
        picked = int(rng.integers(0, bank_records.shape[0]))
        for _ in range(12):
            if str(bank_records[picked]) != str(record):
                break
            picked = int(rng.integers(0, bank_records.shape[0]))
        if str(bank_records[picked]) == str(record):
            same_pool = by_record.get(str(record), np.asarray([], dtype=np.int64))
            if same_pool.size < all_bank.size:
                mask = np.ones((all_bank.shape[0],), dtype=bool)
                mask[same_pool] = False
                filtered = all_bank[mask]
                picked = int(filtered[int(rng.integers(0, filtered.shape[0]))])
        if str(bank_records[picked]) == str(record):
            same_record += 1
        chosen[i] = int(picked)
    return chosen, {
        "prefer_different_record": True,
        "same_record_remix_count": int(same_record),
        "same_record_remix_fraction": float(same_record / max(1, target_records.shape[0])),
        "remix_source_record_count": int(len(set(bank_records[chosen].tolist()))),
    }


def _normalization_evaluation(arrays: Dict[str, np.ndarray], records: np.ndarray) -> Dict[str, object]:
    scale = np.asarray(arrays["scale"], dtype=np.float64).reshape(-1)
    center = np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float64).reshape(-1)
    records = np.asarray(records, dtype=object).astype(str)
    per_record = []
    for record in sorted(set(records.tolist())):
        mask = records == record
        per_record.append(
            {
                "record": str(record),
                "rows": int(mask.sum()),
                "scale_median": float(np.median(scale[mask])),
                "scale_p05": float(np.percentile(scale[mask], 5.0)),
                "scale_p95": float(np.percentile(scale[mask], 95.0)),
                "center_median": float(np.median(center[mask])),
            }
        )
    recon = np.asarray(arrays["clean_norm"], dtype=np.float32) * np.asarray(arrays["scale"], dtype=np.float32) + np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float32)
    return {
        "input_norm": str(np.asarray(arrays.get("input_norm", "scale_only")).item() if isinstance(arrays.get("input_norm"), np.ndarray) else arrays.get("input_norm", "scale_only")),
        "scale_mean": float(np.mean(scale)),
        "scale_std": float(np.std(scale)),
        "scale_p05": float(np.percentile(scale, 5.0)),
        "scale_p50": float(np.percentile(scale, 50.0)),
        "scale_p95": float(np.percentile(scale, 95.0)),
        "center_mean": float(np.mean(center)),
        "center_std": float(np.std(center)),
        "output_inversion_max_abs_clean_error": float(np.max(np.abs(recon - np.asarray(arrays["clean"], dtype=np.float32)))),
        "uses_clean": False,
        "per_record": per_record,
    }


def per_sample_prd(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    clean = np.asarray(clean, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mean_clean = float(np.mean(clean))
    err = pred - clean
    return np.sqrt(np.sum(err**2, axis=1) / (np.sum((pred - mean_clean) ** 2, axis=1) + 1e-12)) * 100.0


def exact_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray | None = None) -> Dict[str, float]:
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - clean
    noisy_err = noisy - clean
    prd = per_sample_prd(clean, pred)
    cos = np.sum(clean * pred, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(pred**2, axis=1)) + 1e-12)
    ssd = np.sum(err**2, axis=1)
    mad = np.max(np.abs(err), axis=1)
    snr_in = 10.0 * np.log10((np.sum(clean**2, axis=1) + 1e-12) / (np.sum(noisy_err**2, axis=1) + 1e-12))
    snr_out = 10.0 * np.log10((np.sum(clean**2, axis=1) + 1e-12) / (np.sum(err**2, axis=1) + 1e-12))
    out = {
        "prd": float(np.mean(prd)),
        "cosine": float(np.mean(cos)),
        "ssd": float(np.mean(ssd)),
        "mad": float(np.mean(mad)),
        "mse": float(np.mean(err**2)),
        "snr_in": float(np.mean(snr_in)),
        "snr_out": float(np.mean(snr_out)),
        "snr_improvement": float(np.mean(snr_out - snr_in)),
        "noisy_prd": float(np.mean(per_sample_prd(clean, noisy))),
        "noisy_cosine": float(np.mean(np.sum(clean * noisy, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(noisy**2, axis=1)) + 1e-12))),
        "worse_mse_than_noisy_fraction": float(np.mean(np.mean(err**2, axis=1) > np.mean(noisy_err**2, axis=1))),
    }
    if iir is not None:
        iir = np.asarray(iir, dtype=np.float64)
        iir_err = iir - clean
        iir_prd = per_sample_prd(clean, iir)
        iir_cos = np.sum(clean * iir, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(iir**2, axis=1)) + 1e-12)
        out.update(
            {
                "iir_prd": float(np.mean(iir_prd)),
                "iir_cosine": float(np.mean(iir_cos)),
                "iir_ssd": float(np.mean(np.sum(iir_err**2, axis=1))),
                "worse_mse_than_iir_fraction": float(np.mean(np.mean(err**2, axis=1) > np.mean(iir_err**2, axis=1))),
                "worse_prd_than_iir_fraction": float(np.mean(prd > iir_prd)),
                "worse_cosine_than_iir_fraction": float(np.mean(cos < iir_cos)),
            }
        )
    return out


def residual_stats(clean: np.ndarray, anchor: np.ndarray, records: np.ndarray | None = None) -> Dict[str, object]:
    clean64 = np.asarray(clean, dtype=np.float64)
    anchor64 = np.asarray(anchor, dtype=np.float64)
    residual = clean64 - anchor64
    centered = clean64 - np.mean(clean64, axis=1, keepdims=True)
    prd_equiv = 100.0 * np.sqrt(
        np.sum(residual**2, axis=1) / (np.sum(centered**2, axis=1) + 1e-12)
    )
    abs_res = np.abs(residual)
    out: Dict[str, object] = {
        "mean": float(np.mean(residual)),
        "std": float(np.std(residual)),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "mean_abs": float(np.mean(np.abs(residual))),
        "median_abs": float(np.median(abs_res)),
        "p95_abs": float(np.percentile(abs_res, 95.0)),
        "max_abs": float(np.max(np.abs(residual))),
        "prd_equivalent_mean": float(np.mean(prd_equiv)),
        "prd_equivalent_median": float(np.median(prd_equiv)),
    }
    if records is not None:
        rec = np.asarray(records, dtype=object).astype(str)
        per_record = []
        for record in sorted(set(rec.tolist())):
            mask = rec == record
            rr = residual[mask]
            per_record.append(
                {
                    "record": str(record),
                    "rows": int(mask.sum()),
                    "rms": float(np.sqrt(np.mean(rr**2))),
                    "median_abs": float(np.median(np.abs(rr))),
                    "p95_abs": float(np.percentile(np.abs(rr), 95.0)),
                    "prd_equivalent_mean": float(np.mean(prd_equiv[mask])),
                }
            )
        out["per_record_rms"] = per_record
    return out


def validation_score(metrics: Dict[str, float]) -> float:
    return (
        float(metrics["prd"])
        + 150.0 * (1.0 - float(metrics["cosine"]))
        + 12.0 * float(metrics.get("worse_prd_than_iir_fraction", 0.0))
        + 12.0 * float(metrics.get("worse_cosine_than_iir_fraction", 0.0))
    )


def baseline_metrics_table(arrays: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    clean = np.asarray(arrays["clean"], dtype=np.float32)
    noisy = np.asarray(arrays["noisy"], dtype=np.float32)
    iir = np.asarray(arrays["iir"], dtype=np.float32)
    table: Dict[str, Dict[str, float]] = {
        "noisy": exact_metrics(clean, noisy, noisy, iir=iir),
        "anchor": exact_metrics(clean, noisy, arrays["anchor"], iir=iir),
    }
    candidates = arrays.get("candidates", {})
    if isinstance(candidates, dict):
        for name, pred in candidates.items():
            table[str(name)] = exact_metrics(clean, noisy, np.asarray(pred, dtype=np.float32), iir=iir)
    if "diagnostic_train_convex_anchor" in arrays:
        table["train_convex_anchor"] = exact_metrics(clean, noisy, np.asarray(arrays["diagnostic_train_convex_anchor"], dtype=np.float32), iir=iir)
    return table


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1).float()
        half = max(1, self.dim // 2)
        freqs = torch.exp(torch.linspace(0.0, math.log(10000.0), half, device=t.device, dtype=t.dtype) * -1.0)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return emb[:, : self.dim]


class CardBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, kernel: int, dilation: int, dropout: float = 0.0) -> None:
        super().__init__()
        pad = (int(kernel) // 2) * int(dilation)
        self.norm = nn.GroupNorm(group_count(channels), channels)
        self.dw = nn.Conv1d(channels, channels, kernel_size=int(kernel), padding=pad, dilation=int(dilation), groups=channels)
        self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw2 = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.time = nn.Linear(time_dim, channels * 2)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        scale_shift = self.time(emb).unsqueeze(-1)
        scale, shift = torch.chunk(scale_shift, 2, dim=1)
        h = h * (1.0 + 0.1 * torch.tanh(scale)) + shift
        h = F.silu(h)
        h = self.dw(h)
        h = F.silu(self.pw1(h))
        h = self.dropout(h)
        h = self.pw2(h)
        return x + h


class HNFResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        channels = int(channels)
        if channels % 4 != 0:
            raise ValueError("twostream_hnf width must be divisible by 4")
        quarter = channels // 4
        self.filters = nn.ModuleList(
            [
                nn.Conv1d(channels, quarter, kernel_size=3, padding=1 * int(dilation), dilation=int(dilation), padding_mode="reflect"),
                nn.Conv1d(channels, quarter, kernel_size=5, padding=2 * int(dilation), dilation=int(dilation), padding_mode="reflect"),
                nn.Conv1d(channels, quarter, kernel_size=9, padding=4 * int(dilation), dilation=int(dilation), padding_mode="reflect"),
                nn.Conv1d(channels, quarter, kernel_size=15, padding=7 * int(dilation), dilation=int(dilation), padding_mode="reflect"),
            ]
        )
        self.conv_1 = nn.Conv1d(channels, channels, kernel_size=9, padding=4, padding_mode="reflect")
        self.norm = nn.InstanceNorm1d(channels // 2, affine=True)
        self.conv_2 = nn.Conv1d(channels, channels, kernel_size=9, padding=4, padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = torch.cat([layer(x) for layer in self.filters], dim=1)
        h_norm, h_raw = self.conv_1(h).chunk(2, dim=1)
        h = F.leaky_relu(torch.cat([self.norm(h_norm), h_raw], dim=1), negative_slope=0.2)
        h = F.leaky_relu(self.conv_2(h), negative_slope=0.2)
        return residual + h


class TimeBridge(nn.Module):
    def __init__(self, channels: int, time_dim: int) -> None:
        super().__init__()
        channels = int(channels)
        self.time = nn.Linear(int(time_dim), channels * 2)
        self.input_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")
        self.output_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.input_conv(x)
        scale, shift = torch.chunk(self.time(emb).unsqueeze(-1), 2, dim=1)
        h = h * (1.0 + 0.1 * torch.tanh(scale)) + shift
        return self.output_conv(F.leaky_relu(h, negative_slope=0.2))


class DCTPooledCoeffHead(nn.Module):
    def __init__(self, channels: int, coeffs: int, length: int = 512) -> None:
        super().__init__()
        channels = int(channels)
        coeffs = int(coeffs)
        length = int(length)
        self.mix = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(group_count(channels), channels)
        self.coeff_weight = nn.Parameter(torch.empty(coeffs, channels))
        self.coeff_bias = nn.Parameter(torch.zeros(coeffs))
        pos = torch.arange(length, dtype=torch.float32)
        basis = []
        for i in range(coeffs):
            scale = math.sqrt(1.0 / length) if i == 0 else math.sqrt(2.0 / length)
            basis.append(scale * torch.cos(math.pi * (pos + 0.5) * float(i) / float(length)))
        self.register_buffer("basis", torch.stack(basis, dim=0), persistent=False)
        nn.init.normal_(self.coeff_weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + F.silu(self.norm(self.mix(h)))
        basis = self.basis[:, : h.shape[-1]].to(device=h.device, dtype=h.dtype)
        latent_coeff = torch.einsum("bwl,kl->bwk", h, basis)
        return torch.einsum("bwk,kw->bk", latent_coeff, self.coeff_weight) + self.coeff_bias[None, :]


class MultiScaleBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, kernel: int, dilation: int, dropout: float = 0.0) -> None:
        super().__init__()
        channels = int(channels)
        pad = (int(kernel) // 2) * int(dilation)
        self.norm1 = nn.GroupNorm(group_count(channels), channels)
        self.dw1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=int(kernel),
            padding=pad,
            dilation=int(dilation),
            groups=channels,
            padding_mode="reflect",
        )
        self.pw1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = nn.GroupNorm(group_count(channels), channels)
        self.dw2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=int(kernel),
            padding=pad,
            dilation=int(dilation),
            groups=channels,
            padding_mode="reflect",
        )
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.time = nn.Linear(int(time_dim), channels * 2)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale, shift = torch.chunk(self.time(emb).unsqueeze(-1), 2, dim=1)
        h = self.norm1(x)
        h = h * (1.0 + 0.1 * torch.tanh(scale)) + shift
        h = F.silu(h)
        h = self.pw1(self.dw1(h))
        h = self.dropout(h)
        h = F.silu(self.norm2(h))
        h = self.pw2(self.dw2(h))
        return x + h


def _match_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.shape[-1] == int(length):
        return x
    if x.shape[-1] > int(length):
        return x[..., : int(length)]
    return F.pad(x, (0, int(length) - x.shape[-1]))


@dataclasses.dataclass
class CardDiffConfig:
    cond_channels: int
    width: int = 64
    blocks: int = 8
    kernel: int = 15
    time_dim: int = 96
    dropout: float = 0.0
    z_std: float = 1.0
    bridge_type: str = "flow"
    dct_head_k: int = 0
    training_mode: str = "endpoint_flow"
    sigma_min: float = 0.002
    sigma_max: float = 0.10
    architecture: str = "convnext"
    target_mode: str = "anchor_residual"
    target_lowrank_k: int = 0
    coeff_norm: str = "standard"
    coeff_loss_weight: float = 1.0
    recon_from_coeff_loss_weight: float = 1.0
    local_loss_weight: float = 1.0
    lowfreq_loss_weight: float = 1.0
    local_amp_weight: float = 0.02
    use_gain_head: bool = False
    gain_mode: str = "scalar"
    gain_feature_mode: str = "noisy_candidates"
    gain_init_bias: float = 4.0
    posterior_train_k: int = 3
    posterior_train_steps: int = 4
    posterior_tau: float = 2.0
    posterior_norm_mse_weight: float = 1.0
    sample_bank_k_train: int = 3
    variance_loss_weight: float = 0.01
    quantile_loss_weight: float = 1.0
    mean_loss_weight: float = 0.5
    harm_loss_weight: float = 0.02
    variance_floor_weight: float = 0.005
    variance_target_mode: str = "phase2d_global"

    def to_mapping(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


class CardDiffNet(nn.Module):
    def __init__(self, config: CardDiffConfig) -> None:
        super().__init__()
        self.config = config
        target_mode = canonical_target_mode(str(getattr(config, "target_mode", "anchor_residual")))
        self.target_is_coeff = target_mode == "lowrank_coeff"
        self.target_is_split = target_mode == "split_baseline_local"
        self.target_needs_coeff = self.target_is_coeff or self.target_is_split
        self.target_coeff_k = int(getattr(config, "target_lowrank_k", 0)) if self.target_needs_coeff else 0
        if self.target_needs_coeff and self.target_coeff_k <= 0:
            raise ValueError("--target_mode lowrank_coeff/split_baseline_local requires target_lowrank_k > 0")
        self.use_gain_head = bool(getattr(config, "use_gain_head", False))
        self.gain_mode = str(getattr(config, "gain_mode", "scalar"))
        if self.use_gain_head and self.gain_mode != "scalar":
            raise ValueError("Only scalar gain_mode is currently supported")
        if self.use_gain_head:
            gain_in = int(config.cond_channels) * 4
            self.gain_head = nn.Sequential(
                nn.Linear(gain_in, 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            last = self.gain_head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, float(getattr(config, "gain_init_bias", 4.0)))
        else:
            self.gain_head = None
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(int(config.time_dim)),
            nn.Linear(int(config.time_dim), int(config.time_dim) * 2),
            nn.SiLU(),
            nn.Linear(int(config.time_dim) * 2, int(config.time_dim)),
        )
        self.architecture = str(getattr(config, "architecture", "convnext"))
        if self.architecture == "multiscale_unet":
            base = int(config.width)
            if base <= 0:
                raise ValueError("multiscale_unet requires --width > 0")
            blocks_per_level = max(1, int(config.blocks))
            kernel = int(config.kernel)
            self.ms_channels = [base, base * 2, base * 3, base * 4]
            self.ms_stem = nn.Sequential(
                nn.Conv1d(1 + int(config.cond_channels), base, kernel_size=7, padding=3, padding_mode="reflect"),
                nn.GroupNorm(group_count(base), base),
                nn.SiLU(),
            )
            dilations = [1, 2, 4, 8]
            self.ms_enc = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            MultiScaleBlock(ch, int(config.time_dim), kernel, dilations[(level + j) % len(dilations)], float(config.dropout))
                            for j in range(blocks_per_level)
                        ]
                    )
                    for level, ch in enumerate(self.ms_channels)
                ]
            )
            self.ms_down = nn.ModuleList(
                [
                    nn.Conv1d(self.ms_channels[i], self.ms_channels[i + 1], kernel_size=4, stride=2, padding=1)
                    for i in range(len(self.ms_channels) - 1)
                ]
            )
            self.ms_up = nn.ModuleList(
                [
                    nn.ConvTranspose1d(self.ms_channels[i + 1], self.ms_channels[i], kernel_size=4, stride=2, padding=1)
                    for i in reversed(range(len(self.ms_channels) - 1))
                ]
            )
            self.ms_fuse = nn.ModuleList(
                [
                    nn.Conv1d(self.ms_channels[i] * 2, self.ms_channels[i], kernel_size=1)
                    for i in reversed(range(len(self.ms_channels) - 1))
                ]
            )
            self.ms_dec = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            MultiScaleBlock(ch, int(config.time_dim), kernel, dilations[(level + j) % len(dilations)], float(config.dropout))
                            for j in range(blocks_per_level)
                        ]
                    )
                    for level, ch in enumerate(reversed(self.ms_channels[:-1]))
                ]
            )
            self.head_norm = nn.GroupNorm(group_count(base), base)
            self.head = nn.Conv1d(base, 1, kernel_size=7, padding=3, padding_mode="reflect")
            self.coeff_target_head = DCTPooledCoeffHead(base, self.target_coeff_k) if self.target_needs_coeff else None
            k = max(0, int(getattr(config, "dct_head_k", 0)))
            self.dct_coeff_head = nn.Linear(base, k) if k > 0 else None
            if k > 0:
                n = 512
                pos = torch.arange(n, dtype=torch.float32)
                basis = []
                for i in range(k):
                    scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
                    basis.append(scale * torch.cos(math.pi * (pos + 0.5) * float(i) / float(n)))
                self.register_buffer("dct_basis", torch.stack(basis, dim=0), persistent=False)
                nn.init.zeros_(self.dct_coeff_head.weight)
                nn.init.zeros_(self.dct_coeff_head.bias)
            else:
                self.register_buffer("dct_basis", torch.empty(0, 512), persistent=False)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            return

        if self.architecture == "twostream_hnf":
            width = int(config.width)
            if width % 4 != 0:
                raise ValueError("twostream_hnf requires --width divisible by 4")
            self.x_stem = nn.Sequential(
                nn.Conv1d(1, width, kernel_size=9, padding=4, padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2),
            )
            self.cond_stem = nn.Sequential(
                nn.Conv1d(int(config.cond_channels), width, kernel_size=9, padding=4, padding_mode="reflect"),
                nn.LeakyReLU(negative_slope=0.2),
            )
            dilations = [1, 2, 4, 8, 4, 2, 1]
            n_blocks = int(config.blocks)
            self.x_blocks = nn.ModuleList([HNFResidualBlock(width, dilations[i % len(dilations)]) for i in range(n_blocks)])
            self.cond_blocks = nn.ModuleList([HNFResidualBlock(width, dilations[i % len(dilations)]) for i in range(n_blocks)])
            self.bridges = nn.ModuleList([TimeBridge(width, int(config.time_dim)) for _ in range(n_blocks)])
            self.conv_out = nn.Conv1d(width, 1, kernel_size=9, padding=4, padding_mode="reflect")
            nn.init.zeros_(self.conv_out.weight)
            nn.init.zeros_(self.conv_out.bias)
            self.coeff_target_head = DCTPooledCoeffHead(width, self.target_coeff_k) if self.target_needs_coeff else None
            if self.coeff_target_head is not None:
                pass
            k = max(0, int(getattr(config, "dct_head_k", 0)))
            self.dct_coeff_head = nn.Linear(width, k) if k > 0 else None
            if k > 0:
                n = 512
                pos = torch.arange(n, dtype=torch.float32)
                basis = []
                for i in range(k):
                    scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
                    basis.append(scale * torch.cos(math.pi * (pos + 0.5) * float(i) / float(n)))
                self.register_buffer("dct_basis", torch.stack(basis, dim=0), persistent=False)
                nn.init.zeros_(self.dct_coeff_head.weight)
                nn.init.zeros_(self.dct_coeff_head.bias)
            else:
                self.register_buffer("dct_basis", torch.empty(0, 512), persistent=False)
            return

        if self.architecture != "convnext":
            raise ValueError(f"Unsupported CARD-Diff architecture {self.architecture!r}")
        in_channels = 1 + int(config.cond_channels)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, int(config.width), kernel_size=7, padding=3),
            nn.GroupNorm(group_count(int(config.width)), int(config.width)),
            nn.SiLU(),
        )
        dilations = [1, 2, 4, 8, 16, 8, 4, 2]
        self.blocks = nn.ModuleList(
            [
                CardBlock(
                    int(config.width),
                    int(config.time_dim),
                    kernel=int(config.kernel),
                    dilation=dilations[i % len(dilations)],
                    dropout=float(config.dropout),
                )
                for i in range(int(config.blocks))
            ]
        )
        self.head_norm = nn.GroupNorm(group_count(int(config.width)), int(config.width))
        self.head = nn.Conv1d(int(config.width), 1, kernel_size=7, padding=3)
        self.coeff_target_head = DCTPooledCoeffHead(int(config.width), self.target_coeff_k) if self.target_needs_coeff else None
        if self.coeff_target_head is not None:
            pass
        k = max(0, int(getattr(config, "dct_head_k", 0)))
        self.dct_coeff_head = nn.Linear(int(config.width), k) if k > 0 else None
        if k > 0:
            n = 512
            pos = torch.arange(n, dtype=torch.float32)
            basis = []
            for i in range(k):
                scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
                basis.append(scale * torch.cos(math.pi * (pos + 0.5) * float(i) / float(n)))
            self.register_buffer("dct_basis", torch.stack(basis, dim=0), persistent=False)
            nn.init.zeros_(self.dct_coeff_head.weight)
            nn.init.zeros_(self.dct_coeff_head.bias)
        else:
            self.register_buffer("dct_basis", torch.empty(0, 512), persistent=False)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_embed(t)
        if self.architecture == "multiscale_unet":
            h = self.ms_stem(torch.cat([x_t, condition], dim=1))
            skips: List[torch.Tensor] = []
            for level, blocks in enumerate(self.ms_enc):
                for block in blocks:
                    h = block(h, emb)
                skips.append(h)
                if level < len(self.ms_down):
                    h = self.ms_down[level](h)
            for dec_i, (up, fuse, blocks) in enumerate(zip(self.ms_up, self.ms_fuse, self.ms_dec)):
                skip = skips[-(dec_i + 2)]
                h = _match_length(up(h), skip.shape[-1])
                h = fuse(torch.cat([h, skip], dim=1))
                for block in blocks:
                    h = block(h, emb)
            h = F.silu(self.head_norm(h))
            if self.target_is_coeff and self.coeff_target_head is not None:
                return self.coeff_target_head(h)
            out = self.head(h)
            if self.dct_coeff_head is not None:
                coeff = self.dct_coeff_head(torch.mean(h, dim=-1))
                spec = torch.matmul(coeff, self.dct_basis[:, : h.shape[-1]]).unsqueeze(1)
                out = out + spec
            if self.target_is_split and self.coeff_target_head is not None:
                return self.coeff_target_head(h), out
            return out

        if self.architecture == "twostream_hnf":
            x = self.x_stem(x_t)
            cond = self.cond_stem(condition)
            for x_block, cond_block, bridge in zip(self.x_blocks, self.cond_blocks, self.bridges):
                x = x_block(x)
                cond = cond_block(cond) + bridge(x, emb)
            if self.target_is_coeff and self.coeff_target_head is not None:
                return self.coeff_target_head(cond)
            out = self.conv_out(F.leaky_relu(cond, negative_slope=0.2))
            if self.dct_coeff_head is not None:
                coeff = self.dct_coeff_head(torch.mean(cond, dim=-1))
                spec = torch.matmul(coeff, self.dct_basis[:, : cond.shape[-1]]).unsqueeze(1)
                out = out + spec
            if self.target_is_split and self.coeff_target_head is not None:
                return self.coeff_target_head(cond), out
            return out
        h = self.stem(torch.cat([x_t, condition], dim=1))
        for block in self.blocks:
            h = block(h, emb)
        h = F.silu(self.head_norm(h))
        if self.target_is_coeff and self.coeff_target_head is not None:
            return self.coeff_target_head(h)
        out = self.head(h)
        if self.dct_coeff_head is not None:
            coeff = self.dct_coeff_head(torch.mean(h, dim=-1))
            spec = torch.matmul(coeff, self.dct_basis[:, : h.shape[-1]]).unsqueeze(1)
            out = out + spec
        if self.target_is_split and self.coeff_target_head is not None:
            return self.coeff_target_head(h), out
        return out

    def gain(self, condition: torch.Tensor) -> torch.Tensor:
        if self.gain_head is None:
            return torch.ones((condition.shape[0], 1, 1), device=condition.device, dtype=condition.dtype)
        mean = torch.mean(condition, dim=-1)
        std = torch.std(condition, dim=-1, unbiased=False)
        maxv = torch.amax(condition, dim=-1)
        minv = torch.amin(condition, dim=-1)
        feat = torch.cat([mean, std, maxv, minv], dim=1)
        logits = self.gain_head(feat).to(dtype=condition.dtype)
        return torch.sigmoid(logits).view(-1, 1, 1)

    def apply_gain(self, residual_hat: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if self.gain_head is None:
            return residual_hat
        return residual_hat * self.gain(condition)


def _alpha_sigma(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    tt = torch.clamp(t, 1e-4, 1.0 - 1e-4)
    alpha = torch.cos(0.5 * math.pi * tt)
    sigma = torch.sin(0.5 * math.pi * tt)
    return alpha, sigma


def _sigma_from_t(t: torch.Tensor, sigma_min: float, sigma_max: float) -> torch.Tensor:
    lo = max(float(sigma_min), 1e-6)
    hi = max(float(sigma_max), lo * 1.001)
    return lo * torch.exp(torch.clamp(t, 0.0, 1.0) * math.log(hi / lo))


def _sample_biased_t(
    bsz: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    high_fraction: float = 0.50,
    high_min: float = 0.70,
    high_max: float = 1.00,
) -> torch.Tensor:
    t = torch.rand((int(bsz), 1, 1), device=device, dtype=dtype)
    n_high = int(round(max(0.0, min(1.0, float(high_fraction))) * float(bsz)))
    if n_high > 0:
        lo = max(0.0, min(1.0, float(high_min)))
        hi = max(0.0, min(1.0, float(high_max)))
        if hi < lo:
            lo, hi = hi, lo
        t[:n_high] = torch.empty((n_high, 1, 1), device=device, dtype=dtype).uniform_(lo, hi)
    return t


def reconstruction_loss_parts(
    *,
    residual_hat: torch.Tensor,
    residual: torch.Tensor,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    anchor: torch.Tensor,
    iir: torch.Tensor,
    target_mode: str,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    tail_weight: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    clean_hat = reconstruct_clean_norm(
        residual_hat,
        noisy=noisy,
        anchor=anchor,
        iir=iir,
        target_mode=str(target_mode),
    )
    loss_rec = F.l1_loss(clean_hat, clean)
    pred_flat = clean_hat[:, 0, :]
    target_flat = clean[:, 0, :]
    cos = torch.sum(pred_flat * target_flat, dim=1) / (
        torch.sqrt(torch.sum(pred_flat**2, dim=1) * torch.sum(target_flat**2, dim=1)) + 1e-8
    )
    loss_cos = torch.mean(1.0 - cos)
    loss_deriv = F.l1_loss(clean_hat[..., 1:] - clean_hat[..., :-1], clean[..., 1:] - clean[..., :-1])
    loss_second = F.l1_loss(
        clean_hat[..., 2:] - 2.0 * clean_hat[..., 1:-1] + clean_hat[..., :-2],
        clean[..., 2:] - 2.0 * clean[..., 1:-1] + clean[..., :-2],
    )
    if float(spectral_weight) > 0.0:
        pred_spec = torch.fft.rfft(pred_flat, dim=1)
        target_spec = torch.fft.rfft(target_flat, dim=1)
        loss_spec = F.l1_loss(torch.abs(pred_spec), torch.abs(target_spec))
    else:
        loss_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    if float(band_spectral_weight) > 0.0:
        pred_res_spec = torch.fft.rfft(residual_hat[:, 0, :], dim=1)
        target_res_spec = torch.fft.rfft(residual[:, 0, :], dim=1)
        n_bins = pred_res_spec.shape[1]
        low_hi = min(32, n_bins)
        mid_hi = min(128, n_bins)
        low = F.l1_loss(torch.abs(pred_res_spec[:, 1:low_hi]), torch.abs(target_res_spec[:, 1:low_hi])) if low_hi > 1 else torch.zeros((), device=clean.device, dtype=clean.dtype)
        mid = F.l1_loss(torch.abs(pred_res_spec[:, low_hi:mid_hi]), torch.abs(target_res_spec[:, low_hi:mid_hi])) if mid_hi > low_hi else torch.zeros((), device=clean.device, dtype=clean.dtype)
        loss_band_spec = low + 0.5 * mid
    else:
        loss_band_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    pred_mse = torch.mean((clean_hat - clean) ** 2, dim=(1, 2))
    iir_mse = torch.mean((iir - clean) ** 2, dim=(1, 2))
    loss_safety = torch.mean(F.relu(pred_mse - iir_mse)) if float(safety_weight) > 0.0 else torch.zeros((), device=clean.device, dtype=clean.dtype)
    if float(tail_weight) > 0.0:
        clean_energy = torch.mean(clean**2, dim=(1, 2)) + 1e-8
        norm_mse = pred_mse / clean_energy
        k_tail = max(1, int(math.ceil(0.25 * float(norm_mse.numel()))))
        loss_tail = torch.mean(torch.topk(norm_mse, k=k_tail, largest=True).values)
    else:
        loss_tail = torch.zeros((), device=clean.device, dtype=clean.dtype)
    residual_mse = F.mse_loss(residual_hat, residual)
    total = (
        float(recon_weight) * loss_rec
        + float(cosine_weight) * loss_cos
        + float(derivative_weight) * loss_deriv
        + float(second_derivative_weight) * loss_second
        + float(spectral_weight) * loss_spec
        + float(band_spectral_weight) * loss_band_spec
        + float(safety_weight) * loss_safety
        + float(tail_weight) * loss_tail
    )
    return total, {
        "recon": loss_rec,
        "cosine": loss_cos,
        "derivative": loss_deriv,
        "second_derivative": loss_second,
        "spectral": loss_spec,
        "band_spectral": loss_band_spec,
        "safety": loss_safety,
        "tail": loss_tail,
        "residual_mse": residual_mse,
    }


def reconstruct_clean_norm(
    target_hat: torch.Tensor,
    *,
    noisy: torch.Tensor,
    anchor: torch.Tensor,
    iir: torch.Tensor,
    target_mode: str,
) -> torch.Tensor:
    mode = canonical_target_mode(str(target_mode))
    if mode == "anchor_residual":
        return anchor + target_hat
    if mode in {"noise_component", "lowrank_baseline"}:
        return noisy - target_hat
    if mode == "anchored_noise_delta":
        return iir - target_hat
    raise ValueError(f"Unsupported target_mode {mode!r}")


def reconstruct_clean_from_coeff_norm(coeff_norm_hat: torch.Tensor, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coeff_mean = batch["coeff_mean"].to(device=coeff_norm_hat.device, dtype=coeff_norm_hat.dtype)
    coeff_std = batch["coeff_std"].to(device=coeff_norm_hat.device, dtype=coeff_norm_hat.dtype)
    basis = batch["coeff_basis"].to(device=coeff_norm_hat.device, dtype=coeff_norm_hat.dtype)
    coeff_hat = coeff_norm_hat * coeff_std[None, :] + coeff_mean[None, :]
    baseline_norm = torch.matmul(coeff_hat, basis).unsqueeze(1)
    clean_hat = batch["noisy_norm"] - baseline_norm
    return clean_hat, baseline_norm, coeff_hat


def coefficient_r2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_mean = torch.mean(target, dim=0, keepdim=True)
    ss_res = torch.sum((pred - target) ** 2)
    ss_tot = torch.sum((target - target_mean) ** 2) + 1e-8
    return 1.0 - ss_res / ss_tot


def coefficient_target_loss(
    model: CardDiffNet,
    batch: Dict[str, torch.Tensor],
    *,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    coeff_loss_weight: float,
    recon_from_coeff_loss_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    condition = batch["condition"]
    coeff_target_norm = batch["residual_norm"]
    clean = batch["clean_norm"]
    noisy = batch["noisy_norm"]
    iir = batch["iir_norm"]
    bsz = condition.shape[0]
    x_t = torch.zeros((bsz, 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
    t = torch.ones((bsz,), device=condition.device, dtype=condition.dtype)
    coeff_norm_hat = model(x_t, condition, t)
    if coeff_norm_hat.ndim != 2:
        raise RuntimeError(f"lowrank_coeff model must return (B, K), got {tuple(coeff_norm_hat.shape)}")
    coeff_norm_hat = coeff_norm_hat.contiguous()
    coeff_target_norm = coeff_target_norm.contiguous()
    clean_hat, baseline_norm_hat, _coeff_hat = reconstruct_clean_from_coeff_norm(coeff_norm_hat, batch)
    coeff_mse = F.mse_loss(coeff_norm_hat, coeff_target_norm)
    coeff_huber = F.smooth_l1_loss(coeff_norm_hat, coeff_target_norm)
    loss_coeff = coeff_mse + coeff_huber
    loss_rec = F.l1_loss(clean_hat, clean)
    pred_flat = clean_hat[:, 0, :]
    target_flat = clean[:, 0, :]
    cos = torch.sum(pred_flat * target_flat, dim=1) / (
        torch.sqrt(torch.sum(pred_flat**2, dim=1) * torch.sum(target_flat**2, dim=1)) + 1e-8
    )
    loss_cos = torch.mean(1.0 - cos)
    loss_deriv = F.l1_loss(clean_hat[..., 1:] - clean_hat[..., :-1], clean[..., 1:] - clean[..., :-1])
    loss_second = F.l1_loss(
        clean_hat[..., 2:] - 2.0 * clean_hat[..., 1:-1] + clean_hat[..., :-2],
        clean[..., 2:] - 2.0 * clean[..., 1:-1] + clean[..., :-2],
    )
    if float(spectral_weight) > 0.0:
        pred_spec = torch.fft.rfft(pred_flat, dim=1)
        target_spec = torch.fft.rfft(target_flat, dim=1)
        loss_spec = F.l1_loss(torch.abs(pred_spec), torch.abs(target_spec))
    else:
        loss_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    if float(band_spectral_weight) > 0.0:
        target_baseline = batch.get("lowrank_target_norm")
        if target_baseline is not None:
            pred_res_spec = torch.fft.rfft(baseline_norm_hat[:, 0, :], dim=1)
            target_res_spec = torch.fft.rfft(target_baseline[:, 0, :], dim=1)
            n_bins = pred_res_spec.shape[1]
            low_hi = min(32, n_bins)
            mid_hi = min(128, n_bins)
            low = F.l1_loss(torch.abs(pred_res_spec[:, 1:low_hi]), torch.abs(target_res_spec[:, 1:low_hi])) if low_hi > 1 else torch.zeros((), device=clean.device, dtype=clean.dtype)
            mid = F.l1_loss(torch.abs(pred_res_spec[:, low_hi:mid_hi]), torch.abs(target_res_spec[:, low_hi:mid_hi])) if mid_hi > low_hi else torch.zeros((), device=clean.device, dtype=clean.dtype)
            loss_band_spec = low + 0.5 * mid
        else:
            loss_band_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    else:
        loss_band_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    pred_mse = torch.mean((clean_hat - clean) ** 2, dim=(1, 2))
    iir_mse = torch.mean((iir - clean) ** 2, dim=(1, 2))
    loss_safety = torch.mean(F.relu(pred_mse - iir_mse)) if float(safety_weight) > 0.0 else torch.zeros((), device=clean.device, dtype=clean.dtype)
    target_baseline = batch.get("lowrank_target_norm")
    residual_mse = F.mse_loss(baseline_norm_hat, target_baseline) if target_baseline is not None else coeff_mse
    total = (
        float(coeff_loss_weight) * loss_coeff
        + float(recon_from_coeff_loss_weight) * float(recon_weight) * loss_rec
        + float(cosine_weight) * loss_cos
        + float(derivative_weight) * loss_deriv
        + float(second_derivative_weight) * loss_second
        + float(spectral_weight) * loss_spec
        + float(band_spectral_weight) * loss_band_spec
        + float(safety_weight) * loss_safety
    )
    parts = {
        "coeff_mse": coeff_mse,
        "coeff_huber": coeff_huber,
        "coeff_r2": coefficient_r2(coeff_norm_hat, coeff_target_norm),
        "flow": coeff_mse,
        "endpoint": loss_coeff,
        "consistency": torch.zeros((), device=clean.device, dtype=clean.dtype),
        "recon": loss_rec,
        "cosine": loss_cos,
        "derivative": loss_deriv,
        "second_derivative": loss_second,
        "spectral": loss_spec,
        "band_spectral": loss_band_spec,
        "safety": loss_safety,
        "residual_mse": residual_mse,
    }
    return total, {key: float(value.detach().cpu()) for key, value in parts.items()}


def split_baseline_local_loss(
    model: CardDiffNet,
    batch: Dict[str, torch.Tensor],
    *,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    coeff_loss_weight: float,
    recon_from_coeff_loss_weight: float,
    local_loss_weight: float,
    lowfreq_loss_weight: float,
    local_amp_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    condition = batch["condition"]
    coeff_target_norm = batch["coeff_target_norm"].contiguous()
    local_target = batch["local_target_norm"]
    lowrank_target = batch["lowrank_target_norm"]
    clean = batch["clean_norm"]
    noisy = batch["noisy_norm"]
    iir = batch["iir_norm"]
    bsz = condition.shape[0]
    x_t = torch.zeros((bsz, 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
    t = torch.ones((bsz,), device=condition.device, dtype=condition.dtype)
    out = model(x_t, condition, t)
    if not isinstance(out, tuple) or len(out) != 2:
        raise RuntimeError("split_baseline_local model must return (coeff_norm_hat, local_residual_hat)")
    coeff_norm_hat, local_hat = out
    coeff_norm_hat = coeff_norm_hat.contiguous()
    clean_lf_hat, baseline_norm_hat, _coeff_hat = reconstruct_clean_from_coeff_norm(coeff_norm_hat, batch)
    clean_hat = clean_lf_hat + local_hat

    coeff_mse = F.mse_loss(coeff_norm_hat, coeff_target_norm)
    coeff_huber = F.smooth_l1_loss(coeff_norm_hat, coeff_target_norm)
    loss_coeff = coeff_mse + coeff_huber
    loss_lowfreq = F.l1_loss(baseline_norm_hat, lowrank_target) + F.mse_loss(baseline_norm_hat, lowrank_target)
    loss_local = F.l1_loss(local_hat, local_target) + F.mse_loss(local_hat, local_target)
    loss_local_amp = torch.mean(local_hat**2)
    loss_rec = F.l1_loss(clean_hat, clean)
    pred_flat = clean_hat[:, 0, :]
    target_flat = clean[:, 0, :]
    cos = torch.sum(pred_flat * target_flat, dim=1) / (
        torch.sqrt(torch.sum(pred_flat**2, dim=1) * torch.sum(target_flat**2, dim=1)) + 1e-8
    )
    loss_cos = torch.mean(1.0 - cos)
    loss_deriv = F.l1_loss(clean_hat[..., 1:] - clean_hat[..., :-1], clean[..., 1:] - clean[..., :-1])
    loss_second = F.l1_loss(
        clean_hat[..., 2:] - 2.0 * clean_hat[..., 1:-1] + clean_hat[..., :-2],
        clean[..., 2:] - 2.0 * clean[..., 1:-1] + clean[..., :-2],
    )
    if float(spectral_weight) > 0.0:
        pred_spec = torch.fft.rfft(pred_flat, dim=1)
        target_spec = torch.fft.rfft(target_flat, dim=1)
        loss_spec = F.l1_loss(torch.abs(pred_spec), torch.abs(target_spec))
    else:
        loss_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    if float(band_spectral_weight) > 0.0:
        pred_res_spec = torch.fft.rfft(local_hat[:, 0, :], dim=1)
        target_res_spec = torch.fft.rfft(local_target[:, 0, :], dim=1)
        n_bins = pred_res_spec.shape[1]
        low_hi = min(32, n_bins)
        mid_hi = min(128, n_bins)
        low = F.l1_loss(torch.abs(pred_res_spec[:, 1:low_hi]), torch.abs(target_res_spec[:, 1:low_hi])) if low_hi > 1 else torch.zeros((), device=clean.device, dtype=clean.dtype)
        mid = F.l1_loss(torch.abs(pred_res_spec[:, low_hi:mid_hi]), torch.abs(target_res_spec[:, low_hi:mid_hi])) if mid_hi > low_hi else torch.zeros((), device=clean.device, dtype=clean.dtype)
        loss_band_spec = low + 0.5 * mid
    else:
        loss_band_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    pred_mse = torch.mean((clean_hat - clean) ** 2, dim=(1, 2))
    iir_mse = torch.mean((iir - clean) ** 2, dim=(1, 2))
    loss_safety = torch.mean(F.relu(pred_mse - iir_mse)) if float(safety_weight) > 0.0 else torch.zeros((), device=clean.device, dtype=clean.dtype)
    residual_mse = F.mse_loss(clean_hat, clean)
    total = (
        float(coeff_loss_weight) * loss_coeff
        + float(lowfreq_loss_weight) * loss_lowfreq
        + float(local_loss_weight) * loss_local
        + float(local_amp_weight) * loss_local_amp
        + float(recon_from_coeff_loss_weight) * float(recon_weight) * loss_rec
        + float(cosine_weight) * loss_cos
        + float(derivative_weight) * loss_deriv
        + float(second_derivative_weight) * loss_second
        + float(spectral_weight) * loss_spec
        + float(band_spectral_weight) * loss_band_spec
        + float(safety_weight) * loss_safety
    )
    parts = {
        "coeff_mse": coeff_mse,
        "coeff_huber": coeff_huber,
        "coeff_r2": coefficient_r2(coeff_norm_hat, coeff_target_norm),
        "lowfreq": loss_lowfreq,
        "local": loss_local,
        "local_amp": loss_local_amp,
        "flow": residual_mse,
        "endpoint": loss_coeff + loss_local,
        "consistency": torch.zeros((), device=clean.device, dtype=clean.dtype),
        "recon": loss_rec,
        "cosine": loss_cos,
        "derivative": loss_deriv,
        "second_derivative": loss_second,
        "spectral": loss_spec,
        "band_spectral": loss_band_spec,
        "safety": loss_safety,
        "residual_mse": residual_mse,
    }
    return total, {key: float(value.detach().cpu()) for key, value in parts.items()}


def update_ema_model(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(float(decay)).add_(param.detach().data, alpha=1.0 - float(decay))
        for ema_buf, buf in zip(ema_model.buffers(), model.buffers()):
            if torch.is_floating_point(ema_buf):
                ema_buf.data.mul_(float(decay)).add_(buf.detach().data, alpha=1.0 - float(decay))
            else:
                ema_buf.data.copy_(buf.detach().data)


def differentiable_vpred_sample_residual(model: CardDiffNet, condition: torch.Tensor, *, steps: int) -> torch.Tensor:
    steps = max(1, int(steps))
    x = torch.randn((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype) * float(model.config.z_std)
    for i in range(steps):
        t0 = 1.0 - float(i) / float(steps)
        t1 = 1.0 - float(i + 1) / float(steps)
        t_tensor = torch.full((condition.shape[0],), t0, device=condition.device, dtype=condition.dtype)
        v0 = model(x, condition, t_tensor)
        a0, s0 = _alpha_sigma(t_tensor[:, None, None])
        x0_hat = a0 * x - s0 * v0
        eps_hat = s0 * x + a0 * v0
        if i + 1 >= steps:
            x = x0_hat
        else:
            t_next = torch.full((condition.shape[0],), t1, device=condition.device, dtype=condition.dtype)
            a1, s1 = _alpha_sigma(t_next[:, None, None])
            x = a1 * x0_hat + s1 * eps_hat
    return model.apply_gain(x, condition)


def soft_conservative_quantile_residual(mean: torch.Tensor, var: torch.Tensor, tau: float) -> torch.Tensor:
    std = torch.sqrt(torch.clamp(var, min=0.0) + 1e-12)
    mag = torch.abs(mean)
    threshold = float(tau) * std
    # Smooth approximation of sign(mean) * relu(abs(mean) - tau * std).
    shrink = F.softplus((mag - threshold) / 0.01) * 0.01
    return torch.sign(mean) * shrink


def clean_prediction_loss_terms(
    *,
    residual_hat: torch.Tensor,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    anchor: torch.Tensor,
    iir: torch.Tensor,
    target_mode: str,
    derivative_weight: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    clean_hat = reconstruct_clean_norm(
        residual_hat,
        noisy=noisy,
        anchor=anchor,
        iir=iir,
        target_mode=str(target_mode),
    )
    pred_mse = torch.mean((clean_hat - clean) ** 2, dim=(1, 2))
    clean_energy = torch.mean(clean**2, dim=(1, 2)) + 1e-8
    norm_mse = torch.mean(pred_mse / clean_energy)
    pred_flat = clean_hat[:, 0, :]
    target_flat = clean[:, 0, :]
    cos = torch.sum(pred_flat * target_flat, dim=1) / (
        torch.sqrt(torch.sum(pred_flat**2, dim=1) * torch.sum(target_flat**2, dim=1)) + 1e-8
    )
    loss_cos = torch.mean(1.0 - cos)
    loss_deriv = F.l1_loss(clean_hat[..., 1:] - clean_hat[..., :-1], clean[..., 1:] - clean[..., :-1])
    loss = norm_mse + 0.25 * loss_cos + float(derivative_weight) * loss_deriv
    return loss, {"norm_mse": norm_mse, "cosine": loss_cos, "derivative": loss_deriv, "pred_mse_rows": pred_mse}


def direct_residual_loss(
    model: CardDiffNet,
    batch: Dict[str, torch.Tensor],
    *,
    training_mode: str,
    ema_model: nn.Module | None,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    endpoint_weight: float,
    consistency_weight: float,
    endpoint_fraction: float,
    endpoint_t_min: float,
    endpoint_t_max: float,
    tail_weight: float,
    coeff_loss_weight: float = 1.0,
    recon_from_coeff_loss_weight: float = 1.0,
    local_loss_weight: float = 1.0,
    lowfreq_loss_weight: float = 1.0,
    local_amp_weight: float = 0.02,
    gain_loss_weight: float = 0.0,
    gain_entropy_weight: float = 0.0,
    gain_min_mean: float = 0.70,
    posterior_train_k: int = 3,
    posterior_train_steps: int = 4,
    posterior_tau: float = 2.0,
    posterior_norm_mse_weight: float = 1.0,
    sample_bank_k_train: int = 3,
    variance_loss_weight: float = 0.01,
    quantile_loss_weight: float = 1.0,
    mean_loss_weight: float = 0.5,
    harm_loss_weight: float = 0.02,
    variance_floor_weight: float = 0.005,
    variance_target_mode: str = "phase2d_global",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    target_mode = canonical_target_mode(str(getattr(model.config, "target_mode", "anchor_residual")))
    if target_mode == "lowrank_coeff":
        if str(training_mode) != "supervised_target":
            raise ValueError("lowrank_coeff currently supports --training_mode supervised_target in this Round 8 diagnostic path")
        return coefficient_target_loss(
            model,
            batch,
            recon_weight=float(recon_weight),
            cosine_weight=float(cosine_weight),
            derivative_weight=float(derivative_weight),
            second_derivative_weight=float(second_derivative_weight),
            spectral_weight=float(spectral_weight),
            band_spectral_weight=float(band_spectral_weight),
            safety_weight=float(safety_weight),
            coeff_loss_weight=float(coeff_loss_weight),
            recon_from_coeff_loss_weight=float(recon_from_coeff_loss_weight),
        )
    if target_mode == "split_baseline_local":
        if str(training_mode) != "supervised_target":
            raise ValueError("split_baseline_local currently supports --training_mode supervised_target in this diagnostic path")
        return split_baseline_local_loss(
            model,
            batch,
            recon_weight=float(recon_weight),
            cosine_weight=float(cosine_weight),
            derivative_weight=float(derivative_weight),
            second_derivative_weight=float(second_derivative_weight),
            spectral_weight=float(spectral_weight),
            band_spectral_weight=float(band_spectral_weight),
            safety_weight=float(safety_weight),
            coeff_loss_weight=float(coeff_loss_weight),
            recon_from_coeff_loss_weight=float(recon_from_coeff_loss_weight),
            local_loss_weight=float(local_loss_weight),
            lowfreq_loss_weight=float(lowfreq_loss_weight),
            local_amp_weight=float(local_amp_weight),
        )
    condition = batch["condition"]
    residual = batch["residual_norm"]
    clean = batch["clean_norm"]
    noisy = batch["noisy_norm"]
    anchor = batch["anchor_norm"]
    iir = batch["iir_norm"]
    bsz = residual.shape[0]
    mode = str(training_mode)
    posterior_var = torch.zeros((), device=residual.device, dtype=residual.dtype)
    posterior_alpha_mean = torch.ones((), device=residual.device, dtype=residual.dtype)
    posterior_norm_mse = torch.zeros((), device=residual.device, dtype=residual.dtype)
    variance_target = torch.tensor(5.766818139818497e-05, device=residual.device, dtype=residual.dtype)
    variance_loss = torch.zeros((), device=residual.device, dtype=residual.dtype)
    variance_floor = torch.zeros((), device=residual.device, dtype=residual.dtype)
    quantile_clean_loss = torch.zeros((), device=residual.device, dtype=residual.dtype)
    mean_clean_loss = torch.zeros((), device=residual.device, dtype=residual.dtype)

    if mode == "supervised_residual":
        x_t = torch.zeros_like(residual)
        t = torch.ones((bsz,), device=residual.device, dtype=residual.dtype)
        residual_hat = model(x_t, condition, t)
        loss_endpoint = F.l1_loss(residual_hat, residual) + F.mse_loss(residual_hat, residual)
        loss_consistency = torch.zeros((), device=residual.device, dtype=residual.dtype)
        loss_denoise = F.mse_loss(residual_hat, residual)
    elif mode == "consistency_flow":
        t1 = _sample_biased_t(
            bsz,
            device=residual.device,
            dtype=residual.dtype,
            high_fraction=float(endpoint_fraction),
            high_min=float(endpoint_t_min),
            high_max=float(endpoint_t_max),
        )
        t2 = t1 * torch.rand_like(t1)
        eps = torch.randn_like(residual)
        sigma1 = _sigma_from_t(t1, float(model.config.sigma_min), float(model.config.sigma_max))
        sigma2 = _sigma_from_t(t2, float(model.config.sigma_min), float(model.config.sigma_max))
        x1 = residual + sigma1 * eps
        x2 = residual + sigma2 * eps
        residual_hat = model(x1, condition, t1[:, 0, 0])
        teacher = ema_model if ema_model is not None else model
        with torch.no_grad():
            target_consistency = teacher(x2, condition, t2[:, 0, 0]).detach()
        loss_endpoint = F.l1_loss(residual_hat, residual) + F.mse_loss(residual_hat, residual)
        loss_consistency = F.mse_loss(residual_hat, target_consistency)
        loss_denoise = F.mse_loss(residual_hat, residual)
    elif mode in {"residual_edm", "residual_edm_teacher"}:
        t = torch.rand((bsz, 1, 1), device=residual.device, dtype=residual.dtype)
        sigma = _sigma_from_t(t, float(model.config.sigma_min), float(model.config.sigma_max))
        x_t = residual + sigma * torch.randn_like(residual)
        residual_hat = model(x_t, condition, t[:, 0, 0])
        # A compact EDM-like weighting: high-noise examples are downweighted but
        # low-noise endpoint accuracy remains emphasized.
        weight = 1.0 / (sigma**2 + 1.0)
        loss_denoise = torch.mean(weight * (residual_hat - residual) ** 2)
        loss_endpoint = loss_denoise
        loss_consistency = torch.zeros((), device=residual.device, dtype=residual.dtype)
    elif mode == "vpred_residual_teacher":
        t = torch.rand((bsz, 1, 1), device=residual.device, dtype=residual.dtype)
        eps = torch.randn_like(residual) * float(model.config.z_std)
        alpha, sigma = _alpha_sigma(t)
        x_t = alpha * residual + sigma * eps
        target_v = alpha * eps - sigma * residual
        pred_v = model(x_t, condition, t[:, 0, 0])
        residual_hat = alpha * x_t - sigma * pred_v
        loss_denoise = F.mse_loss(pred_v, target_v)
        loss_endpoint = loss_denoise
        loss_consistency = torch.zeros((), device=residual.device, dtype=residual.dtype)
    elif mode == "posterior_estimator_finetune":
        samples = torch.stack(
            [
                differentiable_vpred_sample_residual(
                    model,
                    condition,
                    steps=int(posterior_train_steps),
                )
                for _ in range(max(1, int(posterior_train_k)))
            ],
            dim=0,
        )
        mean = torch.mean(samples, dim=0)
        var = torch.var(samples, dim=0, unbiased=False) if int(posterior_train_k) > 1 else torch.zeros_like(mean)
        scale = torch.mean(var).detach() + 1e-8
        tau2 = float(posterior_tau) * scale
        alpha = tau2 / (tau2 + var + 1e-8)
        residual_hat = alpha * mean
        clean_hat_for_norm = reconstruct_clean_norm(
            residual_hat,
            noisy=noisy,
            anchor=anchor,
            iir=iir,
            target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
        )
        pred_mse = torch.mean((clean_hat_for_norm - clean) ** 2, dim=(1, 2))
        clean_energy = torch.mean(clean**2, dim=(1, 2)) + 1e-8
        posterior_norm_mse = torch.mean(pred_mse / clean_energy)
        posterior_var = torch.mean(var)
        posterior_alpha_mean = torch.mean(alpha)
        loss_denoise = float(posterior_norm_mse_weight) * posterior_norm_mse
        loss_endpoint = loss_denoise
        loss_consistency = torch.zeros((), device=residual.device, dtype=residual.dtype)
    elif mode == "variance_preserving_vpred":
        samples = torch.stack(
            [
                differentiable_vpred_sample_residual(
                    model,
                    condition,
                    steps=int(posterior_train_steps),
                )
                for _ in range(max(2, int(sample_bank_k_train)))
            ],
            dim=0,
        )
        mean = torch.mean(samples, dim=0)
        var = torch.var(samples, dim=0, unbiased=False)
        cq = soft_conservative_quantile_residual(mean, var, float(posterior_tau))
        target_mode_str = str(getattr(model.config, "target_mode", "anchor_residual"))
        mean_clean_loss, mean_parts = clean_prediction_loss_terms(
            residual_hat=mean,
            clean=clean,
            noisy=noisy,
            anchor=anchor,
            iir=iir,
            target_mode=target_mode_str,
            derivative_weight=float(derivative_weight),
        )
        quantile_clean_loss, quantile_parts = clean_prediction_loss_terms(
            residual_hat=cq,
            clean=clean,
            noisy=noisy,
            anchor=anchor,
            iir=iir,
            target_mode=target_mode_str,
            derivative_weight=float(derivative_weight),
        )
        q_clean_hat = reconstruct_clean_norm(
            cq,
            noisy=noisy,
            anchor=anchor,
            iir=iir,
            target_mode=target_mode_str,
        )
        q_pred_mse = quantile_parts["pred_mse_rows"]
        clean_energy = torch.mean(clean**2, dim=(1, 2)) + 1e-8
        iir_mse = torch.mean((iir - clean) ** 2, dim=(1, 2))
        loss_safety = torch.mean(F.relu(q_pred_mse - iir_mse) / clean_energy)
        norm_mse_rows = q_pred_mse / clean_energy
        k_tail = max(1, int(math.ceil(0.25 * float(norm_mse_rows.numel()))))
        loss_tail = torch.mean(torch.topk(norm_mse_rows, k=k_tail, largest=True).values)
        posterior_var = torch.mean(var)
        if str(variance_target_mode) == "batch_residual":
            variance_target = torch.clamp(0.01 * torch.mean(residual**2).detach(), min=1e-7)
        elif str(variance_target_mode) == "phase2d_global":
            variance_target = torch.tensor(5.766818139818497e-05, device=residual.device, dtype=residual.dtype)
        else:
            raise ValueError(f"Unsupported variance_target_mode {variance_target_mode!r}")
        log_ratio = torch.log((posterior_var + 1e-10) / (variance_target + 1e-10))
        variance_loss = log_ratio**2
        floor_ratio = torch.log((variance_target + 1e-10) / (posterior_var + 1e-10))
        variance_floor = F.relu(floor_ratio) ** 2
        loss_denoise = (
            float(mean_loss_weight) * mean_clean_loss
            + float(quantile_loss_weight) * quantile_clean_loss
            + float(harm_loss_weight) * loss_safety
            + float(tail_weight) * loss_tail
            + float(variance_loss_weight) * variance_loss
            + float(variance_floor_weight) * variance_floor
        )
        residual_hat = cq
        posterior_alpha_mean = torch.mean(torch.abs(cq)) / (torch.mean(torch.abs(mean)) + 1e-8)
        posterior_norm_mse = quantile_parts["norm_mse"]
        loss_endpoint = loss_denoise
        loss_consistency = torch.zeros((), device=residual.device, dtype=residual.dtype)
    else:
        raise ValueError(f"Unsupported direct residual training mode {mode!r}")

    residual_hat_for_recon = model.apply_gain(residual_hat, condition)
    loss_common, common = reconstruction_loss_parts(
        residual_hat=residual_hat_for_recon,
        residual=residual,
        clean=clean,
        noisy=noisy,
        anchor=anchor,
        iir=iir,
        target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
        recon_weight=float(recon_weight),
        cosine_weight=float(cosine_weight),
        derivative_weight=float(derivative_weight),
        second_derivative_weight=float(second_derivative_weight),
        spectral_weight=float(spectral_weight),
        band_spectral_weight=float(band_spectral_weight),
        safety_weight=float(safety_weight),
        tail_weight=float(tail_weight),
    )
    gain_reg = torch.zeros((), device=residual.device, dtype=residual.dtype)
    gain_var = torch.zeros((), device=residual.device, dtype=residual.dtype)
    gain_mean = torch.ones((), device=residual.device, dtype=residual.dtype)
    gain_p10 = torch.ones((), device=residual.device, dtype=residual.dtype)
    gain_p90 = torch.ones((), device=residual.device, dtype=residual.dtype)
    if bool(getattr(model.config, "use_gain_head", False)):
        gain = model.gain(condition)
        flat_gain = gain[:, 0, 0]
        gain_mean = torch.mean(flat_gain)
        gain_var = torch.var(flat_gain, unbiased=False)
        gain_reg = F.relu(float(gain_min_mean) - gain_mean) ** 2
        if flat_gain.numel() > 1:
            gain_p10 = torch.quantile(flat_gain, 0.10)
            gain_p90 = torch.quantile(flat_gain, 0.90)
        else:
            gain_p10 = flat_gain[0]
            gain_p90 = flat_gain[0]
    total = (
        float(endpoint_weight) * loss_endpoint
        + float(consistency_weight) * loss_consistency
        + loss_common
        + float(gain_loss_weight) * gain_reg
        + float(gain_entropy_weight) * gain_var
    )
    parts_tensor = {
        "flow": loss_denoise,
        "endpoint": loss_endpoint,
        "consistency": loss_consistency,
        "gain_mean": gain_mean,
        "gain_p10": gain_p10,
        "gain_p90": gain_p90,
        "gain_reg": gain_reg,
        "gain_var": gain_var,
        "posterior_var": posterior_var,
        "posterior_alpha_mean": posterior_alpha_mean,
        "posterior_norm_mse": posterior_norm_mse,
        "variance_target": variance_target,
        "variance_loss": variance_loss,
        "variance_floor": variance_floor,
        "quantile_clean_loss": quantile_clean_loss,
        "mean_clean_loss": mean_clean_loss,
        **common,
    }
    return total, {key: float(value.detach().cpu()) for key, value in parts_tensor.items()}


def _view_batch(batch: Dict[str, torch.Tensor], suffix: str) -> Dict[str, torch.Tensor]:
    return {
        "condition": batch[f"condition_{suffix}"],
        "residual_norm": batch[f"residual_norm_{suffix}"],
        "clean_norm": batch[f"clean_norm_{suffix}"],
        "noisy_norm": batch[f"noisy_norm_{suffix}"],
        "anchor_norm": batch[f"anchor_norm_{suffix}"],
        "iir_norm": batch[f"iir_norm_{suffix}"],
    }


def _vpred_clean_hat_for_consistency(
    model: CardDiffNet,
    view: Dict[str, torch.Tensor],
    *,
    t: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    residual = view["residual_norm"]
    alpha, sigma = _alpha_sigma(t)
    x_t = alpha * residual + sigma * eps
    pred_v = model(x_t, view["condition"], t[:, 0, 0])
    residual_hat = alpha * x_t - sigma * pred_v
    residual_hat = model.apply_gain(residual_hat, view["condition"])
    return reconstruct_clean_norm(
        residual_hat,
        noisy=view["noisy_norm"],
        anchor=view["anchor_norm"],
        iir=view["iir_norm"],
        target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
    )


def twinnoise_loss(
    model: CardDiffNet,
    batch: Dict[str, torch.Tensor],
    *,
    training_mode: str,
    ema_model: nn.Module | None,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    endpoint_weight: float,
    consistency_weight: float,
    endpoint_fraction: float,
    endpoint_t_min: float,
    endpoint_t_max: float,
    tail_weight: float,
    coeff_loss_weight: float,
    recon_from_coeff_loss_weight: float,
    local_loss_weight: float,
    lowfreq_loss_weight: float,
    local_amp_weight: float,
    gain_loss_weight: float,
    gain_entropy_weight: float,
    gain_min_mean: float,
    posterior_train_k: int,
    posterior_train_steps: int,
    posterior_tau: float,
    posterior_norm_mse_weight: float,
    sample_bank_k_train: int,
    variance_loss_weight: float,
    quantile_loss_weight: float,
    mean_loss_weight: float,
    harm_loss_weight: float,
    variance_floor_weight: float,
    variance_target_mode: str,
    paired_noise_training: bool,
    noise_remix_training: bool,
    real_pair_fraction: float,
    paired_view_fraction: float,
    remix_fraction: float,
    remix_weight: float,
    paired_consistency_weight: float,
    view_consistency_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if str(training_mode) != "vpred_residual_teacher":
        raise ValueError("TwinNoise-CARD currently supports --training_mode vpred_residual_teacher only")

    common_kwargs = dict(
        training_mode=str(training_mode),
        ema_model=ema_model,
        recon_weight=float(recon_weight),
        cosine_weight=float(cosine_weight),
        derivative_weight=float(derivative_weight),
        second_derivative_weight=float(second_derivative_weight),
        spectral_weight=float(spectral_weight),
        band_spectral_weight=float(band_spectral_weight),
        safety_weight=float(safety_weight),
        endpoint_weight=float(endpoint_weight),
        consistency_weight=float(consistency_weight),
        endpoint_fraction=float(endpoint_fraction),
        endpoint_t_min=float(endpoint_t_min),
        endpoint_t_max=float(endpoint_t_max),
        tail_weight=float(tail_weight),
        coeff_loss_weight=float(coeff_loss_weight),
        recon_from_coeff_loss_weight=float(recon_from_coeff_loss_weight),
        local_loss_weight=float(local_loss_weight),
        lowfreq_loss_weight=float(lowfreq_loss_weight),
        local_amp_weight=float(local_amp_weight),
        gain_loss_weight=float(gain_loss_weight),
        gain_entropy_weight=float(gain_entropy_weight),
        gain_min_mean=float(gain_min_mean),
        posterior_train_k=int(posterior_train_k),
        posterior_train_steps=int(posterior_train_steps),
        posterior_tau=float(posterior_tau),
        posterior_norm_mse_weight=float(posterior_norm_mse_weight),
        sample_bank_k_train=int(sample_bank_k_train),
        variance_loss_weight=float(variance_loss_weight),
        quantile_loss_weight=float(quantile_loss_weight),
        mean_loss_weight=float(mean_loss_weight),
        harm_loss_weight=float(harm_loss_weight),
        variance_floor_weight=float(variance_floor_weight),
        variance_target_mode=str(variance_target_mode),
    )
    view1 = _view_batch(batch, "nv1")
    view2 = _view_batch(batch, "nv2")
    loss1, parts1 = direct_residual_loss(model, view1, **common_kwargs)
    loss2, parts2 = direct_residual_loss(model, view2, **common_kwargs)
    real_loss = 0.5 * (loss1 + loss2)
    total = float(real_pair_fraction) * real_loss
    parts: Dict[str, float] = {
        "twin_real": float(real_loss.detach().cpu()),
        "twin_nv1": float(loss1.detach().cpu()),
        "twin_nv2": float(loss2.detach().cpu()),
    }
    for key in sorted(set(parts1) | set(parts2)):
        values = []
        if key in parts1:
            values.append(float(parts1[key]))
        if key in parts2:
            values.append(float(parts2[key]))
        parts[f"real_{key}"] = float(np.mean(values))

    if bool(noise_remix_training) and "condition_mix" in batch:
        mix = _view_batch(batch, "mix")
        mix_loss, mix_parts = direct_residual_loss(model, mix, **common_kwargs)
        total = total + float(remix_fraction) * float(remix_weight) * mix_loss
        parts["twin_mix"] = float(mix_loss.detach().cpu())
        for key, value in mix_parts.items():
            parts[f"mix_{key}"] = float(value)

    consistency = torch.zeros((), device=view1["condition"].device, dtype=view1["condition"].dtype)
    consistency_scale = float(paired_view_fraction) * float(paired_consistency_weight) + float(view_consistency_weight)
    if bool(paired_noise_training) and consistency_scale > 0.0:
        bsz = int(view1["condition"].shape[0])
        t = _sample_biased_t(
            bsz,
            device=view1["condition"].device,
            dtype=view1["condition"].dtype,
            high_fraction=0.50,
            high_min=0.50,
            high_max=1.00,
        )
        eps = torch.randn_like(view1["residual_norm"]) * float(model.config.z_std)
        clean_hat1 = _vpred_clean_hat_for_consistency(model, view1, t=t, eps=eps)
        clean_hat2 = _vpred_clean_hat_for_consistency(model, view2, t=t, eps=eps)
        consistency = F.l1_loss(clean_hat1, clean_hat2) + F.mse_loss(clean_hat1, clean_hat2)
        total = total + consistency_scale * consistency
    parts["twin_view_consistency"] = float(consistency.detach().cpu())
    parts["twin_total"] = float(total.detach().cpu())
    return total, parts


def bridge_loss(
    model: CardDiffNet,
    batch: Dict[str, torch.Tensor],
    *,
    recon_weight: float,
    cosine_weight: float,
    derivative_weight: float,
    second_derivative_weight: float,
    spectral_weight: float,
    band_spectral_weight: float,
    safety_weight: float,
    endpoint_mode: str,
    endpoint_weight: float,
    endpoint_fraction: float,
    endpoint_t_min: float,
    endpoint_t_max: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    condition = batch["condition"]
    residual = batch["residual_norm"]
    clean = batch["clean_norm"]
    noisy = batch["noisy_norm"]
    anchor = batch["anchor_norm"]
    iir = batch["iir_norm"]
    bsz = residual.shape[0]
    t = torch.rand((bsz, 1, 1), device=residual.device, dtype=residual.dtype)
    z = torch.randn_like(residual) * float(model.config.z_std)
    if str(model.config.bridge_type) == "flow":
        x_t = (1.0 - t) * z + t * residual
        target_v = residual - z
    elif str(model.config.bridge_type) == "vpred":
        alpha, sigma = _alpha_sigma(t)
        x_t = alpha * residual + sigma * z
        target_v = alpha * z - sigma * residual
    else:
        raise ValueError(f"Unsupported bridge_type {model.config.bridge_type!r}")
    pred_v = model(x_t, condition, t[:, 0, 0])
    if str(model.config.bridge_type) == "flow":
        residual_hat = x_t + (1.0 - t) * pred_v
    else:
        alpha, sigma = _alpha_sigma(t)
        residual_hat = alpha * x_t - sigma * pred_v
    clean_hat = reconstruct_clean_norm(
        residual_hat,
        noisy=noisy,
        anchor=anchor,
        iir=iir,
        target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
    )

    loss_flow = F.mse_loss(pred_v, target_v)
    loss_rec = F.l1_loss(clean_hat, clean)
    pred_flat = clean_hat[:, 0, :]
    target_flat = clean[:, 0, :]
    cos = torch.sum(pred_flat * target_flat, dim=1) / (
        torch.sqrt(torch.sum(pred_flat**2, dim=1) * torch.sum(target_flat**2, dim=1)) + 1e-8
    )
    loss_cos = torch.mean(1.0 - cos)
    loss_deriv = F.l1_loss(clean_hat[..., 1:] - clean_hat[..., :-1], clean[..., 1:] - clean[..., :-1])
    loss_second = F.l1_loss(
        clean_hat[..., 2:] - 2.0 * clean_hat[..., 1:-1] + clean_hat[..., :-2],
        clean[..., 2:] - 2.0 * clean[..., 1:-1] + clean[..., :-2],
    )
    if float(spectral_weight) > 0.0:
        pred_spec = torch.fft.rfft(pred_flat, dim=1)
        target_spec = torch.fft.rfft(target_flat, dim=1)
        loss_spec = F.l1_loss(torch.abs(pred_spec), torch.abs(target_spec))
    else:
        loss_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    if float(band_spectral_weight) > 0.0:
        pred_res_spec = torch.fft.rfft(residual_hat[:, 0, :], dim=1)
        target_res_spec = torch.fft.rfft(residual[:, 0, :], dim=1)
        n_bins = pred_res_spec.shape[1]
        low_hi = min(32, n_bins)
        mid_hi = min(128, n_bins)
        low = F.l1_loss(torch.abs(pred_res_spec[:, 1:low_hi]), torch.abs(target_res_spec[:, 1:low_hi])) if low_hi > 1 else torch.zeros((), device=clean.device, dtype=clean.dtype)
        mid = F.l1_loss(torch.abs(pred_res_spec[:, low_hi:mid_hi]), torch.abs(target_res_spec[:, low_hi:mid_hi])) if mid_hi > low_hi else torch.zeros((), device=clean.device, dtype=clean.dtype)
        loss_band_spec = low + 0.5 * mid
    else:
        loss_band_spec = torch.zeros((), device=clean.device, dtype=clean.dtype)
    pred_mse = torch.mean((clean_hat - clean) ** 2, dim=(1, 2))
    iir_mse = torch.mean((iir - clean) ** 2, dim=(1, 2))
    residual_mse = F.mse_loss(residual_hat, residual)
    loss_safety = torch.mean(F.relu(pred_mse - iir_mse)) if float(safety_weight) > 0.0 else torch.zeros((), device=clean.device, dtype=clean.dtype)
    loss_endpoint = torch.zeros((), device=clean.device, dtype=clean.dtype)
    endpoint_mode = str(endpoint_mode)
    if float(endpoint_weight) > 0.0 and endpoint_mode != "off" and str(model.config.bridge_type) == "flow":
        n_endpoint = max(1, min(int(bsz), int(round(float(endpoint_fraction) * float(bsz)))))
        condition_e = condition[:n_endpoint]
        residual_e = residual[:n_endpoint]
        z_e = torch.randn_like(residual_e) * float(model.config.z_std)
        if endpoint_mode == "simple":
            t_e = torch.zeros((n_endpoint, 1, 1), device=residual.device, dtype=residual.dtype)
        elif endpoint_mode == "stochastic_endpoint_flow":
            lo = max(0.0, min(1.0, float(endpoint_t_min)))
            hi = max(0.0, min(1.0, float(endpoint_t_max)))
            if hi < lo:
                lo, hi = hi, lo
            t_e = torch.empty((n_endpoint, 1, 1), device=residual.device, dtype=residual.dtype).uniform_(lo, hi)
        else:
            raise ValueError(f"Unsupported endpoint_mode {endpoint_mode!r}")
        x_e = (1.0 - t_e) * z_e + t_e * residual_e
        pred_v_e = model(x_e, condition_e, t_e[:, 0, 0])
        residual_hat_e = x_e + (1.0 - t_e) * pred_v_e
        loss_endpoint = F.l1_loss(residual_hat_e, residual_e) + F.mse_loss(residual_hat_e, residual_e)
    total = (
        loss_flow
        + float(recon_weight) * loss_rec
        + float(cosine_weight) * loss_cos
        + float(derivative_weight) * loss_deriv
        + float(second_derivative_weight) * loss_second
        + float(spectral_weight) * loss_spec
        + float(band_spectral_weight) * loss_band_spec
        + float(safety_weight) * loss_safety
        + float(endpoint_weight) * loss_endpoint
    )
    parts = {
        "flow": float(loss_flow.detach().cpu()),
        "recon": float(loss_rec.detach().cpu()),
        "cosine": float(loss_cos.detach().cpu()),
        "derivative": float(loss_deriv.detach().cpu()),
        "second_derivative": float(loss_second.detach().cpu()),
        "spectral": float(loss_spec.detach().cpu()),
        "band_spectral": float(loss_band_spec.detach().cpu()),
        "safety": float(loss_safety.detach().cpu()),
        "endpoint": float(loss_endpoint.detach().cpu()),
        "residual_mse": float(residual_mse.detach().cpu()),
    }
    return total, parts


def make_tensor_dict(arrays: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    residual = np.asarray(arrays["residual_norm"], dtype=np.float32)
    center = np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float32)
    if residual.ndim == 2 and residual.shape[1] != np.asarray(arrays["clean_norm"]).shape[1]:
        residual_tensor = torch.tensor(residual, dtype=torch.float32, device=device)
    else:
        residual_tensor = torch.tensor(residual, dtype=torch.float32, device=device)[:, None, :]
    out = {
        "condition": torch.tensor(arrays["condition"], dtype=torch.float32, device=device),
        "residual_norm": residual_tensor,
        "clean_norm": torch.tensor(arrays["clean_norm"], dtype=torch.float32, device=device)[:, None, :],
        "noisy_norm": torch.tensor(arrays["noisy_norm"], dtype=torch.float32, device=device)[:, None, :],
        "anchor_norm": torch.tensor(arrays["anchor_norm"], dtype=torch.float32, device=device)[:, None, :],
        "iir_norm": torch.tensor(normalized_with_center(arrays["iir"], arrays["scale"], center), dtype=torch.float32, device=device)[:, None, :],
    }
    if bool(arrays.get("twinnoise_enabled", False)):
        for suffix in ("nv1", "nv2", "mix"):
            condition_key = f"condition_{suffix}"
            if condition_key not in arrays:
                continue
            out[condition_key] = torch.tensor(arrays[condition_key], dtype=torch.float32, device=device)
            out[f"residual_norm_{suffix}"] = torch.tensor(arrays[f"residual_norm_{suffix}"], dtype=torch.float32, device=device)[:, None, :]
            out[f"clean_norm_{suffix}"] = torch.tensor(arrays[f"clean_norm_{suffix}"], dtype=torch.float32, device=device)[:, None, :]
            out[f"noisy_norm_{suffix}"] = torch.tensor(arrays[f"noisy_norm_{suffix}"], dtype=torch.float32, device=device)[:, None, :]
            out[f"anchor_norm_{suffix}"] = torch.tensor(arrays[f"anchor_norm_{suffix}"], dtype=torch.float32, device=device)[:, None, :]
            out[f"iir_norm_{suffix}"] = torch.tensor(arrays[f"iir_norm_{suffix}"], dtype=torch.float32, device=device)[:, None, :]
    if "lowrank_target_norm" in arrays:
        out["lowrank_target_norm"] = torch.tensor(arrays["lowrank_target_norm"], dtype=torch.float32, device=device)
    if "local_target_norm" in arrays:
        out["local_target_norm"] = torch.tensor(arrays["local_target_norm"], dtype=torch.float32, device=device)
    if "coeff_target_norm" in arrays:
        out["coeff_target_norm"] = torch.tensor(arrays["coeff_target_norm"], dtype=torch.float32, device=device)
    if "coeff_mean" in arrays and "coeff_std" in arrays and "coeff_basis" in arrays:
        out["coeff_mean"] = torch.tensor(arrays["coeff_mean"], dtype=torch.float32, device=device)
        out["coeff_std"] = torch.tensor(arrays["coeff_std"], dtype=torch.float32, device=device)
        out["coeff_basis"] = torch.tensor(arrays["coeff_basis"], dtype=torch.float32, device=device)
    if "sampling_weights" in arrays and arrays["sampling_weights"] is not None:
        weights = np.asarray(arrays["sampling_weights"], dtype=np.float32)
        weights = weights / max(float(np.mean(weights)), 1e-12)
        out["sampling_weights"] = torch.tensor(weights, dtype=torch.float32, device=device)
    return out


def assert_mps_tensor_placement(
    *,
    model: nn.Module,
    tensors: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor] | None,
    device: torch.device,
) -> Dict[str, object]:
    checks: Dict[str, object] = {
        "required": True,
        "requested_device": str(device),
        "device_type": str(device.type),
        "torch_mps_built": bool(torch.backends.mps.is_built()),
        "torch_mps_available": bool(torch.backends.mps.is_available()),
    }
    if str(device.type) != "mps":
        raise RuntimeError(f"--require_mps_tensors requested, but selected device is {device}")
    if not bool(torch.backends.mps.is_available()):
        raise RuntimeError("--require_mps_tensors requested, but torch.backends.mps.is_available() is false")
    first_param = next(model.parameters())
    checks["first_parameter_device"] = str(first_param.device)
    if str(first_param.device.type) != "mps":
        raise RuntimeError(f"Model parameters are on {first_param.device}, not mps")
    tensor_devices = {key: str(value.device) for key, value in tensors.items() if torch.is_tensor(value)}
    checks["train_tensor_devices"] = tensor_devices
    bad_tensors = {key: value for key, value in tensor_devices.items() if not value.startswith("mps")}
    if bad_tensors:
        raise RuntimeError(f"Training tensors are not all on mps: {bad_tensors}")
    if batch is not None:
        batch_devices = {key: str(value.device) for key, value in batch.items() if torch.is_tensor(value)}
        checks["sample_batch_devices"] = batch_devices
        bad_batch = {key: value for key, value in batch_devices.items() if not value.startswith("mps")}
        if bad_batch:
            raise RuntimeError(f"Sample batch tensors are not all on mps: {bad_batch}")
    return checks


def iter_minibatches(tensors: Dict[str, torch.Tensor], batch_size: int, generator: torch.Generator) -> Iterable[Dict[str, torch.Tensor]]:
    n = tensors["condition"].shape[0]
    sampling_weights = tensors.get("sampling_weights")
    meta_keys = {"sampling_weights", "coeff_mean", "coeff_std", "coeff_basis"}
    data_keys = [key for key in tensors.keys() if key not in meta_keys]
    meta = {key: value for key, value in tensors.items() if key in meta_keys and key != "sampling_weights"}
    if sampling_weights is not None:
        weights = torch.clamp(sampling_weights, min=0.0)
        weights = weights / torch.sum(weights)
        while True:
            idx = torch.multinomial(weights, int(batch_size), replacement=True, generator=generator)
            batch = {key: tensors[key][idx] for key in data_keys}
            batch.update(meta)
            yield batch
    perm = torch.randperm(n, generator=generator, device=tensors["condition"].device)
    for start in range(0, n, int(batch_size)):
        idx = perm[start : start + int(batch_size)]
        batch = {key: tensors[key][idx] for key in data_keys}
        batch.update(meta)
        yield batch


@torch.no_grad()
def sample_residual(
    model: CardDiffNet,
    condition: torch.Tensor,
    *,
    steps: int,
    k_shot: int = 1,
    start_mode: str = "zero",
    sampler: str = "heun",
) -> torch.Tensor:
    model.eval()
    steps = max(1, int(steps))
    k_shot = max(1, int(k_shot))
    outs: List[torch.Tensor] = []
    for _ in range(k_shot):
        training_mode = str(getattr(model.config, "training_mode", "endpoint_flow"))
        if training_mode == "residual_edm_teacher":
            sigma_min = float(getattr(model.config, "sigma_min", 0.002))
            sigma_max = float(getattr(model.config, "sigma_max", 0.10))
            if str(start_mode) == "zero":
                x = torch.zeros((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
            elif str(start_mode) == "noise":
                x = torch.randn((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype) * sigma_max
            else:
                raise ValueError(f"Unsupported start_mode {start_mode!r}")
            if str(start_mode) == "zero":
                t_tensor = torch.zeros((condition.shape[0],), device=condition.device, dtype=condition.dtype)
                outs.append(model(x, condition, t_tensor))
                continue
            sigmas = torch.exp(
                torch.linspace(
                    math.log(max(sigma_max, 1e-6)),
                    math.log(max(sigma_min, 1e-6)),
                    steps + 1,
                    device=condition.device,
                    dtype=condition.dtype,
                )
            )
            log_ratio = math.log(max(sigma_max, 1e-6) / max(sigma_min, 1e-6))
            for i in range(steps):
                sigma_cur = sigmas[i]
                sigma_next = sigmas[i + 1] if i + 1 < sigmas.numel() else torch.zeros_like(sigma_cur)
                t_value = torch.clamp(torch.log(sigma_cur / max(sigma_min, 1e-6)) / max(log_ratio, 1e-12), 0.0, 1.0)
                t_tensor = torch.full((condition.shape[0],), float(t_value.detach().cpu()), device=condition.device, dtype=condition.dtype)
                x0_hat = model(x, condition, t_tensor)
                if i + 1 >= steps:
                    x = x0_hat
                else:
                    eps_hat = (x - x0_hat) / torch.clamp(sigma_cur, min=1e-6)
                    x = x0_hat + sigma_next * eps_hat
            outs.append(x)
            continue
        if training_mode in {"vpred_residual_teacher", "posterior_estimator_finetune", "variance_preserving_vpred"}:
            if str(start_mode) == "zero":
                x = torch.zeros((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
            elif str(start_mode) == "noise":
                x = torch.randn((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype) * float(model.config.z_std)
            else:
                raise ValueError(f"Unsupported start_mode {start_mode!r}")
            for i in range(steps):
                t0 = 1.0 - float(i) / float(steps)
                t1 = 1.0 - float(i + 1) / float(steps)
                t_tensor = torch.full((condition.shape[0],), t0, device=condition.device, dtype=condition.dtype)
                v0 = model(x, condition, t_tensor)
                a0, s0 = _alpha_sigma(t_tensor[:, None, None])
                x0_hat = a0 * x - s0 * v0
                eps_hat = s0 * x + a0 * v0
                if i + 1 >= steps:
                    x = x0_hat
                else:
                    t_next = torch.full((condition.shape[0],), t1, device=condition.device, dtype=condition.dtype)
                    a1, s1 = _alpha_sigma(t_next[:, None, None])
                    x = a1 * x0_hat + s1 * eps_hat
            outs.append(x)
            continue
        if training_mode in {"supervised_residual", "supervised_target", "consistency_flow", "residual_edm"}:
            if training_mode in {"supervised_residual", "supervised_target"} or str(start_mode) == "zero":
                x = torch.zeros((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
                t_tensor = torch.ones((condition.shape[0],), device=condition.device, dtype=condition.dtype)
            elif str(start_mode) == "noise":
                sigma = float(getattr(model.config, "sigma_max", getattr(model.config, "z_std", 0.10)))
                x = torch.randn((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype) * sigma
                t_tensor = torch.ones((condition.shape[0],), device=condition.device, dtype=condition.dtype)
            else:
                raise ValueError(f"Unsupported start_mode {start_mode!r}")
            outs.append(model(x, condition, t_tensor))
            continue
        if str(start_mode) == "noise":
            x = torch.randn((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype) * float(model.config.z_std)
        elif str(start_mode) == "zero":
            x = torch.zeros((condition.shape[0], 1, condition.shape[-1]), device=condition.device, dtype=condition.dtype)
        else:
            raise ValueError(f"Unsupported start_mode {start_mode!r}")
        if str(model.config.bridge_type) == "flow":
            for i in range(steps):
                t0 = float(i) / float(steps)
                t1 = float(i + 1) / float(steps)
                dt_step = t1 - t0
                t_tensor = torch.full((condition.shape[0],), t0, device=condition.device, dtype=condition.dtype)
                v0 = model(x, condition, t_tensor)
                if str(sampler) == "heun" and i + 1 < steps:
                    x_euler = x + dt_step * v0
                    t_next = torch.full((condition.shape[0],), t1, device=condition.device, dtype=condition.dtype)
                    v1 = model(x_euler, condition, t_next)
                    x = x + 0.5 * dt_step * (v0 + v1)
                else:
                    x = x + dt_step * v0
        elif str(model.config.bridge_type) == "vpred":
            for i in range(steps):
                t0 = 1.0 - float(i) / float(steps)
                t1 = 1.0 - float(i + 1) / float(steps)
                t_tensor = torch.full((condition.shape[0],), t0, device=condition.device, dtype=condition.dtype)
                v0 = model(x, condition, t_tensor)
                a0, s0 = _alpha_sigma(t_tensor[:, None, None])
                x0_hat = a0 * x - s0 * v0
                eps_hat = s0 * x + a0 * v0
                t_next = torch.full((condition.shape[0],), t1, device=condition.device, dtype=condition.dtype)
                a1, s1 = _alpha_sigma(t_next[:, None, None])
                x = a1 * x0_hat + s1 * eps_hat
        else:
            raise ValueError(f"Unsupported bridge_type {model.config.bridge_type!r}")
        outs.append(x)
    residual = torch.stack(outs, dim=0).mean(dim=0)
    return model.apply_gain(residual, condition)


@torch.no_grad()
def predict_numpy(
    model: CardDiffNet,
    arrays: Dict[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    k_shot: int,
    start_mode: str,
    sampler: str,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model.eval()
    cond = torch.tensor(arrays["condition"], dtype=torch.float32, device=device)
    anchor = torch.tensor(arrays["anchor_norm"], dtype=torch.float32, device=device)[:, None, :]
    noisy = torch.tensor(arrays["noisy_norm"], dtype=torch.float32, device=device)[:, None, :]
    center = np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float32)
    iir = torch.tensor(normalized_with_center(arrays["iir"], arrays["scale"], center), dtype=torch.float32, device=device)[:, None, :]
    scale = np.asarray(arrays["scale"], dtype=np.float32)
    center_np = center
    outs: List[torch.Tensor] = []
    coeff_outs: List[torch.Tensor] = []
    gain_outs: List[torch.Tensor] = []
    start = time.perf_counter()
    target_mode = canonical_target_mode(str(getattr(model.config, "target_mode", "anchor_residual")))
    if target_mode == "lowrank_coeff":
        if not all(key in arrays for key in ("coeff_mean", "coeff_std", "coeff_basis")):
            raise RuntimeError("lowrank_coeff prediction requires coeff_mean/coeff_std/coeff_basis in arrays")
        coeff_mean = torch.tensor(arrays["coeff_mean"], dtype=torch.float32, device=device)
        coeff_std = torch.tensor(arrays["coeff_std"], dtype=torch.float32, device=device)
        coeff_basis = torch.tensor(arrays["coeff_basis"], dtype=torch.float32, device=device)
        for pos in range(0, cond.shape[0], int(batch_size)):
            c = cond[pos : pos + int(batch_size)]
            n = noisy[pos : pos + int(batch_size)]
            coeff_samples: List[torch.Tensor] = []
            for _ in range(max(1, int(k_shot))):
                x_t = torch.zeros((c.shape[0], 1, c.shape[-1]), device=device, dtype=c.dtype)
                t = torch.ones((c.shape[0],), device=device, dtype=c.dtype)
                coeff_samples.append(model(x_t, c, t))
            coeff_norm_hat = torch.stack(coeff_samples, dim=0).mean(dim=0)
            coeff_hat = coeff_norm_hat * coeff_std[None, :] + coeff_mean[None, :]
            baseline_norm = torch.matmul(coeff_hat, coeff_basis).unsqueeze(1)
            outs.append((n - baseline_norm).detach().cpu())
            coeff_outs.append(coeff_norm_hat.detach().cpu())
        elapsed = time.perf_counter() - start
        pred_norm = torch.cat(outs, dim=0).numpy()[:, 0, :]
        pred = pred_norm * scale + center_np
        timing = {
            "latency_total_sec": float(elapsed),
            "latency_per_512beat_sec": float(elapsed / max(1, int(pred.shape[0]))),
            "samples_per_sec": float(pred.shape[0] / max(elapsed, 1e-12)),
        }
        if "coeff_target_norm" in arrays:
            coeff_pred = torch.cat(coeff_outs, dim=0).numpy()
            coeff_target = np.asarray(arrays["coeff_target_norm"], dtype=np.float32)
            ss_res = float(np.sum((coeff_pred - coeff_target) ** 2))
            ss_tot = float(np.sum((coeff_target - np.mean(coeff_target, axis=0, keepdims=True)) ** 2) + 1e-12)
            timing.update(
                {
                    "coeff_mse_norm": float(np.mean((coeff_pred - coeff_target) ** 2)),
                    "coeff_mae_norm": float(np.mean(np.abs(coeff_pred - coeff_target))),
                    "coeff_r2_norm": float(1.0 - ss_res / ss_tot),
                }
            )
        return pred.astype(np.float32), timing
    if target_mode == "split_baseline_local":
        if not all(key in arrays for key in ("coeff_mean", "coeff_std", "coeff_basis")):
            raise RuntimeError("split_baseline_local prediction requires coeff_mean/coeff_std/coeff_basis in arrays")
        coeff_mean = torch.tensor(arrays["coeff_mean"], dtype=torch.float32, device=device)
        coeff_std = torch.tensor(arrays["coeff_std"], dtype=torch.float32, device=device)
        coeff_basis = torch.tensor(arrays["coeff_basis"], dtype=torch.float32, device=device)
        local_outs: List[torch.Tensor] = []
        lowfreq_outs: List[torch.Tensor] = []
        for pos in range(0, cond.shape[0], int(batch_size)):
            c = cond[pos : pos + int(batch_size)]
            n = noisy[pos : pos + int(batch_size)]
            coeff_samples: List[torch.Tensor] = []
            local_samples: List[torch.Tensor] = []
            for _ in range(max(1, int(k_shot))):
                x_t = torch.zeros((c.shape[0], 1, c.shape[-1]), device=device, dtype=c.dtype)
                t = torch.ones((c.shape[0],), device=device, dtype=c.dtype)
                out = model(x_t, c, t)
                if not isinstance(out, tuple) or len(out) != 2:
                    raise RuntimeError("split_baseline_local model must return (coeff_norm_hat, local_residual_hat)")
                coeff_samples.append(out[0].contiguous())
                local_samples.append(out[1])
            coeff_norm_hat = torch.stack(coeff_samples, dim=0).mean(dim=0)
            local_hat = torch.stack(local_samples, dim=0).mean(dim=0)
            coeff_hat = coeff_norm_hat * coeff_std[None, :] + coeff_mean[None, :]
            baseline_norm = torch.matmul(coeff_hat, coeff_basis).unsqueeze(1)
            lowfreq_outs.append(baseline_norm.detach().cpu())
            local_outs.append(local_hat.detach().cpu())
            outs.append((n - baseline_norm + local_hat).detach().cpu())
            coeff_outs.append(coeff_norm_hat.detach().cpu())
        elapsed = time.perf_counter() - start
        pred_norm = torch.cat(outs, dim=0).numpy()[:, 0, :]
        pred = pred_norm * scale + center_np
        timing = {
            "latency_total_sec": float(elapsed),
            "latency_per_512beat_sec": float(elapsed / max(1, int(pred.shape[0]))),
            "samples_per_sec": float(pred.shape[0] / max(elapsed, 1e-12)),
        }
        coeff_pred = torch.cat(coeff_outs, dim=0).numpy()
        local_pred = torch.cat(local_outs, dim=0).numpy()
        lowfreq_pred = torch.cat(lowfreq_outs, dim=0).numpy()
        if "coeff_target_norm" in arrays:
            coeff_target = np.asarray(arrays["coeff_target_norm"], dtype=np.float32)
            ss_res = float(np.sum((coeff_pred - coeff_target) ** 2))
            ss_tot = float(np.sum((coeff_target - np.mean(coeff_target, axis=0, keepdims=True)) ** 2) + 1e-12)
            timing.update(
                {
                    "coeff_mse_norm": float(np.mean((coeff_pred - coeff_target) ** 2)),
                    "coeff_mae_norm": float(np.mean(np.abs(coeff_pred - coeff_target))),
                    "coeff_r2_norm": float(1.0 - ss_res / ss_tot),
                }
            )
        timing["local_residual_rms_norm"] = float(np.sqrt(np.mean(local_pred**2)))
        timing["local_residual_mean_abs_norm"] = float(np.mean(np.abs(local_pred)))
        if "local_target_norm" in arrays:
            local_target = np.asarray(arrays["local_target_norm"], dtype=np.float32)
            timing["local_residual_target_rms_norm"] = float(np.sqrt(np.mean(local_target**2)))
            timing["local_residual_mse_norm"] = float(np.mean((local_pred - local_target) ** 2))
        if "lowrank_target_norm" in arrays:
            lowrank_target = np.asarray(arrays["lowrank_target_norm"], dtype=np.float32)
            timing["lowfreq_baseline_mse_norm"] = float(np.mean((lowfreq_pred - lowrank_target) ** 2))
        return pred.astype(np.float32), timing
    for pos in range(0, cond.shape[0], int(batch_size)):
        c = cond[pos : pos + int(batch_size)]
        a = anchor[pos : pos + int(batch_size)]
        n = noisy[pos : pos + int(batch_size)]
        ii = iir[pos : pos + int(batch_size)]
        if bool(getattr(model.config, "use_gain_head", False)):
            gain_outs.append(model.gain(c).detach().cpu())
        target_hat = sample_residual(model, c, steps=int(steps), k_shot=int(k_shot), start_mode=str(start_mode), sampler=str(sampler))
        clean_hat = reconstruct_clean_norm(
            target_hat,
            noisy=n,
            anchor=a,
            iir=ii,
            target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
        )
        outs.append(clean_hat.detach().cpu())
    elapsed = time.perf_counter() - start
    pred_norm = torch.cat(outs, dim=0).numpy()[:, 0, :]
    pred = pred_norm * scale + center_np
    timing = {
        "latency_total_sec": float(elapsed),
        "latency_per_512beat_sec": float(elapsed / max(1, int(pred.shape[0]))),
        "samples_per_sec": float(pred.shape[0] / max(elapsed, 1e-12)),
    }
    if gain_outs:
        gain_arr = torch.cat(gain_outs, dim=0).numpy().reshape(-1)
        timing.update(
            {
                "gain_mean": float(np.mean(gain_arr)),
                "gain_median": float(np.median(gain_arr)),
                "gain_p10": float(np.percentile(gain_arr, 10.0)),
                "gain_p90": float(np.percentile(gain_arr, 90.0)),
                "gain_min": float(np.min(gain_arr)),
                "gain_max": float(np.max(gain_arr)),
            }
        )
    return pred.astype(np.float32), timing


def conservative_quantile_torch(mean: torch.Tensor, var: torch.Tensor, tau: float) -> torch.Tensor:
    std = torch.sqrt(torch.clamp(var, min=0.0))
    shrink = torch.relu(torch.abs(mean) - float(tau) * std)
    return torch.sign(mean) * shrink


@torch.no_grad()
def predict_posterior_numpy(
    model: CardDiffNet,
    arrays: Dict[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    k_shot: int,
    tau: float,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model.eval()
    set_seed(int(seed))
    cond = torch.tensor(arrays["condition"], dtype=torch.float32, device=device)
    anchor = torch.tensor(arrays["anchor_norm"], dtype=torch.float32, device=device)[:, None, :]
    noisy = torch.tensor(arrays["noisy_norm"], dtype=torch.float32, device=device)[:, None, :]
    center = np.asarray(arrays.get("center", np.zeros_like(arrays["scale"])), dtype=np.float32)
    iir = torch.tensor(normalized_with_center(arrays["iir"], arrays["scale"], center), dtype=torch.float32, device=device)[:, None, :]
    scale = np.asarray(arrays["scale"], dtype=np.float32)
    center_np = center
    outs: List[torch.Tensor] = []
    var_values: List[torch.Tensor] = []
    start = time.perf_counter()
    for pos in range(0, cond.shape[0], int(batch_size)):
        c = cond[pos : pos + int(batch_size)]
        a = anchor[pos : pos + int(batch_size)]
        n = noisy[pos : pos + int(batch_size)]
        ii = iir[pos : pos + int(batch_size)]
        samples = torch.stack(
            [
                sample_residual(
                    model,
                    c,
                    steps=int(steps),
                    k_shot=1,
                    start_mode="noise",
                    sampler="euler",
                )
                for _ in range(max(1, int(k_shot)))
            ],
            dim=0,
        )
        mean = torch.mean(samples, dim=0)
        var = torch.var(samples, dim=0, unbiased=False) if int(k_shot) > 1 else torch.zeros_like(mean)
        resid = conservative_quantile_torch(mean, var, float(tau))
        clean_hat = reconstruct_clean_norm(
            resid,
            noisy=n,
            anchor=a,
            iir=ii,
            target_mode=str(getattr(model.config, "target_mode", "anchor_residual")),
        )
        outs.append(clean_hat.detach().cpu())
        var_values.append(torch.mean(var, dim=(1, 2)).detach().cpu())
    elapsed = time.perf_counter() - start
    pred_norm = torch.cat(outs, dim=0).numpy()[:, 0, :]
    pred = pred_norm * scale + center_np
    var_arr = torch.cat(var_values, dim=0).numpy() if var_values else np.zeros((0,), dtype=np.float32)
    return pred.astype(np.float32), {
        "latency_total_sec": float(elapsed),
        "latency_per_512beat_sec": float(elapsed / max(1, int(pred.shape[0]))),
        "samples_per_sec": float((max(1, int(k_shot)) * int(pred.shape[0])) / max(elapsed, 1e-12)),
        "posterior_eval_steps": int(steps),
        "posterior_eval_k": int(k_shot),
        "posterior_eval_tau": float(tau),
        "posterior_sample_variance_mean": float(np.mean(var_arr)) if var_arr.size else 0.0,
        "posterior_sample_variance_p95": float(np.percentile(var_arr, 95.0)) if var_arr.size else 0.0,
    }


def slice_card_arrays(arrays: Dict[str, np.ndarray], max_rows: int) -> Dict[str, np.ndarray]:
    max_rows = int(max_rows)
    if max_rows <= 0 or max_rows >= int(arrays["clean"].shape[0]):
        return arrays
    out: Dict[str, object] = {}
    for key, value in arrays.items():
        if isinstance(value, np.ndarray) and value.shape[:1] == arrays["clean"].shape[:1]:
            out[key] = value[:max_rows]
        elif isinstance(value, dict) and key == "candidates":
            out[key] = {
                str(name): np.asarray(pred[:max_rows], dtype=np.float32)
                for name, pred in value.items()
            }
        else:
            out[key] = value
    return out  # type: ignore[return-value]


def load_train_val_arrays(args: argparse.Namespace) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, object], Dict[str, float], np.ndarray, np.ndarray]:
    if int(args.overfit_rows) > 0:
        all_role = load_role_arrays(args.npz, role="train", noise_version="1")
        idx = subset_indices(all_role.clean.shape[0], max_rows=int(args.overfit_rows), mode=str(args.subset_mode), seed=int(args.subset_seed))
        train_idx = idx
        val_idx = idx
        split_meta = {
            "mode": "overfit_debug_same_rows",
            "rows": int(idx.size),
            "test_rows_used": False,
            "warning": "Validation metrics are training-row overfit diagnostics only.",
        }
    else:
        val_records = load_record_list(args.val_records_json, args.val_records_key) if str(getattr(args, "val_records_json", "")) else None
        train_idx, val_idx, split_meta = train_val_indices(
            args.npz,
            split_mode=str(args.split_mode),
            val_fraction=float(args.val_fraction),
            seed=int(args.split_seed),
            max_rows=int(args.max_rows),
            max_train_rows=int(getattr(args, "max_train_rows", 0) or args.max_rows),
            subset_mode=str(args.subset_mode),
            subset_seed=int(args.subset_seed),
            val_records=val_records,
        )
        if str(getattr(args, "val_records_out", "")):
            split_meta["validation_records_json"] = save_validation_records(str(args.val_records_out), split_meta)

    twinnoise_enabled = bool(getattr(args, "paired_noise_training", False) or getattr(args, "noise_remix_training", False) or getattr(args, "joint_noise_versions", False))
    if twinnoise_enabled:
        if str(args.noise_version) == "both":
            raise ValueError("TwinNoise training uses --joint_noise_versions with --noise_version 1 or 2 as the validation view; do not pass --noise_version both.")
        val_noise_version = int(args.noise_version)
        role_train_nv1 = load_role_arrays(args.npz, role="train", noise_version=1, indices=train_idx)
        role_train_nv2 = load_role_arrays(args.npz, role="train", noise_version=2, indices=train_idx)
        role_val = load_role_arrays(args.npz, role="train", noise_version=val_noise_version, indices=val_idx)

        anchor_mode = canonical_anchor_mode(str(getattr(args, "anchor_mode", "iir")))
        if anchor_mode not in ANCHOR_MODES:
            raise ValueError(f"Unsupported anchor_mode {anchor_mode!r}; choices are {ANCHOR_MODES}")

        log(f"building TwinNoise candidates with anchor_mode={anchor_mode}")
        anchor_fit_clean = np.concatenate([role_train_nv1.clean, role_train_nv2.clean], axis=0)
        anchor_fit_noisy = np.concatenate([role_train_nv1.noisy, role_train_nv2.noisy], axis=0)
        train_candidates_for_fit = build_candidates(anchor_fit_noisy, fs=float(args.fs))
        diagnostic_train_convex_weights = fit_anchor_weights(anchor_fit_clean, train_candidates_for_fit, CANDIDATE_NAMES)
        if anchor_mode == "train_convex":
            anchor_weights = diagnostic_train_convex_weights
        else:
            anchor_weights = one_hot_anchor_weights("iir", CANDIDATE_NAMES)

        input_norm = str(getattr(args, "input_norm", "scale_only"))
        train_arrays_nv1 = build_card_arrays(
            role_train_nv1.clean,
            role_train_nv1.noisy,
            fs=float(args.fs),
            anchor_weights=anchor_weights,
            condition_mode=str(args.condition_mode),
            anchor_mode=anchor_mode,
            target_mode=str(args.target_mode),
            target_lowrank_k=int(args.target_lowrank_k),
            input_norm=input_norm,
        )
        train_arrays_nv2 = build_card_arrays(
            role_train_nv2.clean,
            role_train_nv2.noisy,
            fs=float(args.fs),
            anchor_weights=anchor_weights,
            condition_mode=str(args.condition_mode),
            anchor_mode=anchor_mode,
            target_mode=str(args.target_mode),
            target_lowrank_k=int(args.target_lowrank_k),
            input_norm=input_norm,
        )

        all_nv1 = load_role_arrays(args.npz, role="train", noise_version=1)
        all_nv2 = load_role_arrays(args.npz, role="train", noise_version=2)
        excluded_records = set(str(x) for x in split_meta.get("val_records", []))
        bank_mask = np.asarray([str(x) not in excluded_records for x in all_nv1.records.tolist()], dtype=bool)
        bank_clean = all_nv1.clean[bank_mask]
        bank_records_base = all_nv1.records[bank_mask]
        noise_bank = np.concatenate(
            [
                all_nv1.noisy[bank_mask] - bank_clean,
                all_nv2.noisy[bank_mask] - bank_clean,
            ],
            axis=0,
        ).astype(np.float32)
        noise_bank_records = np.concatenate([bank_records_base, bank_records_base], axis=0)
        noise_bank_versions = np.concatenate(
            [
                np.ones((bank_records_base.shape[0],), dtype=np.int64),
                np.full((bank_records_base.shape[0],), 2, dtype=np.int64),
            ],
            axis=0,
        )
        rng = np.random.default_rng(int(args.subset_seed) + 40_004)
        remix_choice, remix_meta = _recordwise_remix_indices(
            target_records=role_train_nv1.records,
            bank_records=noise_bank_records,
            rng=rng,
        )
        remix_noisy = (role_train_nv1.clean + noise_bank[remix_choice]).astype(np.float32)
        train_arrays_mix = build_card_arrays(
            role_train_nv1.clean,
            remix_noisy,
            fs=float(args.fs),
            anchor_weights=anchor_weights,
            condition_mode=str(args.condition_mode),
            anchor_mode=anchor_mode,
            target_mode=str(args.target_mode),
            target_lowrank_k=int(args.target_lowrank_k),
            input_norm=input_norm,
        )
        val_arrays = build_card_arrays(
            role_val.clean,
            role_val.noisy,
            fs=float(args.fs),
            anchor_weights=anchor_weights,
            condition_mode=str(args.condition_mode),
            anchor_mode=anchor_mode,
            target_mode=str(args.target_mode),
            target_lowrank_k=int(args.target_lowrank_k),
            input_norm=input_norm,
        )
        train_arrays = dict(train_arrays_nv1)
        train_arrays["twinnoise_enabled"] = True
        train_arrays["twinnoise_view_suffixes"] = np.asarray(["nv1", "nv2", "mix"], dtype=object)
        _attach_twinnoise_view(train_arrays, "nv1", train_arrays_nv1)
        _attach_twinnoise_view(train_arrays, "nv2", train_arrays_nv2)
        _attach_twinnoise_view(train_arrays, "mix", train_arrays_mix)
        train_arrays["diagnostic_train_convex_anchor"] = anchor_from_weights(train_arrays["candidates"], diagnostic_train_convex_weights)
        val_arrays["diagnostic_train_convex_anchor"] = anchor_from_weights(val_arrays["candidates"], diagnostic_train_convex_weights)

        train_records = role_train_nv1.records
        val_records_np = role_val.records
        anchor_policy_meta: Dict[str, object] = {
            "anchor_mode_requested": anchor_mode,
            "anchor_mode_effective": anchor_mode,
            "anchor_validation_fallback_to_iir": False,
        }
        twin_evaluation = {
            "method": "TwinNoise-CARD",
            "paired_noise_training": bool(args.paired_noise_training),
            "joint_noise_versions": bool(args.joint_noise_versions),
            "noise_remix_training": bool(args.noise_remix_training),
            "train_clean_rows": int(role_train_nv1.clean.shape[0]),
            "train_supervised_real_views": int(role_train_nv1.clean.shape[0] * 2),
            "fixed_validation_rows": int(role_val.clean.shape[0]),
            "fixed_validation_noise_version": int(val_noise_version),
            "excluded_validation_records": sorted(excluded_records),
            "train_records": sorted(set(role_train_nv1.records.tolist())),
            "validation_records": sorted(set(role_val.records.tolist())),
            "train_val_record_overlap": sorted(set(role_train_nv1.records.tolist()) & set(role_val.records.tolist())),
            "train_val_row_index_overlap_count": int(len(set(train_idx.tolist()) & set(val_idx.tolist()))),
            "noise_bank_size": int(noise_bank.shape[0]),
            "noise_bank_versions": {str(v): int(np.sum(noise_bank_versions == int(v))) for v in (1, 2)},
            "noise_bank_records": int(len(set(noise_bank_records.tolist()))),
            "remix_source_records": int(len(set(noise_bank_records[remix_choice].tolist()))),
            "remix_source_versions": {str(v): int(np.sum(noise_bank_versions[remix_choice] == int(v))) for v in (1, 2)},
            "remix_meta": remix_meta,
            "public_test_used": False,
            "test_arrays_accessed": False,
            "clean_hash_train_selected": array_sha256(role_train_nv1.clean),
            "noisy_hash_train_nv1_selected": array_sha256(role_train_nv1.noisy),
            "noisy_hash_train_nv2_selected": array_sha256(role_train_nv2.noisy),
            "remix_noisy_hash": array_sha256(remix_noisy),
            "input_norm": input_norm,
            "normalization_evaluation_train_nv1": _normalization_evaluation(train_arrays_nv1, role_train_nv1.records),
            "normalization_evaluation_train_nv2": _normalization_evaluation(train_arrays_nv2, role_train_nv2.records),
            "normalization_evaluation_remix": _normalization_evaluation(train_arrays_mix, role_train_nv1.records),
            "normalization_evaluation_val": _normalization_evaluation(val_arrays, role_val.records),
        }
        split_meta.update(
            {
                "noise_version": str(args.noise_version),
                "twinnoise": twin_evaluation,
                "train_rows_after_noise_expansion": int(role_train_nv1.clean.shape[0]),
                "val_rows_after_noise_expansion": int(role_val.clean.shape[0]),
                "anchor_fit_rows": int(anchor_fit_clean.shape[0]),
                "anchor_fit_uses_test_rows": False,
                "diagnostic_train_convex_weights": diagnostic_train_convex_weights,
                "anchor_policy": anchor_policy_meta,
                "anchor_train_meta": train_arrays.get("anchor_meta", {}),
                "anchor_val_meta": val_arrays.get("anchor_meta", {}),
                "train_iir_residual_stats": residual_stats(role_train_nv1.clean, train_arrays["iir"], records=train_records),
                "train_anchor_residual_stats": residual_stats(role_train_nv1.clean, train_arrays["anchor"], records=train_records),
                "val_iir_residual_stats": residual_stats(role_val.clean, val_arrays["iir"], records=val_records_np),
                "val_anchor_residual_stats": residual_stats(role_val.clean, val_arrays["anchor"], records=val_records_np),
                "target_mode": canonical_target_mode(str(args.target_mode)),
                "target_lowrank_k": int(args.target_lowrank_k),
                "lowrank_coeff_target": {},
                "train_target_meta": train_arrays.get("target_meta", {}),
                "val_target_meta": val_arrays.get("target_meta", {}),
                "input_norm": input_norm,
            }
        )
        return train_arrays, val_arrays, split_meta, anchor_weights, train_idx.astype(np.int64), val_idx.astype(np.int64)

    noise_versions = [1, 2] if str(args.noise_version) == "both" else [int(args.noise_version)]
    train_parts = []
    val_parts = []
    for nv in noise_versions:
        train_parts.append(load_role_arrays(args.npz, role="train", noise_version=nv, indices=train_idx))
        val_parts.append(load_role_arrays(args.npz, role="train", noise_version=nv, indices=val_idx))
    train_clean = np.concatenate([p.clean for p in train_parts], axis=0)
    train_noisy = np.concatenate([p.noisy for p in train_parts], axis=0)
    train_records = np.concatenate([p.records for p in train_parts], axis=0)
    val_clean = np.concatenate([p.clean for p in val_parts], axis=0)
    val_noisy = np.concatenate([p.noisy for p in val_parts], axis=0)
    val_records = np.concatenate([p.records for p in val_parts], axis=0)

    anchor_mode = canonical_anchor_mode(str(getattr(args, "anchor_mode", "iir")))
    if anchor_mode not in ANCHOR_MODES:
        raise ValueError(f"Unsupported anchor_mode {anchor_mode!r}; choices are {ANCHOR_MODES}")

    log(f"building candidates with anchor_mode={anchor_mode}")
    train_candidates = build_candidates(train_noisy, fs=float(args.fs))
    diagnostic_train_convex_weights = fit_anchor_weights(train_clean, train_candidates, CANDIDATE_NAMES)
    if anchor_mode == "train_convex":
        anchor_weights = diagnostic_train_convex_weights
    else:
        anchor_weights = one_hot_anchor_weights("iir", CANDIDATE_NAMES)
    train_arrays = build_card_arrays(
        train_clean,
        train_noisy,
        fs=float(args.fs),
        anchor_weights=anchor_weights,
        condition_mode=str(args.condition_mode),
        anchor_mode=anchor_mode,
        target_mode=str(args.target_mode),
        target_lowrank_k=int(args.target_lowrank_k),
        input_norm=str(getattr(args, "input_norm", "scale_only")),
    )
    log("building validation candidates with frozen anchor policy")
    val_arrays = build_card_arrays(
        val_clean,
        val_noisy,
        fs=float(args.fs),
        anchor_weights=anchor_weights,
        condition_mode=str(args.condition_mode),
        anchor_mode=anchor_mode,
        target_mode=str(args.target_mode),
        target_lowrank_k=int(args.target_lowrank_k),
        input_norm=str(getattr(args, "input_norm", "scale_only")),
    )
    anchor_policy_meta: Dict[str, object] = {
        "anchor_mode_requested": anchor_mode,
        "anchor_mode_effective": anchor_mode,
        "anchor_validation_fallback_to_iir": False,
    }
    if anchor_mode == "train_convex":
        provisional = baseline_metrics_table(val_arrays)
        if float(provisional["anchor"]["prd"]) > float(provisional["iir"]["prd"]):
            log(
                "train_convex anchor is worse than IIR on validation "
                f"({provisional['anchor']['prd']:.4f} > {provisional['iir']['prd']:.4f}); falling back to anchor=iir"
            )
            anchor_weights = one_hot_anchor_weights("iir", CANDIDATE_NAMES)
            train_arrays = build_card_arrays(
                train_clean,
                train_noisy,
                fs=float(args.fs),
                anchor_weights=anchor_weights,
                condition_mode=str(args.condition_mode),
                anchor_mode="iir",
                target_mode=str(args.target_mode),
                target_lowrank_k=int(args.target_lowrank_k),
                input_norm=str(getattr(args, "input_norm", "scale_only")),
            )
            val_arrays = build_card_arrays(
                val_clean,
                val_noisy,
                fs=float(args.fs),
                anchor_weights=anchor_weights,
                condition_mode=str(args.condition_mode),
                anchor_mode="iir",
                target_mode=str(args.target_mode),
                target_lowrank_k=int(args.target_lowrank_k),
                input_norm=str(getattr(args, "input_norm", "scale_only")),
            )
            anchor_policy_meta.update(
                {
                    "anchor_mode_effective": "iir",
                    "anchor_validation_fallback_to_iir": True,
                    "fallback_reason": "validation_anchor_prd_worse_than_iir",
                    "pre_fallback_val_anchor_prd": float(provisional["anchor"]["prd"]),
                    "pre_fallback_val_iir_prd": float(provisional["iir"]["prd"]),
                }
            )
    lowrank_coeff_meta: Dict[str, object] | None = None
    target_mode_effective = canonical_target_mode(str(args.target_mode))
    if target_mode_effective in {"lowrank_coeff", "split_baseline_local"}:
        k = int(args.target_lowrank_k)
        if k <= 0:
            raise ValueError("--target_mode lowrank_coeff/split_baseline_local requires --target_lowrank_k or --lowrank_k > 0")
        train_full_baseline_norm = normalized(train_noisy - train_clean, train_arrays["scale"])
        train_coeff = dct_coefficients(train_full_baseline_norm, k)
        coeff_mean, coeff_std = fit_lowrank_coeff_normalizer(train_coeff, str(getattr(args, "coeff_norm", "standard")))
        apply_fn = apply_lowrank_coeff_targets if target_mode_effective == "lowrank_coeff" else apply_split_baseline_local_targets
        train_coeff_meta = apply_fn(
            train_arrays,
            k=k,
            coeff_mean=coeff_mean,
            coeff_std=coeff_std,
            coeff_norm=str(getattr(args, "coeff_norm", "standard")),
        )
        val_coeff_meta = apply_fn(
            val_arrays,
            k=k,
            coeff_mean=coeff_mean,
            coeff_std=coeff_std,
            coeff_norm=str(getattr(args, "coeff_norm", "standard")),
        )
        lowrank_coeff_meta = {
            **train_coeff_meta,
            "train": train_coeff_meta,
            "val": val_coeff_meta,
            "normalizer_fit_rows": int(train_clean.shape[0]),
            "normalizer_uses_validation_rows": False,
            "normalizer_uses_test_rows": False,
        }
    train_arrays["diagnostic_train_convex_anchor"] = anchor_from_weights(train_arrays["candidates"], diagnostic_train_convex_weights)
    val_arrays["diagnostic_train_convex_anchor"] = anchor_from_weights(val_arrays["candidates"], diagnostic_train_convex_weights)
    split_meta.update(
        {
            "noise_version": str(args.noise_version),
            "train_rows_after_noise_expansion": int(train_clean.shape[0]),
            "val_rows_after_noise_expansion": int(val_clean.shape[0]),
            "anchor_fit_rows": int(train_clean.shape[0]),
            "anchor_fit_uses_test_rows": False,
            "diagnostic_train_convex_weights": diagnostic_train_convex_weights,
            "anchor_policy": anchor_policy_meta,
            "anchor_train_meta": train_arrays.get("anchor_meta", {}),
            "anchor_val_meta": val_arrays.get("anchor_meta", {}),
            "train_iir_residual_stats": residual_stats(train_clean, train_arrays["iir"], records=train_records),
            "train_anchor_residual_stats": residual_stats(train_clean, train_arrays["anchor"], records=train_records),
            "val_iir_residual_stats": residual_stats(val_clean, val_arrays["iir"], records=val_records),
            "val_anchor_residual_stats": residual_stats(val_clean, val_arrays["anchor"], records=val_records),
            "target_mode": canonical_target_mode(str(args.target_mode)),
            "target_lowrank_k": int(args.target_lowrank_k),
            "lowrank_coeff_target": lowrank_coeff_meta or {},
            "train_target_meta": train_arrays.get("target_meta", {}),
            "val_target_meta": val_arrays.get("target_meta", {}),
        }
    )
    return train_arrays, val_arrays, split_meta, anchor_weights, train_idx.astype(np.int64), val_idx.astype(np.int64)


def clone_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})


def update_ema_state(ema_state: Dict[str, torch.Tensor], model: nn.Module, decay: float) -> None:
    state = model.state_dict()
    for key, value in state.items():
        src = value.detach().cpu()
        if torch.is_floating_point(src):
            ema_state[key].mul_(float(decay)).add_(src, alpha=1.0 - float(decay))
        else:
            ema_state[key].copy_(src)


def load_state_for_eval(model: nn.Module, state: Dict[str, torch.Tensor] | None) -> Dict[str, torch.Tensor] | None:
    if state is None:
        return None
    current = clone_state(model)
    model.load_state_dict(state)
    return current


def write_report_md(path: Path, result: Dict[str, object]) -> None:
    best = result.get("best", {})
    lines = [
        "# CARD-Diff DeepFilter Training Report",
        "",
        f"- Status: {result.get('status')}",
        f"- Run: {result.get('run_name')}",
        f"- Checkpoint: `{result.get('checkpoint')}`",
        f"- NPZ: `{result.get('npz')}`",
        f"- Noise version: {result.get('noise_version')}",
        f"- Parameters: {result.get('params')}",
        f"- Anchor mode: {result.get('anchor_mode')}",
        f"- Training mode: {result.get('training_objective', {}).get('training_mode', result.get('config', {}).get('training_mode', 'endpoint_flow'))}",
        f"- Target mode: {result.get('training_objective', {}).get('target_mode', result.get('config', {}).get('target_mode', 'anchor_residual'))}",
        f"- Architecture: {result.get('config', {}).get('architecture', 'convnext')}",
        f"- DCT residual head K: {result.get('config', {}).get('dct_head_k', 0)}",
        f"- Endpoint mode: {result.get('endpoint', {}).get('mode', 'simple')}",
        f"- Split mode: {result.get('split', {}).get('mode')}",
        f"- Test rows used for model selection: {result.get('split', {}).get('test_rows_used')}",
        "",
        "## Anchor Weights",
        "",
    ]
    for name, weight in result.get("anchor_weights", {}).items():
        lines.append(f"- {name}: {float(weight):.6f}")
    residual = result.get("residual_stats", {})
    if isinstance(residual, dict) and "train_iir" in residual:
        train_iir = residual.get("train_iir", {})
        val_iir = residual.get("val_iir", {})
        lines.extend(
            [
                "",
                "## IIR Residual Statistics",
                "",
                "| split | mean | std | RMS | PRD-equivalent |",
                "|---|---:|---:|---:|---:|",
                f"| train | {float(train_iir.get('mean', 0.0)):.6g} | {float(train_iir.get('std', 0.0)):.6g} | {float(train_iir.get('rms', 0.0)):.6g} | {float(train_iir.get('prd_equivalent_mean', 0.0)):.4f} |",
                f"| val | {float(val_iir.get('mean', 0.0)):.6g} | {float(val_iir.get('std', 0.0)):.6g} | {float(val_iir.get('rms', 0.0)):.6g} | {float(val_iir.get('prd_equivalent_mean', 0.0)):.4f} |",
            ]
        )
    lines.extend(["", "## Epoch 0 Validation Baselines", "", "| method | PRD | cosine | SNR improvement | worse PRD than IIR |", "|---|---:|---:|---:|---:|"])
    for name, metrics in result.get("epoch0_baselines", {}).get("val", {}).items():
        lines.append(
            f"| {name} | {float(metrics['prd']):.4f} | {float(metrics['cosine']):.6f} | {float(metrics['snr_improvement']):.4f} | {float(metrics.get('worse_prd_than_iir_fraction', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best Validation",
            "",
            f"- Epoch: {best.get('epoch')}",
            f"- Score: {best.get('score')}",
            f"- PRD: {best.get('metrics', {}).get('prd')}",
            f"- Cosine: {best.get('metrics', {}).get('cosine')}",
            f"- SNR improvement: {best.get('metrics', {}).get('snr_improvement')}",
            f"- Worse PRD than IIR fraction: {best.get('metrics', {}).get('worse_prd_than_iir_fraction')}",
            "",
            "## Evaluation",
            "",
            "This run trains and selects checkpoints using train_clean/train_noisy rows only. The released test arrays are not loaded by this script for validation or checkpoint selection.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_twinnoise_dataset_evaluation(report_dir: Path, split_meta: Dict[str, object], args: argparse.Namespace) -> None:
    twin = split_meta.get("twinnoise")
    if not isinstance(twin, dict):
        return
    out_json = Path("outputs/ecg_btfo_phase4_twinnoise_dataset_evaluation.json")
    out_md = Path("outputs/ecg_btfo_phase4_twinnoise_dataset_evaluation.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "npz": str(Path(args.npz).expanduser().resolve()),
        "npz_sha256": file_sha256(args.npz),
        "run_name": str(args.run_name),
        "report_dir": str(report_dir.resolve()),
        "dataset_evaluation": twin,
        "split": {
            "train_rows": int(split_meta.get("train_rows", 0)),
            "val_rows": int(split_meta.get("val_rows", 0)),
            "train_record_count": int(split_meta.get("train_record_count", 0)),
            "val_record_count": int(split_meta.get("val_record_count", 0)),
            "train_val_record_overlap": split_meta.get("train_val_record_overlap", []),
            "train_val_row_index_overlap_count": int(split_meta.get("train_val_row_index_overlap_count", 0)),
        },
        "public_test_used": False,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    lines = [
        "# TwinNoise-CARD Dataset Evaluation",
        "",
        f"- NPZ: `{payload['npz']}`",
        f"- SHA256: `{payload['npz_sha256']}`",
        f"- Released test used: {payload['public_test_used']}",
        f"- Train clean rows: {twin.get('train_clean_rows')}",
        f"- Fixed validation rows: {twin.get('fixed_validation_rows')}",
        f"- Fixed validation noise version for training report: {twin.get('fixed_validation_noise_version')}",
        f"- Noise bank size: {twin.get('noise_bank_size')}",
        f"- Noise bank records: {twin.get('noise_bank_records')}",
        f"- Remix source records: {twin.get('remix_source_records')}",
        f"- Train/validation record overlap: {payload['split']['train_val_record_overlap']}",
        f"- Train/validation row-index overlap count: {payload['split']['train_val_row_index_overlap_count']}",
        f"- Input normalization: {twin.get('input_norm')}",
        "",
        "## Excluded Validation Records",
        "",
    ]
    for record in twin.get("excluded_validation_records", []):
        lines.append(f"- {record}")
    lines.extend(
        [
            "",
            "## Remix",
            "",
            f"- Prefer different source record: {twin.get('remix_meta', {}).get('prefer_different_record')}",
            f"- Same-record remix fraction: {float(twin.get('remix_meta', {}).get('same_record_remix_fraction', 0.0)):.6f}",
            f"- Remix source versions: {twin.get('remix_source_versions')}",
            "",
            "## Hashes",
            "",
            f"- Selected train clean: `{twin.get('clean_hash_train_selected')}`",
            f"- Selected train noisy NV1: `{twin.get('noisy_hash_train_nv1_selected')}`",
            f"- Selected train noisy NV2: `{twin.get('noisy_hash_train_nv2_selected')}`",
            f"- Remixed noisy: `{twin.get('remix_noisy_hash')}`",
            "",
            "No released test arrays are used by this evaluation or by TwinNoise training.",
            "",
        ]
    )
    out_md.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description="Train CARD-Diff on the exact DeepFilter/DeScoD 512-sample Track A NPZ.")
    p.add_argument("--npz", default=DEFAULT_NPZ)
    p.add_argument("--noise_version", default="1", choices=["1", "2", "both"])
    p.add_argument("--fs", type=float, default=360.0)
    p.add_argument("--run_name", default="")
    p.add_argument("--model_dir", default="")
    p.add_argument("--report_dir", default="")
    p.add_argument("--max_rows", type=int, default=0, help="Deprecated alias for --max_train_rows.")
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--overfit_rows", type=int, default=0)
    p.add_argument("--subset_mode", default="random", choices=["random", "first"])
    p.add_argument("--subset_seed", type=int, default=1234)
    p.add_argument("--split_mode", default="record", choices=["record", "beat"])
    p.add_argument("--val_fraction", type=float, default=0.20)
    p.add_argument("--split_seed", type=int, default=1234)
    p.add_argument("--val_records_json", default="")
    p.add_argument("--val_records_key", default="validation_records")
    p.add_argument("--val_records_out", default="")
    p.add_argument("--anchor_mode", default="iir", choices=list(ANCHOR_MODES) + list(ANCHOR_MODE_ALIASES))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--steps_per_epoch", type=int, default=100)
    p.add_argument("--max_updates", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--train_eval_rows", type=int, default=0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="auto")
    p.add_argument("--require_mps_tensors", action="store_true", help="Fail loudly unless model parameters, train tensors, and a sample batch are on MPS.")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--kernel", type=int, default=15)
    p.add_argument("--time_dim", type=int, default=96)
    p.add_argument("--architecture", default="convnext", choices=["convnext", "twostream_hnf", "multiscale_unet"])
    p.add_argument(
        "--target_mode",
        default="anchor_residual",
        choices=list(TARGET_MODES) + list(TARGET_MODE_ALIASES),
        help="Training target/reconstruction parameterization.",
    )
    p.add_argument("--target_lowrank_k", type=int, default=0, help="DCT rank for lowrank target modes.")
    p.add_argument("--lowrank_k", type=int, default=None, help="Alias for --target_lowrank_k used by Round 8 coefficient-target runs.")
    p.add_argument("--coeff_norm", default="standard", choices=["standard", "none"], help="Train-only normalization for --target_mode lowrank_coeff.")
    p.add_argument("--coeff_loss_weight", type=float, default=1.0)
    p.add_argument("--recon_from_coeff_loss_weight", type=float, default=1.0)
    p.add_argument("--local_loss_weight", type=float, default=1.0)
    p.add_argument("--lowfreq_loss_weight", type=float, default=1.0)
    p.add_argument("--local_amp_weight", type=float, default=0.02)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--z_std", type=float, default=1.0)
    p.add_argument("--dct_head_k", type=int, default=0, help="Optional low-frequency DCT residual head size; 0 disables it.")
    p.add_argument("--bridge_type", default="flow", choices=["flow", "vpred"])
    p.add_argument(
        "--training_mode",
        default="endpoint_flow",
        choices=[
            "endpoint_flow",
            "supervised_residual",
            "supervised_target",
            "consistency_flow",
            "residual_edm",
            "residual_edm_teacher",
            "vpred_residual_teacher",
            "posterior_estimator_finetune",
            "variance_preserving_vpred",
        ],
        help="Main CARD-Diff training objective. endpoint_flow preserves the Round 2/3 incumbent behavior.",
    )
    p.add_argument("--sigma_min", type=float, default=0.002, help="Minimum residual corruption sigma for consistency/EDM modes.")
    p.add_argument("--sigma_max", type=float, default=0.10, help="Maximum residual corruption sigma for consistency/EDM modes.")
    p.add_argument("--consistency_weight", type=float, default=0.0, help="EMA consistency target weight for consistency_flow mode.")
    p.add_argument("--condition_mode", default="full", choices=["full", "noisy_anchor"])
    p.add_argument("--input_norm", default="scale_only", choices=["scale_only", "robust_noisy"])
    p.add_argument("--paired_noise_training", action="store_true")
    p.add_argument("--noise_remix_training", action="store_true")
    p.add_argument("--joint_noise_versions", action="store_true")
    p.add_argument("--remix_fraction", type=float, default=0.0)
    p.add_argument("--remix_weight", type=float, default=1.0)
    p.add_argument("--real_pair_fraction", type=float, default=1.0)
    p.add_argument("--paired_view_fraction", type=float, default=0.0)
    p.add_argument("--paired_consistency_weight", type=float, default=0.0)
    p.add_argument("--view_consistency_weight", type=float, default=0.0)
    p.add_argument("--recon_weight", type=float, default=0.50)
    p.add_argument("--cosine_weight", type=float, default=0.20)
    p.add_argument("--derivative_weight", type=float, default=0.05)
    p.add_argument("--second_derivative_weight", type=float, default=0.0)
    p.add_argument("--spectral_weight", type=float, default=0.02)
    p.add_argument("--band_spectral_weight", type=float, default=0.0)
    p.add_argument("--safety_weight", type=float, default=0.02)
    p.add_argument("--anti_harm_weight", type=float, default=None, help="Alias for --safety_weight; differentiable training-only anti-harm loss versus IIR.")
    p.add_argument("--tail_weight", type=float, default=0.0, help="Training-only top-quartile rowwise normalized-MSE tail penalty.")
    p.add_argument("--use_gain_head", action="store_true", help="Enable a noisy-only continuous scalar gain g(y) for the predicted residual.")
    p.add_argument("--gain_mode", default="scalar", choices=["scalar"])
    p.add_argument("--gain_feature_mode", default="noisy_candidates", choices=["noisy_candidates"])
    p.add_argument("--gain_init_bias", type=float, default=4.0, help="Initial sigmoid bias; 4.0 starts g near 0.982.")
    p.add_argument("--gain_loss_weight", type=float, default=0.0, help="Penalty weight to keep mean gain above --gain_min_mean.")
    p.add_argument("--gain_entropy_weight", type=float, default=0.0, help="Penalty weight on gain variance.")
    p.add_argument("--gain_min_mean", type=float, default=0.70, help="Minimum mean-gain target used by --gain_loss_weight.")
    p.add_argument("--freeze_base_updates", type=int, default=0, help="Freeze non-gain parameters for this many updates.")
    p.add_argument("--posterior_train_k", type=int, default=3, help="Differentiable sample count for posterior_estimator_finetune.")
    p.add_argument("--posterior_train_steps", type=int, default=4, help="Differentiable Euler/v-pred steps for posterior_estimator_finetune.")
    p.add_argument("--posterior_tau", type=float, default=2.0, help="Tau for posterior estimator training and validation.")
    p.add_argument("--posterior_norm_mse_weight", type=float, default=1.0, help="PRD-like normalized-MSE weight for posterior_estimator_finetune.")
    p.add_argument("--posterior_eval_k", type=int, default=7, help="Validation sample count for frozen posterior-rule checkpoint selection.")
    p.add_argument("--posterior_eval_steps", type=int, default=4, help="Validation Euler steps for frozen posterior-rule checkpoint selection.")
    p.add_argument("--posterior_eval_seed", type=int, default=20260601, help="Fixed validation seed for frozen posterior-rule checkpoint selection.")
    p.add_argument("--sample_bank_k_train", type=int, default=3, help="Training sample count for variance_preserving_vpred.")
    p.add_argument("--variance_loss_weight", type=float, default=0.01)
    p.add_argument("--quantile_loss_weight", type=float, default=1.0)
    p.add_argument("--mean_loss_weight", type=float, default=0.5)
    p.add_argument("--harm_loss_weight", type=float, default=0.02)
    p.add_argument("--variance_floor_weight", type=float, default=0.005)
    p.add_argument("--variance_target_mode", default="phase2d_global", choices=["phase2d_global", "batch_residual"])
    p.add_argument("--endpoint_mode", default="simple", choices=["off", "simple", "stochastic_endpoint_flow"])
    p.add_argument("--endpoint_weight", type=float, default=0.0, help="One-step endpoint consistency weight for flow bridges.")
    p.add_argument("--endpoint_fraction", type=float, default=0.30, help="Fraction of each batch used for endpoint consistency.")
    p.add_argument("--endpoint_t_min", type=float, default=0.0, help="Minimum t for stochastic_endpoint_flow endpoint consistency.")
    p.add_argument("--endpoint_t_max", type=float, default=0.0, help="Maximum t for stochastic_endpoint_flow endpoint consistency.")
    p.add_argument("--eval_steps", type=int, default=4)
    p.add_argument("--eval_k_shot", type=int, default=1)
    p.add_argument("--sampler", default="heun", choices=["euler", "heun"])
    p.add_argument("--sampler_start", default="zero", choices=["zero", "noise"])
    p.add_argument("--use_ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--warmup_updates", type=int, default=0)
    p.add_argument("--torch_threads", type=int, default=0)
    p.add_argument("--torch_interop_threads", type=int, default=0)
    p.add_argument("--hard_sampling_feature", default="", help="Noisy-only feature used to upweight hard training rows; empty disables.")
    p.add_argument("--hard_sampling_quantile", type=float, default=0.90)
    p.add_argument("--hard_sampling_tail", default="high", choices=["high", "low"])
    p.add_argument("--hard_sampling_weight", type=float, default=1.0)
    p.add_argument("--init_checkpoint", default="")
    p.add_argument("--init_state_key", default="model_state", choices=["model_state", "raw_model_state"])
    p.add_argument("--stage_checkpoints", default="", help="Comma-separated update counts to save as frozen milestone checkpoints after validation.")
    p.add_argument("--allow_large_model", action="store_true")
    args = p.parse_args()
    if args.lowrank_k is not None:
        args.target_lowrank_k = int(args.lowrank_k)
    if args.anti_harm_weight is not None:
        args.safety_weight = float(args.anti_harm_weight)

    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    if int(args.torch_interop_threads) > 0:
        torch.set_num_interop_threads(int(args.torch_interop_threads))
    set_seed(int(args.seed))
    device = pick_device(str(args.device))
    run_name = args.run_name or f"card_diff_nv{args.noise_version}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model_dir = Path(args.model_dir or f"models/{run_name}")
    report_dir = Path(args.report_dir or f"outputs/{run_name}")
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    log(f"run={run_name} device={device} npz={args.npz}")
    evaluation = evaluation_exact_npz(args.npz, include_hash=False)
    train_arrays, val_arrays, split_meta, anchor_weights, train_idx, val_idx = load_train_val_arrays(args)
    write_twinnoise_dataset_evaluation(report_dir, split_meta, args)
    if canonical_target_mode(str(args.target_mode)) in {"lowrank_coeff", "split_baseline_local"}:
        coeff_meta_path = Path(f"outputs/card_diff_round8_coeff_norm_k{int(args.target_lowrank_k)}.json")
        coeff_meta_path.parent.mkdir(parents=True, exist_ok=True)
        coeff_meta_path.write_text(
            json.dumps(
                {
                    "npz": str(Path(args.npz).expanduser().resolve()),
                    "npz_sha256": file_sha256(args.npz),
                    "noise_version": str(args.noise_version),
                    "validation_records_json": str(args.val_records_json),
                    "public_test_used": False,
                    "lowrank_coeff_target": split_meta.get("lowrank_coeff_target", {}),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        split_meta["lowrank_coeff_norm_json"] = str(coeff_meta_path.resolve())
    sampling_weights, hard_sampling_meta = build_hard_sampling_weights(
        train_arrays["noisy"],
        feature=str(args.hard_sampling_feature),
        quantile=float(args.hard_sampling_quantile),
        weight=float(args.hard_sampling_weight),
        tail=str(args.hard_sampling_tail),
        fs=float(args.fs),
    )
    if sampling_weights is not None:
        train_arrays["sampling_weights"] = sampling_weights
        split_meta["hard_sampling"] = hard_sampling_meta
        log(
            "hard_sampling feature={feature} tail={tail} threshold={threshold:.6g} hard_rows={hard_rows} weight={weight}".format(
                **hard_sampling_meta
            )
        )
    else:
        split_meta["hard_sampling"] = hard_sampling_meta
    cfg = CardDiffConfig(
        cond_channels=int(train_arrays["condition"].shape[1]),
        width=int(args.width),
        blocks=int(args.blocks),
        kernel=int(args.kernel),
        time_dim=int(args.time_dim),
        dropout=float(args.dropout),
        z_std=float(args.z_std),
        bridge_type=str(args.bridge_type),
        dct_head_k=int(args.dct_head_k),
        training_mode=str(args.training_mode),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        architecture=str(args.architecture),
        target_mode=canonical_target_mode(str(args.target_mode)),
        target_lowrank_k=int(args.target_lowrank_k),
        coeff_norm=str(args.coeff_norm),
        coeff_loss_weight=float(args.coeff_loss_weight),
        recon_from_coeff_loss_weight=float(args.recon_from_coeff_loss_weight),
        local_loss_weight=float(args.local_loss_weight),
        lowfreq_loss_weight=float(args.lowfreq_loss_weight),
        local_amp_weight=float(args.local_amp_weight),
        use_gain_head=bool(args.use_gain_head),
        gain_mode=str(args.gain_mode),
        gain_feature_mode=str(args.gain_feature_mode),
        gain_init_bias=float(args.gain_init_bias),
        posterior_train_k=int(args.posterior_train_k),
        posterior_train_steps=int(args.posterior_train_steps),
        posterior_tau=float(args.posterior_tau),
        posterior_norm_mse_weight=float(args.posterior_norm_mse_weight),
        sample_bank_k_train=int(args.sample_bank_k_train),
        variance_loss_weight=float(args.variance_loss_weight),
        quantile_loss_weight=float(args.quantile_loss_weight),
        mean_loss_weight=float(args.mean_loss_weight),
        harm_loss_weight=float(args.harm_loss_weight),
        variance_floor_weight=float(args.variance_floor_weight),
        variance_target_mode=str(args.variance_target_mode),
    )
    model = CardDiffNet(cfg).to(device)
    if str(args.init_checkpoint):
        init_path = Path(args.init_checkpoint).expanduser()
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        state_key = str(args.init_state_key)
        if state_key not in init_ckpt:
            raise KeyError(f"Checkpoint {init_path} does not contain state key {state_key!r}")
        load_info = model.load_state_dict(init_ckpt[state_key], strict=not bool(args.use_gain_head))
        if bool(args.use_gain_head):
            split_meta["init_checkpoint_load"] = {
                "strict": False,
                "missing_keys": list(load_info.missing_keys),
                "unexpected_keys": list(load_info.unexpected_keys),
                "reason": "gain head adds new noisy-only parameters on top of the initialized residual model",
            }
        log(f"initialized model from {init_path} state_key={state_key}")
    params = int(count_trainable_parameters(model))
    if params > 500_000 and not bool(args.allow_large_model):
        raise SystemExit(f"CARD-Diff stage cap exceeded: {params} > 500000")
    log(f"params={params} cond_channels={cfg.cond_channels}")

    def set_base_frozen(freeze: bool) -> None:
        if not bool(args.use_gain_head):
            return
        for name, param in model.named_parameters():
            if name.startswith("gain_head"):
                param.requires_grad_(True)
            else:
                param.requires_grad_(not bool(freeze))

    base_frozen = bool(args.use_gain_head and int(args.freeze_base_updates) > 0)
    set_base_frozen(base_frozen)
    if base_frozen:
        log(f"gain calibration: frozen base residual network for first {int(args.freeze_base_updates)} updates")

    baseline_tables = {"train": baseline_metrics_table(train_arrays), "val": baseline_metrics_table(val_arrays)}
    residual_tables = {
        "train_iir": split_meta.get("train_iir_residual_stats", residual_stats(train_arrays["clean"], train_arrays["iir"])),
        "train_anchor": split_meta.get("train_anchor_residual_stats", residual_stats(train_arrays["clean"], train_arrays["anchor"])),
        "val_iir": split_meta.get("val_iir_residual_stats", residual_stats(val_arrays["clean"], val_arrays["iir"])),
        "val_anchor": split_meta.get("val_anchor_residual_stats", residual_stats(val_arrays["clean"], val_arrays["anchor"])),
    }
    log(
        "epoch0 val anchor_prd={anchor:.4f} iir_prd={iir:.4f} noisy_prd={noisy:.4f}".format(
            anchor=float(baseline_tables["val"]["anchor"]["prd"]),
            iir=float(baseline_tables["val"]["iir"]["prd"]),
            noisy=float(baseline_tables["val"]["noisy"]["prd"]),
        )
    )
    train_tensors = make_tensor_dict(train_arrays, device)
    runtime_assertions: Dict[str, object] = {"require_mps_tensors": bool(args.require_mps_tensors)}
    if bool(args.require_mps_tensors):
        assert_gen = torch.Generator(device=device)
        assert_gen.manual_seed(int(args.seed) + 100_003)
        assert_batch = next(iter_minibatches(train_tensors, min(int(args.batch_size), int(train_tensors["condition"].shape[0])), assert_gen))
        runtime_assertions["mps_tensor_placement"] = assert_mps_tensor_placement(
            model=model,
            tensors=train_tensors,
            batch=assert_batch,
            device=device,
        )
        log("MPS tensor placement assertion passed")
    train_eval_arrays = slice_card_arrays(train_arrays, int(args.train_eval_rows)) if int(args.train_eval_rows) > 0 else None
    val_cond_rows = int(val_arrays["condition"].shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed) + 17)
    history: List[Dict[str, object]] = []
    best_score = float("inf")
    best_payload: Dict[str, object] | None = None
    best_state: Dict[str, torch.Tensor] | None = None
    ema_state = clone_state(model) if bool(args.use_ema) else None
    ema_model: nn.Module | None = None
    if str(args.training_mode) == "consistency_flow":
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad_(False)
    update_count = 0
    stage_checkpoints = {
        int(x)
        for x in str(args.stage_checkpoints).split(",")
        if str(x).strip() and int(str(x).strip()) > 0
    }
    saved_stage_checkpoints: List[Dict[str, object]] = []

    def checkpoint_payload(state: Dict[str, torch.Tensor], payload_best: Dict[str, object]) -> Dict[str, object]:
        return {
            "model_state": state,
            "raw_model_state": clone_state(model),
            "model_state_kind": "ema" if ema_state is not None else "raw",
            "config": cfg.to_mapping(),
            "params": params,
            "candidate_names": list(CANDIDATE_NAMES),
            "condition_mode": str(args.condition_mode),
            "anchor_mode": str(train_arrays.get("anchor_mode", args.anchor_mode)),
            "anchor_weights": anchor_weights,
            "residual_stats": residual_tables,
            "fs": float(args.fs),
            "noise_version": str(args.noise_version),
            "npz": str(Path(args.npz).expanduser().resolve()),
            "npz_sha256": file_sha256(args.npz),
            "split": split_meta,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "data_evaluation": evaluation,
            "epoch0_baselines": baseline_tables,
            "best": payload_best,
            "sampler": {"steps": int(args.eval_steps), "k_shot": int(args.eval_k_shot), "start_mode": str(args.sampler_start), "sampler": str(args.sampler)},
            "endpoint": {
                "mode": str(args.endpoint_mode),
                "weight": float(args.endpoint_weight),
                "fraction": float(args.endpoint_fraction),
                "t_min": float(args.endpoint_t_min),
                "t_max": float(args.endpoint_t_max),
            },
            "training_objective": {
                "training_mode": str(args.training_mode),
                "input_norm": str(args.input_norm),
                "paired_noise_training": bool(args.paired_noise_training),
                "joint_noise_versions": bool(args.joint_noise_versions),
                "noise_remix_training": bool(args.noise_remix_training),
                "remix_fraction": float(args.remix_fraction),
                "remix_weight": float(args.remix_weight),
                "real_pair_fraction": float(args.real_pair_fraction),
                "paired_view_fraction": float(args.paired_view_fraction),
                "paired_consistency_weight": float(args.paired_consistency_weight),
                "view_consistency_weight": float(args.view_consistency_weight),
                "target_mode": canonical_target_mode(str(args.target_mode)),
                "target_lowrank_k": int(args.target_lowrank_k),
                "coeff_norm": str(args.coeff_norm),
                "coeff_loss_weight": float(args.coeff_loss_weight),
                "recon_from_coeff_loss_weight": float(args.recon_from_coeff_loss_weight),
                "local_loss_weight": float(args.local_loss_weight),
                "lowfreq_loss_weight": float(args.lowfreq_loss_weight),
                "local_amp_weight": float(args.local_amp_weight),
                "sigma_min": float(args.sigma_min),
                "sigma_max": float(args.sigma_max),
                "consistency_weight": float(args.consistency_weight),
                "anti_harm_weight": float(args.safety_weight),
                "tail_weight": float(args.tail_weight),
                "use_gain_head": bool(args.use_gain_head),
                "gain_mode": str(args.gain_mode),
                "gain_feature_mode": str(args.gain_feature_mode),
                "gain_init_bias": float(args.gain_init_bias),
                "gain_loss_weight": float(args.gain_loss_weight),
                "gain_entropy_weight": float(args.gain_entropy_weight),
                "gain_min_mean": float(args.gain_min_mean),
                "freeze_base_updates": int(args.freeze_base_updates),
                "posterior_train_k": int(args.posterior_train_k),
                "posterior_train_steps": int(args.posterior_train_steps),
                "posterior_tau": float(args.posterior_tau),
                "posterior_norm_mse_weight": float(args.posterior_norm_mse_weight),
                "posterior_eval_k": int(args.posterior_eval_k),
                "posterior_eval_steps": int(args.posterior_eval_steps),
                "posterior_eval_seed": int(args.posterior_eval_seed),
                "sample_bank_k_train": int(args.sample_bank_k_train),
                "variance_loss_weight": float(args.variance_loss_weight),
                "quantile_loss_weight": float(args.quantile_loss_weight),
                "mean_loss_weight": float(args.mean_loss_weight),
                "harm_loss_weight": float(args.harm_loss_weight),
                "variance_floor_weight": float(args.variance_floor_weight),
                "variance_target_mode": str(args.variance_target_mode),
            },
            "coefficient_target": split_meta.get("lowrank_coeff_target", {}),
            "hard_sampling": hard_sampling_meta,
            "runtime_assertions": runtime_assertions,
            "train_args": vars(args),
        }

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses: List[float] = []
        parts_acc: Dict[str, List[float]] = {}
        batches = iter_minibatches(train_tensors, int(args.batch_size), gen)
        for step in range(int(args.steps_per_epoch)):
            if int(args.max_updates) > 0 and update_count >= int(args.max_updates):
                break
            if bool(args.use_gain_head) and base_frozen and update_count >= int(args.freeze_base_updates):
                set_base_frozen(False)
                base_frozen = False
                log("gain calibration: unfroze base residual network")
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter_minibatches(train_tensors, int(args.batch_size), gen)
                batch = next(batches)
            opt.zero_grad(set_to_none=True)
            update_count += 1
            if int(args.warmup_updates) > 0:
                lr_scale = min(1.0, float(update_count) / float(args.warmup_updates))
                for group in opt.param_groups:
                    group["lr"] = float(args.lr) * lr_scale
            if bool(args.paired_noise_training or args.noise_remix_training or args.joint_noise_versions):
                loss, parts = twinnoise_loss(
                    model,
                    batch,
                    training_mode=str(args.training_mode),
                    ema_model=ema_model,
                    recon_weight=float(args.recon_weight),
                    cosine_weight=float(args.cosine_weight),
                    derivative_weight=float(args.derivative_weight),
                    second_derivative_weight=float(args.second_derivative_weight),
                    spectral_weight=float(args.spectral_weight),
                    band_spectral_weight=float(args.band_spectral_weight),
                    safety_weight=float(args.safety_weight),
                    endpoint_weight=float(args.endpoint_weight),
                    consistency_weight=float(args.consistency_weight),
                    endpoint_fraction=float(args.endpoint_fraction),
                    endpoint_t_min=float(args.endpoint_t_min),
                    endpoint_t_max=float(args.endpoint_t_max),
                    tail_weight=float(args.tail_weight),
                    coeff_loss_weight=float(args.coeff_loss_weight),
                    recon_from_coeff_loss_weight=float(args.recon_from_coeff_loss_weight),
                    local_loss_weight=float(args.local_loss_weight),
                    lowfreq_loss_weight=float(args.lowfreq_loss_weight),
                    local_amp_weight=float(args.local_amp_weight),
                    gain_loss_weight=float(args.gain_loss_weight),
                    gain_entropy_weight=float(args.gain_entropy_weight),
                    gain_min_mean=float(args.gain_min_mean),
                    posterior_train_k=int(args.posterior_train_k),
                    posterior_train_steps=int(args.posterior_train_steps),
                    posterior_tau=float(args.posterior_tau),
                    posterior_norm_mse_weight=float(args.posterior_norm_mse_weight),
                    sample_bank_k_train=int(args.sample_bank_k_train),
                    variance_loss_weight=float(args.variance_loss_weight),
                    quantile_loss_weight=float(args.quantile_loss_weight),
                    mean_loss_weight=float(args.mean_loss_weight),
                    harm_loss_weight=float(args.harm_loss_weight),
                    variance_floor_weight=float(args.variance_floor_weight),
                    variance_target_mode=str(args.variance_target_mode),
                    paired_noise_training=bool(args.paired_noise_training),
                    noise_remix_training=bool(args.noise_remix_training),
                    real_pair_fraction=float(args.real_pair_fraction),
                    paired_view_fraction=float(args.paired_view_fraction),
                    remix_fraction=float(args.remix_fraction),
                    remix_weight=float(args.remix_weight),
                    paired_consistency_weight=float(args.paired_consistency_weight),
                    view_consistency_weight=float(args.view_consistency_weight),
                )
            elif str(args.training_mode) == "endpoint_flow":
                loss, parts = bridge_loss(
                    model,
                    batch,
                    recon_weight=float(args.recon_weight),
                    cosine_weight=float(args.cosine_weight),
                    derivative_weight=float(args.derivative_weight),
                    second_derivative_weight=float(args.second_derivative_weight),
                    spectral_weight=float(args.spectral_weight),
                    band_spectral_weight=float(args.band_spectral_weight),
                    safety_weight=float(args.safety_weight),
                    endpoint_mode=str(args.endpoint_mode),
                    endpoint_weight=float(args.endpoint_weight),
                    endpoint_fraction=float(args.endpoint_fraction),
                    endpoint_t_min=float(args.endpoint_t_min),
                    endpoint_t_max=float(args.endpoint_t_max),
                )
            else:
                loss, parts = direct_residual_loss(
                    model,
                    batch,
                    training_mode=str(args.training_mode),
                    ema_model=ema_model,
                    recon_weight=float(args.recon_weight),
                    cosine_weight=float(args.cosine_weight),
                    derivative_weight=float(args.derivative_weight),
                    second_derivative_weight=float(args.second_derivative_weight),
                    spectral_weight=float(args.spectral_weight),
                    band_spectral_weight=float(args.band_spectral_weight),
                    safety_weight=float(args.safety_weight),
                    endpoint_weight=float(args.endpoint_weight),
                    consistency_weight=float(args.consistency_weight),
                    endpoint_fraction=float(args.endpoint_fraction),
                    endpoint_t_min=float(args.endpoint_t_min),
                    endpoint_t_max=float(args.endpoint_t_max),
                    tail_weight=float(args.tail_weight),
                    coeff_loss_weight=float(args.coeff_loss_weight),
                    recon_from_coeff_loss_weight=float(args.recon_from_coeff_loss_weight),
                    local_loss_weight=float(args.local_loss_weight),
                    lowfreq_loss_weight=float(args.lowfreq_loss_weight),
                    local_amp_weight=float(args.local_amp_weight),
                    gain_loss_weight=float(args.gain_loss_weight),
                    gain_entropy_weight=float(args.gain_entropy_weight),
                    gain_min_mean=float(args.gain_min_mean),
                    posterior_train_k=int(args.posterior_train_k),
                    posterior_train_steps=int(args.posterior_train_steps),
                    posterior_tau=float(args.posterior_tau),
                    posterior_norm_mse_weight=float(args.posterior_norm_mse_weight),
                    sample_bank_k_train=int(args.sample_bank_k_train),
                    variance_loss_weight=float(args.variance_loss_weight),
                    quantile_loss_weight=float(args.quantile_loss_weight),
                    mean_loss_weight=float(args.mean_loss_weight),
                    harm_loss_weight=float(args.harm_loss_weight),
                    variance_floor_weight=float(args.variance_floor_weight),
                    variance_target_mode=str(args.variance_target_mode),
                )
            loss.backward()
            if float(args.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            if ema_state is not None:
                update_ema_state(ema_state, model, decay=float(args.ema_decay))
            if ema_model is not None:
                update_ema_model(ema_model, model, decay=float(args.ema_decay))
            losses.append(float(loss.detach().cpu()))
            for key, value in parts.items():
                parts_acc.setdefault(key, []).append(float(value))

        restore_state = load_state_for_eval(model, ema_state) if ema_state is not None else None
        if str(args.training_mode) in {"posterior_estimator_finetune", "variance_preserving_vpred"}:
            pred, timing = predict_posterior_numpy(
                model,
                val_arrays,
                device=device,
                batch_size=int(args.eval_batch_size),
                steps=int(args.posterior_eval_steps),
                k_shot=int(args.posterior_eval_k),
                tau=float(args.posterior_tau),
                seed=int(args.posterior_eval_seed),
            )
        else:
            pred, timing = predict_numpy(
                model,
                val_arrays,
                device=device,
                batch_size=int(args.eval_batch_size),
                steps=int(args.eval_steps),
                k_shot=int(args.eval_k_shot),
                start_mode=str(args.sampler_start),
                sampler=str(args.sampler),
            )
        train_eval_metrics = None
        if train_eval_arrays is not None:
            if str(args.training_mode) in {"posterior_estimator_finetune", "variance_preserving_vpred"}:
                train_pred, train_timing = predict_posterior_numpy(
                    model,
                    train_eval_arrays,
                    device=device,
                    batch_size=int(args.eval_batch_size),
                    steps=int(args.posterior_eval_steps),
                    k_shot=int(args.posterior_eval_k),
                    tau=float(args.posterior_tau),
                    seed=int(args.posterior_eval_seed),
                )
            else:
                train_pred, train_timing = predict_numpy(
                    model,
                    train_eval_arrays,
                    device=device,
                    batch_size=int(args.eval_batch_size),
                    steps=int(args.eval_steps),
                    k_shot=int(args.eval_k_shot),
                    start_mode=str(args.sampler_start),
                    sampler=str(args.sampler),
                )
            train_eval_metrics = exact_metrics(train_eval_arrays["clean"], train_eval_arrays["noisy"], train_pred, iir=train_eval_arrays["iir"])
            train_eval_metrics.update(train_timing)
            train_eval_metrics["rows"] = int(train_eval_arrays["clean"].shape[0])
        if restore_state is not None:
            model.load_state_dict(restore_state)
        metrics = exact_metrics(val_arrays["clean"], val_arrays["noisy"], pred, iir=val_arrays["iir"])
        metrics.update(timing)
        metrics["rows"] = val_cond_rows
        score = validation_score(metrics)
        row = {
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)) if losses else None,
            "loss_parts": {key: float(np.mean(vals)) for key, vals in parts_acc.items()},
            "val_score": float(score),
            "val_metrics": metrics,
            "train_eval_metrics": train_eval_metrics,
            "updates": int(update_count),
        }
        history.append(row)
        train_piece = ""
        if train_eval_metrics is not None:
            train_piece = " train_prd={:.4f}".format(float(train_eval_metrics["prd"]))
        log(
            "epoch={epoch} updates={updates} loss={loss:.5f} val_score={score:.5f} prd={prd:.4f} cos={cos:.5f} snr+={snr:.3f}{train_piece}".format(
                epoch=epoch,
                updates=update_count,
                loss=float(row["train_loss"] or 0.0),
                score=float(score),
                prd=float(metrics["prd"]),
                cos=float(metrics["cosine"]),
                snr=float(metrics["snr_improvement"]),
                train_piece=train_piece,
            )
        )
        if score < best_score:
            best_score = float(score)
            best_state = copy.deepcopy(ema_state) if ema_state is not None else clone_state(model)
            best_payload = {"epoch": int(epoch), "score": float(score), "metrics": metrics}
            torch.save(checkpoint_payload(best_state, best_payload), model_dir / "model_best.pt")
        if int(update_count) in stage_checkpoints:
            stage_state = copy.deepcopy(ema_state) if ema_state is not None else clone_state(model)
            stage_payload = {"epoch": int(epoch), "score": float(score), "metrics": metrics}
            stage_ckpt = checkpoint_payload(stage_state, stage_payload)
            stage_ckpt["stage_checkpoint"] = {"updates": int(update_count), "epoch": int(epoch), "score": float(score), "selected_by_validation": False}
            stage_path = model_dir / f"model_update_{int(update_count)}.pt"
            torch.save(stage_ckpt, stage_path)
            saved_stage_checkpoints.append(
                {
                    "updates": int(update_count),
                    "epoch": int(epoch),
                    "path": str(stage_path.resolve()),
                    "score": float(score),
                    "metrics": metrics,
                }
            )
        if int(args.max_updates) > 0 and update_count >= int(args.max_updates):
            break

    if best_state is None or best_payload is None:
        raise RuntimeError("Training finished without producing a checkpoint")
    result = {
        "status": "ok",
        "run_name": run_name,
        "npz": str(Path(args.npz).expanduser().resolve()),
        "noise_version": str(args.noise_version),
        "checkpoint": str((model_dir / "model_best.pt").resolve()),
        "params": params,
        "config": cfg.to_mapping(),
        "candidate_names": list(CANDIDATE_NAMES),
        "condition_mode": str(args.condition_mode),
        "anchor_mode": str(train_arrays.get("anchor_mode", args.anchor_mode)),
        "anchor_weights": anchor_weights,
        "residual_stats": residual_tables,
        "split": split_meta,
        "epoch0_baselines": baseline_tables,
        "best": best_payload,
        "history": history,
        "data_evaluation": evaluation,
        "endpoint": {
            "mode": str(args.endpoint_mode),
            "weight": float(args.endpoint_weight),
            "fraction": float(args.endpoint_fraction),
            "t_min": float(args.endpoint_t_min),
            "t_max": float(args.endpoint_t_max),
        },
            "training_objective": {
                "training_mode": str(args.training_mode),
                "input_norm": str(args.input_norm),
                "paired_noise_training": bool(args.paired_noise_training),
                "joint_noise_versions": bool(args.joint_noise_versions),
                "noise_remix_training": bool(args.noise_remix_training),
                "remix_fraction": float(args.remix_fraction),
                "remix_weight": float(args.remix_weight),
                "real_pair_fraction": float(args.real_pair_fraction),
                "paired_view_fraction": float(args.paired_view_fraction),
                "paired_consistency_weight": float(args.paired_consistency_weight),
                "view_consistency_weight": float(args.view_consistency_weight),
                "target_mode": canonical_target_mode(str(args.target_mode)),
            "target_lowrank_k": int(args.target_lowrank_k),
            "coeff_norm": str(args.coeff_norm),
            "coeff_loss_weight": float(args.coeff_loss_weight),
            "recon_from_coeff_loss_weight": float(args.recon_from_coeff_loss_weight),
            "local_loss_weight": float(args.local_loss_weight),
            "lowfreq_loss_weight": float(args.lowfreq_loss_weight),
            "local_amp_weight": float(args.local_amp_weight),
            "sigma_min": float(args.sigma_min),
            "sigma_max": float(args.sigma_max),
            "consistency_weight": float(args.consistency_weight),
            "anti_harm_weight": float(args.safety_weight),
            "tail_weight": float(args.tail_weight),
            "use_gain_head": bool(args.use_gain_head),
            "gain_mode": str(args.gain_mode),
            "gain_feature_mode": str(args.gain_feature_mode),
            "gain_init_bias": float(args.gain_init_bias),
                "gain_loss_weight": float(args.gain_loss_weight),
                "gain_entropy_weight": float(args.gain_entropy_weight),
                "gain_min_mean": float(args.gain_min_mean),
                "freeze_base_updates": int(args.freeze_base_updates),
                "posterior_train_k": int(args.posterior_train_k),
                "posterior_train_steps": int(args.posterior_train_steps),
                "posterior_tau": float(args.posterior_tau),
                "posterior_norm_mse_weight": float(args.posterior_norm_mse_weight),
                "posterior_eval_k": int(args.posterior_eval_k),
                "posterior_eval_steps": int(args.posterior_eval_steps),
                "posterior_eval_seed": int(args.posterior_eval_seed),
                "sample_bank_k_train": int(args.sample_bank_k_train),
                "variance_loss_weight": float(args.variance_loss_weight),
                "quantile_loss_weight": float(args.quantile_loss_weight),
                "mean_loss_weight": float(args.mean_loss_weight),
                "harm_loss_weight": float(args.harm_loss_weight),
                "variance_floor_weight": float(args.variance_floor_weight),
                "variance_target_mode": str(args.variance_target_mode),
            },
        "coefficient_target": split_meta.get("lowrank_coeff_target", {}),
        "hard_sampling": hard_sampling_meta,
        "stage_checkpoints": saved_stage_checkpoints,
        "runtime_assertions": runtime_assertions,
        "test_rows_used_for_model_selection": False,
    }
    json_path = report_dir / "train_report.json"
    md_path = report_dir / "train_report.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    write_report_md(md_path, result)
    log(f"wrote {json_path} and {md_path}")
    print(json.dumps({"status": "ok", "checkpoint": result["checkpoint"], "params": params, "best": best_payload}, indent=2))


if __name__ == "__main__":
    main()
