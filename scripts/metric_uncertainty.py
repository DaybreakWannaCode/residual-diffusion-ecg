#!/usr/bin/env python3
from __future__ import annotations

from typing import Tuple

import numpy as np


def mean_ci95(values: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size <= 1:
        return float(np.mean(arr)) if arr.size else float("nan"), 0.0
    std = float(np.std(arr, ddof=1))
    return float(np.mean(arr)), float(1.96 * std / np.sqrt(arr.size))


def proportion_ci95(mask: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    if arr.size == 0:
        return float("nan"), float("nan")
    p = float(np.mean(arr))
    return p, float(1.96 * np.sqrt(max(p * (1.0 - p), 0.0) / arr.size))


def percentile_bootstrap_ci95(
    values: np.ndarray,
    percentile: float,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20260630,
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(np.percentile(arr, float(percentile)))
    if arr.size <= 1 or int(n_bootstrap) <= 0:
        return point, 0.0, 0.0
    rng = np.random.default_rng(int(seed))
    boot = np.empty((int(n_bootstrap),), dtype=np.float64)
    for i in range(int(n_bootstrap)):
        sample = arr[rng.integers(0, arr.size, size=arr.size)]
        boot[i] = np.percentile(sample, float(percentile))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(point - lo), float(hi - point)
