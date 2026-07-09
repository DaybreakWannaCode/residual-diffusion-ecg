#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from make_paper_tables_and_figures import COLORS, FIG, METHODS, NPZ, ROOT, save_bar
from metric_uncertainty import mean_ci95
from result_io_and_metrics import per_sample_prd
import plot_style


def per_sample_cosine(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    c = np.asarray(clean, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    return np.sum(c * p, axis=1) / (np.sqrt(np.sum(c**2, axis=1) * np.sum(p**2, axis=1)) + 1e-12)


def per_sample_ssd(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.sum((np.asarray(pred, dtype=np.float64) - np.asarray(clean, dtype=np.float64)) ** 2, axis=1)


def per_sample_mad(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.max(np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(clean, dtype=np.float64)), axis=1)


def per_sample_snr_improvement(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> np.ndarray:
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noisy, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    snr_in = 10.0 * np.log10((np.sum(c**2, axis=1) + 1e-12) / (np.sum((n - c) ** 2, axis=1) + 1e-12))
    snr_out = 10.0 * np.log10((np.sum(c**2, axis=1) + 1e-12) / (np.sum((p - c) ** 2, axis=1) + 1e-12))
    return snr_out - snr_in


def main() -> None:
    plot_style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    npz = np.load(NPZ, allow_pickle=True)
    clean = np.asarray(npz["test_clean"], dtype=np.float32)
    noisy = np.asarray(npz["test_noisy"], dtype=np.float32)
    cc = np.concatenate([clean, clean], axis=0)
    nn = np.concatenate([noisy[0], noisy[1]], axis=0)

    preds = {}
    for label, p1, p2 in METHODS:
        a, b = ROOT / p1, ROOT / p2
        if not a.exists() or not b.exists():
            print(f"skip {label}: predictions missing")
            continue
        preds[label] = np.concatenate([np.load(a).astype(np.float32), np.load(b).astype(np.float32)], axis=0)
    labels = [l for l, _, _ in METHODS if l in preds]

    snr_stats = {l: mean_ci95(per_sample_snr_improvement(cc, nn, preds[l])) for l in labels}
    cos_stats = {l: mean_ci95(per_sample_cosine(cc, preds[l])) for l in labels}
    ssd_stats = {l: mean_ci95(per_sample_ssd(cc, preds[l])) for l in labels}
    mad_stats = {l: mean_ci95(per_sample_mad(cc, preds[l])) for l in labels}

    save_bar(FIG / "fig_snr_improvement_comparison.png", labels,
             [snr_stats[l][0] for l in labels],
             "SNR improvement (dB)", "Combined SNR improvement on released test set",
             errors=[snr_stats[l][1] for l in labels])
    save_bar(FIG / "fig_cosine_comparison.png", labels,
             [cos_stats[l][0] for l in labels],
             "Cosine similarity", "Combined cosine similarity on released test set", ylim=(0.6, 1.0),
             errors=[cos_stats[l][1] for l in labels])
    save_bar(FIG / "fig_ssd_comparison.png", labels,
             [ssd_stats[l][0] for l in labels],
             "SSD", "Combined sum of squared differences on released test set",
             errors=[ssd_stats[l][1] for l in labels])
    save_bar(FIG / "fig_mad_comparison.png", labels,
             [mad_stats[l][0] for l in labels],
             "MAD", "Combined max absolute difference on released test set",
             errors=[mad_stats[l][1] for l in labels])

    print("methods:", labels)
    for l in labels:
        print(f"  {l:14s} snr_imp={per_sample_snr_improvement(cc, nn, preds[l]).mean():7.3f} "
              f"cos={per_sample_cosine(cc, preds[l]).mean():.4f} "
              f"ssd={per_sample_ssd(cc, preds[l]).mean():.4f} "
              f"mad={per_sample_mad(cc, preds[l]).mean():.4f}")


if __name__ == "__main__":
    main()
