#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from result_io_and_metrics import per_sample_prd
    import plot_style
except ImportError:  # pragma: no cover
    from .result_io_and_metrics import per_sample_prd
    from . import plot_style


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_ID = "runpod_5090_o2_retrain_ablation_20260630"
DEFAULT_METHODS = [
    ("Full O2", "full_o2"),
    ("Supervised residual", "ablation1_supervised_residual"),
    ("Train-convex anchor", "ablation2_train_convex_anchor"),
]
COLORS = ["#1f78b4", "#33a02c", "#e66101", "#6a3d9a", "#7f7f7f", "#b15928"]


def parse_method(text: str) -> Tuple[str, str]:
    if ":" not in str(text):
        raise ValueError(f"--method must be LABEL:DIR, got {text!r}")
    label, directory = str(text).split(":", 1)
    label = label.strip()
    directory = directory.strip()
    if not label or not directory:
        raise ValueError(f"--method must be LABEL:DIR, got {text!r}")
    return label, directory


def ci95(values: np.ndarray) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size <= 1:
        return float(np.mean(arr)), 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    sem = float(std / np.sqrt(arr.size))
    return mean, std, sem, float(1.96 * sem)


def binary_ci95(mask: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    if arr.size == 0:
        return float("nan"), float("nan")
    p = float(np.mean(arr))
    return p, float(1.96 * np.sqrt(max(p * (1.0 - p), 0.0) / arr.size))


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


def load_prediction_pair(run_dir: Path) -> np.ndarray:
    paths = [run_dir / "predictions_nv1.npy", run_dir / "predictions_nv2.npy"]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing prediction files: {missing}")
    return np.concatenate([np.load(path).astype(np.float32) for path in paths], axis=0)


def summarize_method(label: str, run_dir: Path, clean: np.ndarray, noisy: np.ndarray) -> Dict[str, Any]:
    pred = load_prediction_pair(run_dir)
    if pred.shape != clean.shape:
        raise ValueError(f"{label}: prediction shape {pred.shape} does not match clean shape {clean.shape}")

    prd = per_sample_prd(clean, pred)
    cosine = per_sample_cosine(clean, pred)
    ssd = per_sample_ssd(clean, pred)
    mad = per_sample_mad(clean, pred)
    snr = per_sample_snr_improvement(clean, noisy, pred)
    noisy_prd = per_sample_prd(clean, noisy)
    worse_noisy, worse_noisy_ci = binary_ci95(prd > noisy_prd)

    metric_vectors = {
        "prd": prd,
        "cosine": cosine,
        "ssd": ssd,
        "mad": mad,
        "snr_improvement": snr,
    }
    row: Dict[str, Any] = {
        "method": label,
        "run_dir": str(run_dir),
        "n_windows": int(prd.size),
        "worse_noisy": worse_noisy,
        "worse_noisy_ci95": worse_noisy_ci,
        "p50_prd": float(np.percentile(prd, 50)),
        "p90_prd": float(np.percentile(prd, 90)),
        "p95_prd": float(np.percentile(prd, 95)),
        "p99_prd": float(np.percentile(prd, 99)),
    }
    for key, values in metric_vectors.items():
        mean, std, sem, ci = ci95(values)
        row[key] = mean
        row[f"{key}_std"] = std
        row[f"{key}_sem"] = sem
        row[f"{key}_ci95"] = ci
    return row


def write_markdown(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# O2 Ablation Combined Metrics",
        "",
        "Bars in the generated figures show released-test NV1+NV2 means. Error bars show 95% confidence intervals of the mean across windows.",
        "",
        "| method | n | PRD | PRD 95% CI | cosine | cosine 95% CI | SSD | SSD 95% CI | MAD | MAD 95% CI | SNR+ | SNR+ 95% CI | worse noisy | p95 PRD | p99 PRD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['n_windows']} | {row['prd']:.4f} | {row['prd_ci95']:.4f} | "
            f"{row['cosine']:.6f} | {row['cosine_ci95']:.6f} | {row['ssd']:.4f} | {row['ssd_ci95']:.4f} | "
            f"{row['mad']:.4f} | {row['mad_ci95']:.4f} | {row['snr_improvement']:.4f} | {row['snr_improvement_ci95']:.4f} | "
            f"{row['worse_noisy']:.4f} | {row['p95_prd']:.4f} | {row['p99_prd']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_prd_plot(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    labels = [str(row["method"]) for row in rows]
    values = [float(row["prd"]) for row in rows]
    errors = [float(row["prd_ci95"]) for row in rows]
    colors = [COLORS[i % len(COLORS)] for i in range(len(rows))]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    x = np.arange(len(rows))
    bars = ax.bar(
        x,
        values,
        yerr=errors,
        capsize=5,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "capthick": 1.2},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Combined PRD")
    ax.set_title("O2 Ablation Comparison on Released Test Set")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    top = max(v + e for v, e in zip(values, errors))
    ax.set_ylim(0, top * 1.16 if top > 0 else 1.0)
    for bar, value, err in zip(bars, values, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + err + top * 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_all_metrics_plot(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    labels = [str(row["method"]) for row in rows]
    colors = [COLORS[i % len(COLORS)] for i in range(len(rows))]
    metric_specs = [
        ("prd", "PRD", "lower"),
        ("cosine", "Cosine", "higher"),
        ("ssd", "SSD", "lower"),
        ("mad", "MAD", "lower"),
        ("snr_improvement", "SNR+", "higher"),
        ("worse_noisy", "Worse than noisy", "lower"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), dpi=180)
    axes = axes.ravel()
    x = np.arange(len(rows))
    for ax, (key, title, direction) in zip(axes, metric_specs):
        values = [float(row[key]) for row in rows]
        if key == "worse_noisy":
            errors = [float(row["worse_noisy_ci95"]) for row in rows]
        else:
            errors = [float(row[f"{key}_ci95"]) for row in rows]
        bars = ax.bar(
            x,
            values,
            yerr=errors,
            capsize=4,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "capthick": 1.0},
        )
        ax.set_title(f"{title} ({direction})")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        top = max((v + e for v, e in zip(values, errors)), default=0.0)
        if top > 0:
            ax.set_ylim(0, top * 1.18)
        for bar, value, err in zip(bars, values, errors):
            text = f"{value:.3f}" if key in {"cosine", "worse_noisy"} else f"{value:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + err + (top * 0.02 if top > 0 else 0.01),
                text,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    fig.suptitle("O2 Ablation Metrics on Released Test Set", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize O2 ablation predictions with combined released-test metrics and CI error bars.")
    p.add_argument("--exp_id", default=DEFAULT_EXP_ID)
    p.add_argument("--out_root", default="", help="Defaults to outputs/<exp_id>.")
    p.add_argument("--npz", default="outputs/deepfilter_trackA_original_train_test_meta.npz")
    p.add_argument("--method", action="append", default=[], help="Add method as LABEL:DIR, where DIR is under --out_root unless absolute.")
    args = p.parse_args()

    plot_style.apply()
    out_root = Path(args.out_root) if args.out_root else ROOT / "outputs" / str(args.exp_id)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    methods = [parse_method(item) for item in args.method] if args.method else DEFAULT_METHODS

    npz = np.load(ROOT / args.npz if not Path(args.npz).is_absolute() else args.npz, allow_pickle=True)
    clean = np.asarray(npz["test_clean"], dtype=np.float32)
    noisy = np.asarray(npz["test_noisy"], dtype=np.float32)
    combined_clean = np.concatenate([clean, clean], axis=0)
    combined_noisy = np.concatenate([noisy[0], noisy[1]], axis=0)

    rows: List[Dict[str, Any]] = []
    for label, directory in methods:
        run_dir = Path(directory)
        if not run_dir.is_absolute():
            run_dir = out_root / run_dir
        if not run_dir.exists():
            print(f"skip {label}: missing directory {run_dir}")
            continue
        rows.append(summarize_method(label, run_dir, combined_clean, combined_noisy))
    if not rows:
        raise SystemExit("No methods had complete prediction files.")

    summary_dir = out_root / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    json_path = summary_dir / "combined_metrics_summary_with_errorbars.json"
    md_path = summary_dir / "combined_metrics_summary_with_errorbars.md"
    prd_path = summary_dir / "combined_prd_bar_ci95.png"
    all_path = summary_dir / "combined_all_metrics_bar_ci95.png"

    json_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(md_path, rows)
    save_prd_plot(prd_path, rows)
    save_all_metrics_plot(all_path, rows)

    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {prd_path}")
    print(f"wrote {all_path}")
    for row in rows:
        print(f"{row['method']}: PRD={row['prd']:.4f} +/- {row['prd_ci95']:.4f} 95% CI")


if __name__ == "__main__":
    main()
