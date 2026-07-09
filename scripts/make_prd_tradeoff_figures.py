#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_io_and_metrics import per_sample_prd  # noqa: E402
from released_dataset_io import load_role_noise  # noqa: E402
from metric_uncertainty import mean_ci95  # noqa: E402
import plot_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "outputs/deepfilter_trackA_original_train_test_meta.npz"
FIG = ROOT / "outputs/manuscript_residual_diffusion_ecg/figures"

COLORS = {"O2 (ours)": "#1f78b4", "DeScoD shot5": "#e66101", "FIR proxy": "#7f7f7f", "IIR": "#999999", "DeepFilter": "#33a02c", "FCN-DAE": "#6a3d9a", "TCDAE": "#1b9e77", "DRNN": "#b15928"}


def combined_prd(p1: str, p2: str, cc: np.ndarray) -> tuple[float, float]:
    a = np.load(p1).astype(np.float32)
    b = np.load(p2).astype(np.float32)
    return mean_ci95(per_sample_prd(cc, np.concatenate([a, b])))


def is_ours(label: str) -> bool:
    return "ours" in label


def scatter_tradeoff(pts, xkey: str, xlabel: str, title: str, path: Path) -> None:
    pts = sorted(pts, key=lambda p: p["prd"])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for p in pts:
        ours = is_ours(p["label"])
        ax.errorbar(
            p[xkey],
            p["prd"],
            yerr=p.get("prd_ci95", 0.0),
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=3,
            zorder=2,
        )
        ax.scatter(p[xkey], p["prd"], s=380 if ours else 120, marker="*" if ours else "o",
                   color=COLORS.get(p["label"], "#333333"), edgecolor="black", linewidth=0.9, zorder=3)
    handles = [Line2D([0], [0], marker="*" if is_ours(p["label"]) else "o", linestyle="",
                      markersize=16 if is_ours(p["label"]) else 9, markerfacecolor=COLORS.get(p["label"], "#333333"),
                      markeredgecolor="black", markeredgewidth=0.8, label=f"{p['label']} — {p['prd']:.1f} PRD") for p in pts]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), title="Method — combined PRD", alignment="left", borderaxespad=0.0)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Combined PRD (lower is better)")
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.35, linewidth=0.6)
    ax.grid(True, which="minor", alpha=0.15, linewidth=0.4)
    ax.margins(x=0.14, y=0.14)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    plot_style.apply()
    c1 = load_role_noise(NPZ, "test", 1)["clean"]
    c2 = load_role_noise(NPZ, "test", 2)["clean"]
    cc = np.concatenate([c1, c2])

    rows = [
        ("O2 (ours)", 345409, 0.9207, "outputs/o2_released_test/predictions_o2_nv1.npy", "outputs/o2_released_test/predictions_o2_nv2.npy"),
        ("DeScoD shot5", 1926321, 28.6332, "outputs/released_test_descod_reference/descod_predictions_nv1_shot5.npy", "outputs/released_test_descod_reference/descod_predictions_nv2_shot5.npy"),
        ("FIR proxy", 0, 0.1348, "outputs/released_test_fir_proxy/fir_predictions_nv1.npy", "outputs/released_test_fir_proxy/fir_predictions_nv2.npy"),
        ("IIR", 0, 0.05, "outputs/o2_released_test/predictions_iir_nv1.npy", "outputs/o2_released_test/predictions_iir_nv2.npy"),
        ("DeepFilter", 68719, 0.0634, "outputs/released_test_deepfilter_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_deepfilter_reference/deepfilter_predictions_nv2.npy"),
        ("FCN-DAE", 80223, 0.0326, "outputs/released_test_fcndae_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_fcndae_reference/deepfilter_predictions_nv2.npy"),
        ("TCDAE", 1001985, 0.1452, "outputs/released_test_tcdae_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_tcdae_reference/deepfilter_predictions_nv2.npy"),
        ("DRNN", 25537, 0.0311, "outputs/released_test_drnn_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_drnn_reference/deepfilter_predictions_nv2.npy"),
    ]

    pts = []
    for label, params, lat, p1, p2 in rows:
        if not (ROOT / p1).exists() or not (ROOT / p2).exists():
            print(f"skip {label}: predictions not found yet")
            continue
        prd, prd_ci = combined_prd(str(ROOT / p1), str(ROOT / p2), cc)
        pts.append({"label": label, "params": params, "lat": lat, "prd": prd, "prd_ci95": prd_ci})
        print(f"{label:14s} PRD={prd:.3f} +/- {prd_ci:.3f} params={params:,} lat={lat}")

    FIG.mkdir(parents=True, exist_ok=True)
    params_pts = [p for p in pts if p["params"] and p["params"] > 0]
    scatter_tradeoff(params_pts, "params", "Parameters (log scale)", "Quality vs. model size (released test)", FIG / "fig_prd_vs_params.png")
    scatter_tradeoff(pts, "lat", "Inference latency ms / 512-beat window (log scale)", "Quality vs. inference latency (released test)", FIG / "fig_prd_vs_latency.png")
    print("wrote fig_prd_vs_params.png, fig_prd_vs_latency.png")


if __name__ == "__main__":
    main()
