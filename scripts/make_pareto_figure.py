#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_io_and_metrics import per_sample_prd  # noqa: E402
from released_dataset_io import load_role_noise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "outputs/deepfilter_trackA_original_train_test_meta.npz"
FIG = ROOT / "outputs/manuscript_residual_diffusion_ecg/figures"


def combined_prd(p1: str, p2: str, cc: np.ndarray) -> float:
    a = np.load(p1).astype(np.float32)
    b = np.load(p2).astype(np.float32)
    return float(per_sample_prd(cc, np.concatenate([a, b])).mean())


def main() -> None:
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
        prd = combined_prd(str(ROOT / p1), str(ROOT / p2), cc)
        pts.append({"label": label, "params": params, "lat": lat, "prd": prd})
        print(f"{label:14s} PRD={prd:.3f} params={params:,} lat={lat}")

    FIG.mkdir(parents=True, exist_ok=True)
    colors = {"O2 (ours)": "#1f78b4", "DeScoD shot5": "#e66101", "FIR proxy": "#7f7f7f", "IIR": "#999999", "DeepFilter": "#33a02c", "FCN-DAE": "#6a3d9a", "TCDAE": "#1b9e77", "DRNN": "#b15928"}

    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=180)
    for p in pts:
        if p["params"] and p["params"] > 0:
            ax.scatter(p["params"], p["prd"], s=90, color=colors.get(p["label"], "#333"), edgecolor="black", zorder=3)
            ax.annotate(f"{p['label']}\n{p['prd']:.1f} PRD", (p["params"], p["prd"]), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Combined PRD (lower is better)")
    ax.set_title("Quality vs. model size (released test)")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pareto_params.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=180)
    for p in pts:
        if p["lat"]:
            ax.scatter(p["lat"], p["prd"], s=90, color=colors.get(p["label"], "#333"), edgecolor="black", zorder=3)
            ax.annotate(f"{p['label']}\n{p['prd']:.1f} PRD", (p["lat"], p["prd"]), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Inference latency ms / 512-beat window (log scale)")
    ax.set_ylabel("Combined PRD (lower is better)")
    ax.set_title("Quality vs. inference latency (released test)")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pareto_latency.png")
    plt.close(fig)
    print("wrote fig_pareto_params.png, fig_pareto_latency.png")


if __name__ == "__main__":
    main()
