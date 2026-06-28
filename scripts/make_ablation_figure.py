#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "outputs/o2_ablations/ablation_summary.json"
FIG = ROOT / "outputs/manuscript_residual_diffusion_ecg/figures/fig_ablations.png"

LABELS = {
    "no_anchor": "remove anchor",
    "flow_mse_only": "remove aux losses",
    "no_multiprior": "remove multi-prior cond.",
    "vpred_bridge": "flow → vpred",
    "no_dct_head": "remove DCT head",
    "no_endpoint": "remove endpoint",
    "endpoint_simple": "endpoint → simple",
}


def main() -> None:
    res = {r["variant"]: r for r in json.loads(SUMMARY.read_text())["results"] if r.get("status") == "ok"}
    base = res["baseline"]["val_prd_step1"]
    order = [v for v in LABELS if v in res]
    deltas = [res[v]["val_prd_step1"] - base for v in order]
    colors = ["#d62728" if d > 0 else "#2ca02c" for d in deltas]

    plot_style.apply()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(order))
    ax.barh(y, deltas, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[v] for v in order])
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Δ single-step PRD vs baseline (positive = worse)")
    ax.set_title("O2 component ablations (equal 8k-update budget)")
    ax.grid(axis="x", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    lo, hi = min(deltas + [0.0]), max(deltas + [0.0])
    pad = 0.16 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    for i, d in enumerate(deltas):
        ax.text(d + (pad * 0.18 if d >= 0 else -pad * 0.18), i, f"{d:+.1f}", va="center", ha="left" if d >= 0 else "right", fontsize=8.5)
    ax.invert_yaxis()
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    plt.close(fig)
    print("wrote", FIG.name, "| deltas:", {v: round(d, 2) for v, d in zip(order, deltas)})


if __name__ == "__main__":
    main()
