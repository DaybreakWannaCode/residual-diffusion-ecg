#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=180)
    y = np.arange(len(order))
    ax.barh(y, deltas, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[v] for v in order], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Δ single-step PRD vs baseline (positive = worse)")
    ax.set_title("O2 component ablations (equal 8k-update budget)")
    ax.grid(axis="x", alpha=0.25)
    for i, d in enumerate(deltas):
        ax.text(d + (0.15 if d >= 0 else -0.15), i, f"{d:+.1f}", va="center", ha="left" if d >= 0 else "right", fontsize=8)
    ax.invert_yaxis()
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    plt.close(fig)
    print("wrote", FIG.name, "| deltas:", {v: round(d, 2) for v, d in zip(order, deltas)})


if __name__ == "__main__":
    main()
