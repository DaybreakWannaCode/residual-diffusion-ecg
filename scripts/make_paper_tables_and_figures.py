#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from result_io_and_metrics import per_sample_prd
from released_dataset_io import load_role_noise
from metric_uncertainty import mean_ci95, percentile_bootstrap_ci95, proportion_ci95
import plot_style


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/manuscript_residual_diffusion_ecg"
FIG = OUT / "figures"
TAB = OUT / "tables"
NPZ = ROOT / "outputs/deepfilter_trackA_original_train_test_meta.npz"

METHODS: List[Tuple[str, str, str]] = [
    ("O2 (ours)", "outputs/o2_released_test/predictions_o2_nv1.npy", "outputs/o2_released_test/predictions_o2_nv2.npy"),
    ("DeScoD shot1", "outputs/released_test_descod_reference/descod_predictions_nv1_shot1.npy", "outputs/released_test_descod_reference/descod_predictions_nv2_shot1.npy"),
    ("DeScoD shot3", "outputs/released_test_descod_reference/descod_predictions_nv1_shot3.npy", "outputs/released_test_descod_reference/descod_predictions_nv2_shot3.npy"),
    ("DeScoD shot5", "outputs/released_test_descod_reference/descod_predictions_nv1_shot5.npy", "outputs/released_test_descod_reference/descod_predictions_nv2_shot5.npy"),
    ("DeepFilter", "outputs/released_test_deepfilter_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_deepfilter_reference/deepfilter_predictions_nv2.npy"),
    ("FCN-DAE", "outputs/released_test_fcndae_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_fcndae_reference/deepfilter_predictions_nv2.npy"),
    ("TCDAE", "outputs/released_test_tcdae_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_tcdae_reference/deepfilter_predictions_nv2.npy"),
    ("DRNN", "outputs/released_test_drnn_reference/deepfilter_predictions_nv1.npy", "outputs/released_test_drnn_reference/deepfilter_predictions_nv2.npy"),
    ("IIR filter", "outputs/o2_released_test/predictions_iir_nv1.npy", "outputs/o2_released_test/predictions_iir_nv2.npy"),
    ("FIR proxy", "outputs/released_test_fir_proxy/fir_predictions_nv1.npy", "outputs/released_test_fir_proxy/fir_predictions_nv2.npy"),
]

COLORS = {
    "O2 (ours)": "#1f78b4", "DeScoD shot1": "#fdbf6f", "DeScoD shot3": "#fb9a44",
    "DeScoD shot5": "#e66101", "DeepFilter": "#33a02c", "FCN-DAE": "#6a3d9a",
    "TCDAE": "#1b9e77", "DRNN": "#b15928", "IIR filter": "#999999", "FIR proxy": "#7f7f7f",
}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def per_window_prd_by_method(cc: np.ndarray) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for label, p1, p2 in METHODS:
        a, b = ROOT / p1, ROOT / p2
        if not a.exists() or not b.exists():
            print(f"skip {label}: predictions missing")
            continue
        pred = np.concatenate([np.load(a).astype(np.float32), np.load(b).astype(np.float32)], axis=0)
        out[label] = per_sample_prd(cc, pred)
    return out


def save_bar(
    path: Path,
    labels: List[str],
    values: List[float],
    ylabel: str,
    title: str,
    ylim: Tuple[float, float] | None = None,
    errors: List[float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=180)
    x = np.arange(len(labels))
    ax.bar(
        x,
        values,
        yerr=errors,
        capsize=4 if errors is not None else 0,
        color=[COLORS.get(l, "#7fb3d5") for l in labels],
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 1.0, "capthick": 1.0},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        top = max(v + (errors[i] if errors is not None else 0.0) for i, v in enumerate(values))
        ax.set_ylim(0, top * 1.16 if top > 0 else 1.0)
    span = (ylim[1] - ylim[0]) if ylim is not None else max(values)
    for i, v in enumerate(values):
        e = errors[i] if errors is not None else 0.0
        ax.text(i, v + e + span * 0.02, f"{v:.2f}" if v > 1 else f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def tail_plot(path: Path, prd: Dict[str, np.ndarray], labels: List[str]) -> None:
    labels = [l for l in labels if l in prd]
    p95_rows = [percentile_bootstrap_ci95(prd[l], 95, seed=20260630 + i) for i, l in enumerate(labels)]
    p99_rows = [percentile_bootstrap_ci95(prd[l], 99, seed=20260730 + i) for i, l in enumerate(labels)]
    p95 = [row[0] for row in p95_rows]
    p99 = [row[0] for row in p99_rows]
    p95_err = np.asarray([[row[1] for row in p95_rows], [row[2] for row in p95_rows]], dtype=np.float64)
    p99_err = np.asarray([[row[1] for row in p99_rows], [row[2] for row in p99_rows]], dtype=np.float64)
    x = np.arange(len(labels)); width = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - width / 2, p95, width, yerr=p95_err, capsize=3, label="p95", color="#6aaed6", edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 0.9, "capthick": 0.9})
    ax.bar(x + width / 2, p99, width, yerr=p99_err, capsize=3, label="p99", color="#f0a35e", edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 0.9, "capthick": 0.9})
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("PRD percentile value")
    ax.set_title("Tail PRD on released test set")
    ax.grid(axis="y", alpha=0.35, linewidth=0.6); ax.set_axisbelow(True); ax.legend()
    top = max(v + e for v, e in zip(p99, p99_err[1])) * 1.14
    ax.set_ylim(0, top)
    for xpos, vals in [(x - width / 2, p95), (x + width / 2, p99)]:
        for i, v in enumerate(vals):
            ax.text(xpos[i], v + top * 0.012, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def load_released_arrays() -> Dict[str, np.ndarray]:
    npz = np.load(NPZ, allow_pickle=True)
    o2 = ROOT / "outputs/o2_released_test"
    de = ROOT / "outputs/released_test_descod_reference"
    return {
        "clean": np.asarray(npz["test_clean"], dtype=np.float32),
        "noisy1": np.asarray(npz["test_noisy"], dtype=np.float32)[0],
        "noisy2": np.asarray(npz["test_noisy"], dtype=np.float32)[1],
        "iir1": np.load(o2 / "predictions_iir_nv1.npy").astype(np.float32),
        "iir2": np.load(o2 / "predictions_iir_nv2.npy").astype(np.float32),
        "o2_1": np.load(o2 / "predictions_o2_nv1.npy").astype(np.float32),
        "o2_2": np.load(o2 / "predictions_o2_nv2.npy").astype(np.float32),
        "descod1": np.load(de / "descod_predictions_nv1_shot5.npy").astype(np.float32),
        "descod2": np.load(de / "descod_predictions_nv2_shot5.npy").astype(np.float32),
    }


def choose_examples(arr: Dict[str, np.ndarray]) -> List[Tuple[str, int, int]]:
    return [("Baseline-drift example", 1, 2755), ("QRS-complex example", 1, 884), ("Tail-error example", 2, 3067)]


def panel_data(arr: Dict[str, np.ndarray], nv: int, row: int) -> Dict[str, np.ndarray]:
    s = "1" if nv == 1 else "2"
    return {"clean": arr["clean"][row], "noisy": arr[f"noisy{s}"][row], "IIR": arr[f"iir{s}"][row],
            "O2": arr[f"o2_{s}"][row], "DeScoD shot5": arr[f"descod{s}"][row]}


def morphology_panel(path: Path) -> Dict[str, Any]:
    arr = load_released_arrays()
    examples = choose_examples(arr)
    t = np.arange(512)
    fig, axes = plt.subplots(len(examples), 2, figsize=(11.0, 8.5), dpi=170, sharex=True)
    metadata: Dict[str, Any] = {"examples": []}
    for r, (label, nv, row) in enumerate(examples):
        data = panel_data(arr, nv, row)
        ax = axes[r, 0]
        clean = data["clean"][None, :]
        o2_prd = float(per_sample_prd(clean, data["O2"][None, :])[0])
        descod_prd = float(per_sample_prd(clean, data["DeScoD shot5"][None, :])[0])
        ax.plot(t, data["noisy"], color="#c7c7c7", linewidth=0.7, alpha=0.45, label="Noisy")
        ax.plot(t, data["clean"], color="black", linewidth=1.5, label="Clean")
        ax.plot(t, data["O2"], color="#1f78b4", linewidth=1.2, label="O2")
        ax.plot(t, data["DeScoD shot5"], color="#e66101", linewidth=1.2, label="DeScoD shot5")
        focus = np.concatenate([data["clean"], data["O2"], data["DeScoD shot5"]])
        pad = max(0.05, 0.12 * (float(np.max(focus)) - float(np.min(focus))))
        ax.set_ylim(float(np.min(focus)) - pad, float(np.max(focus)) + pad)
        ax.set_title(f"{label}, noise {nv}: O2 PRD {o2_prd:.1f}; DeScoD PRD {descod_prd:.1f}")
        ax.set_ylabel("Amplitude"); ax.grid(alpha=0.2)
        if r == 0:
            ax.legend(ncol=3, fontsize=8, frameon=False)
        ax2 = axes[r, 1]
        ax2.plot(t, data["O2"] - data["clean"], color="#1f78b4", linewidth=1.0, label="O2 error")
        ax2.plot(t, data["DeScoD shot5"] - data["clean"], color="#e66101", linewidth=1.0, label="DeScoD error")
        ax2.axhline(0.0, color="black", linewidth=0.5); ax2.set_title("Error relative to clean signal"); ax2.grid(alpha=0.2)
        if r == 0:
            ax2.legend(fontsize=8, frameon=False)
        metadata["examples"].append({"label": label, "noise_version": nv, "row": row, "o2_prd": o2_prd, "descod_shot5_prd": descod_prd, "prd_gain": descod_prd - o2_prd})
    axes[-1, 0].set_xlabel("Sample index"); axes[-1, 1].set_xlabel("Sample index")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return metadata


def main() -> None:
    plot_style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    npz = np.load(NPZ, allow_pickle=True)
    clean = np.asarray(npz["test_clean"], dtype=np.float32)
    cc = np.concatenate([clean, clean], axis=0)
    prd = per_window_prd_by_method(cc)
    labels = [l for l, _, _ in METHODS if l in prd]

    prd_stats = {l: mean_ci95(prd[l]) for l in labels}
    save_bar(FIG / "fig_prd_comparison.png", labels, [prd_stats[l][0] for l in labels],
             "PRD", "Combined PRD on released test set", errors=[prd_stats[l][1] for l in labels])

    iir = prd.get("IIR filter")
    harm_labels = [l for l in labels if l not in ("IIR filter",)]
    if iir is not None:
        harm_stats = {l: proportion_ci95(prd[l] > iir) for l in harm_labels}
        save_bar(FIG / "fig_harm_rate_vs_iir.png", harm_labels,
                 [harm_stats[l][0] for l in harm_labels],
                 "Harm rate (fraction worse than IIR)", "Per-window harm rate vs IIR on released test set",
                 errors=[harm_stats[l][1] for l in harm_labels])

    tail_plot(FIG / "fig_tail_prd_comparison.png", prd, ["O2 (ours)", "DeScoD shot5", "TCDAE", "DeepFilter", "FCN-DAE"])

    metadata = morphology_panel(FIG / "fig_morphology_examples.png")
    write_json(FIG / "figure_metadata.json", metadata)

    table = {l: {"combined_prd": prd_stats[l][0], "combined_prd_ci95": prd_stats[l][1], "p95": float(np.percentile(prd[l], 95)),
                 "p99": float(np.percentile(prd[l], 99)),
                 "harm_rate_vs_iir": (harm_stats[l][0] if iir is not None and l in harm_stats else None),
                 "harm_rate_vs_iir_ci95": (harm_stats[l][1] if iir is not None and l in harm_stats else None)} for l in labels}
    write_json(TAB / "released_test_metrics.json", table)
    md = ["# Released-test metrics (computed from predictions, shared metric)", "",
          "| method | combined PRD | PRD 95% CI | p95 | p99 | harm rate vs IIR | harm 95% CI |", "|---|---:|---:|---:|---:|---:|---:|"]
    for l in labels:
        t = table[l]
        hr = "n/a" if t["harm_rate_vs_iir"] is None else f"{t['harm_rate_vs_iir']:.4f}"
        hr_ci = "n/a" if t["harm_rate_vs_iir_ci95"] is None else f"{t['harm_rate_vs_iir_ci95']:.4f}"
        md.append(f"| {l} | {t['combined_prd']:.4f} | {t['combined_prd_ci95']:.4f} | {t['p95']:.4f} | {t['p99']:.4f} | {hr} | {hr_ci} |")
    (TAB / "released_test_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({"status": "ok", "methods": labels,
                      "combined_prd": {l: round(float(prd[l].mean()), 4) for l in labels},
                      "figures": sorted(p.name for p in FIG.glob("*.png"))}, indent=2))


if __name__ == "__main__":
    main()
