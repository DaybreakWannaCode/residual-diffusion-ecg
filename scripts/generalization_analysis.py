#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from result_io_and_metrics import per_sample_prd  # noqa: E402
from released_dataset_io import load_role_noise  # noqa: E402
from metric_uncertainty import mean_ci95  # noqa: E402
import plot_style  # noqa: E402

NPZ = ROOT / "outputs/deepfilter_trackA_original_train_test_meta.npz"
FIG = ROOT / "outputs/manuscript_residual_diffusion_ecg/figures"
OUT = ROOT / "outputs/generalization"

# QT Database record provenance (PhysioNet QTDB records table,
# physionet.org/physiobank/database/qtdb/doc/node4.html).
SOURCE_DB = {
    "sel123": "MIT-BIH Arrhythmia", "sel233": "MIT-BIH Arrhythmia",
    "sel302": "MIT-BIH ST-Change", "sel307": "MIT-BIH ST-Change",
    "sel32": "Sudden-Death", "sel49": "Sudden-Death",
    "sel820": "MIT-BIH Supraventricular", "sel853": "MIT-BIH Supraventricular",
    "sel14046": "MIT-BIH Long-Term", "sel15814": "MIT-BIH Long-Term",
    "sel16420": "MIT-BIH NSR", "sel16795": "MIT-BIH NSR",
    "sele0106": "European ST-T", "sele0121": "European ST-T",
}


def snr_in_per_window(clean: np.ndarray, noisy: np.ndarray) -> np.ndarray:
    c = clean.astype(np.float64)
    e = (noisy - clean).astype(np.float64)
    return 10.0 * np.log10((np.sum(c**2, axis=1) + 1e-12) / (np.sum(e**2, axis=1) + 1e-12))


def main() -> None:
    plot_style.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = load_role_noise(NPZ, "test", 1)
    r2 = load_role_noise(NPZ, "test", 2)
    clean = np.asarray(r1["clean"], np.float32)
    recs = np.asarray(r1["records"]).astype(str)
    noisy1 = np.asarray(r1["noisy"], np.float32)
    noisy2 = np.asarray(r2["noisy"], np.float32)

    o2_1 = np.load(ROOT / "outputs/o2_released_test/predictions_o2_nv1.npy")
    o2_2 = np.load(ROOT / "outputs/o2_released_test/predictions_o2_nv2.npy")
    de_1 = np.load(ROOT / "outputs/released_test_descod_reference/descod_predictions_nv1_shot5.npy")
    de_2 = np.load(ROOT / "outputs/released_test_descod_reference/descod_predictions_nv2_shot5.npy")

    prd_o2_1 = per_sample_prd(clean, o2_1); prd_o2_2 = per_sample_prd(clean, o2_2)
    prd_de_1 = per_sample_prd(clean, de_1); prd_de_2 = per_sample_prd(clean, de_2)

    report: Dict[str, object] = {}

    report["noise_shift"] = {
        "trained_on": "noise_version_1",
        "in_distribution_nv1_prd": float(prd_o2_1.mean()),
        "shifted_nv2_prd_zero_shot": float(prd_o2_2.mean()),
        "note": "O2 sees only nv1 noise in training; nv2 is a different NSTDB noise process.",
    }

    cc = np.concatenate([clean, clean]); rr = np.concatenate([recs, recs])
    po = np.concatenate([prd_o2_1, prd_o2_2]); pde = np.concatenate([prd_de_1, prd_de_2])
    per_record = {}
    o2_wins = 0
    for rec in sorted(set(recs)):
        m = rr == rec
        per_record[rec] = {"source_db": SOURCE_DB.get(rec, "unknown"), "n": int(m.sum()),
                           "o2_prd": float(po[m].mean()), "descod_prd": float(pde[m].mean())}
        if po[m].mean() < pde[m].mean():
            o2_wins += 1
    report["cross_subject"] = {"n_records": len(per_record), "o2_beats_descod_on": o2_wins,
                               "per_record": per_record}

    by_db: Dict[str, List[int]] = {}
    for rec in per_record:
        by_db.setdefault(SOURCE_DB.get(rec, "unknown"), []).append(rec)
    db_rows = {}
    for db, members in sorted(by_db.items()):
        idx = np.isin(rr, members)
        o2_mean, o2_ci = mean_ci95(po[idx])
        de_mean, de_ci = mean_ci95(pde[idx])
        db_rows[db] = {"records": members, "n_windows": int(idx.sum()),
                       "o2_prd": o2_mean, "o2_prd_ci95": o2_ci,
                       "descod_prd": de_mean, "descod_prd_ci95": de_ci}
    report["cross_source_database"] = {"n_databases": len(db_rows), "by_database": db_rows}

    snr = snr_in_per_window(clean, noisy1)
    bins = [(-100, -15), (-15, -10), (-10, -5), (-5, 100)]
    snr_rows = {}
    for lo, hi in bins:
        m = (snr >= lo) & (snr < hi)
        if m.sum() == 0:
            continue
        snr_rows[f"[{lo},{hi})dB"] = {"n": int(m.sum()), "o2_prd": float(prd_o2_1[m].mean()), "descod_prd": float(prd_de_1[m].mean())}
    report["snr_robustness_nv1"] = snr_rows

    (OUT / "generalization.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    FIG.mkdir(parents=True, exist_ok=True)
    dbs = list(db_rows)
    x = np.arange(len(dbs)); w = 0.38
    o2_vals = [db_rows[d]["o2_prd"] for d in dbs]
    de_vals = [db_rows[d]["descod_prd"] for d in dbs]
    o2_err = [db_rows[d]["o2_prd_ci95"] for d in dbs]
    de_err = [db_rows[d]["descod_prd_ci95"] for d in dbs]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x - w/2, o2_vals, w, yerr=o2_err, capsize=3, label="O2 (ours)", color="#1f78b4", edgecolor="black", linewidth=0.5, error_kw={"elinewidth": 0.9, "capthick": 0.9})
    ax.bar(x + w/2, de_vals, w, yerr=de_err, capsize=3, label="DeScoD shot5", color="#e66101", edgecolor="black", linewidth=0.5, error_kw={"elinewidth": 0.9, "capthick": 0.9})
    ax.set_xticks(x); ax.set_xticklabels(dbs, rotation=20, ha="right")
    ax.set_ylabel("PRD (lower is better)")
    ax.set_title("Generalization across QT source databases (held-out subjects)")
    ax.legend(); ax.grid(axis="y", alpha=0.35, linewidth=0.6); ax.set_axisbelow(True)
    top = max([v + e for v, e in zip(o2_vals, o2_err)] + [v + e for v, e in zip(de_vals, de_err)]) * 1.14
    ax.set_ylim(0, top)
    for xpos, vals, errs in [(x - w/2, o2_vals, o2_err), (x + w/2, de_vals, de_err)]:
        for i, v in enumerate(vals):
            ax.text(xpos[i], v + errs[i] + top * 0.012, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig_generalization_by_database.png"); plt.close(fig)

    print("== Noise shift (trained nv1):  nv1 PRD %.2f  ->  nv2 zero-shot PRD %.2f" % (prd_o2_1.mean(), prd_o2_2.mean()))
    print("== Cross-subject: O2 beats DeScoD on %d/%d held-out records" % (o2_wins, len(per_record)))
    print("== Cross-source-database (%d DBs):" % len(db_rows))
    for d in dbs:
        print(f"     {d:22s} O2 {db_rows[d]['o2_prd']:6.2f}  DeScoD {db_rows[d]['descod_prd']:6.2f}  ({db_rows[d]['n_windows']} win)")
    print("== SNR robustness (nv1):")
    for k, v in snr_rows.items():
        print(f"     {k:12s} O2 {v['o2_prd']:6.2f}  DeScoD {v['descod_prd']:6.2f}  (n={v['n']})")
    print("wrote outputs/generalization/generalization.json and fig_generalization_by_database.png")


if __name__ == "__main__":
    main()
