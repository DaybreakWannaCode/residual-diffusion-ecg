#!/usr/bin/env python3
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord

try:
    from result_io_and_metrics import exact_metrics, file_sha256, per_sample_prd, write_json
except ImportError:
    from .result_io_and_metrics import exact_metrics, file_sha256, per_sample_prd, write_json


def sha_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(contiguous.view(np.uint8))
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NPZ = ROOT / "outputs/deepfilter_trackA_original_train_test_meta.npz"
NPZ_SHA256 = "6348d2bef336da5d63d8be9c73e736069120612face0141db2b5eed3225e1bd1"
PHASE8B = ROOT / "outputs/ecg_btfo_public_test_phase8b"
OUT = ROOT / "outputs/ecg_competitor_reproduction"


def fir_coeff(fs: float, fc: float, factor: float, pass_zero: str) -> np.ndarray:
    nyq_rate = float(fs) / 2.0
    width = 0.07 / nyq_rate
    ripple_db = (round(-20.0 * np.log10(0.001)) + 1.0) / float(factor)
    n, beta = kaiserord(ripple_db, width)
    return firwin(n, float(fc) / nyq_rate, window=("kaiser", beta), pass_zero=pass_zero).astype(np.float64)


def zero_phase_stage_proxy(x: np.ndarray, h: np.ndarray, batch_size: int) -> np.ndarray:
    signal_len = int(x.shape[1])
    n = int(h.shape[0])
    if n * 3 <= signal_len:
        kernel = np.convolve(h, h[::-1]).astype(np.float64)
        return fftconvolve(np.asarray(x, dtype=np.float64), kernel[None, :], mode="same", axes=1).astype(np.float64)

    diff = n * 3 - signal_len
    kernel = np.convolve(h, h[::-1]).astype(np.float64)
    outs: List[np.ndarray] = []
    for start in range(0, x.shape[0], int(batch_size)):
        batch = np.asarray(x[start : start + int(batch_size)], dtype=np.float64)
        tail = np.repeat(batch[:, -1:], diff, axis=1)
        padded = np.concatenate([batch[:, ::-1], batch, tail], axis=1)
        filtered = fftconvolve(padded, kernel[None, :], mode="same", axes=1)
        outs.append(filtered[:, signal_len : signal_len + signal_len].astype(np.float64))
    return np.concatenate(outs, axis=0)


def fir_proxy_batch(x: np.ndarray, fs: float, batch_size: int) -> tuple[np.ndarray, Dict[str, Any]]:
    hp = fir_coeff(fs=fs, fc=0.67, factor=4.5, pass_zero="highpass")
    lp = fir_coeff(fs=fs, fc=150.0, factor=4.5, pass_zero="lowpass")
    t0 = time.perf_counter()
    out = zero_phase_stage_proxy(np.asarray(x, dtype=np.float64), hp, int(batch_size))
    out = zero_phase_stage_proxy(out, lp, int(batch_size))
    elapsed = float(time.perf_counter() - t0)
    settings = {
        "label": "FIR proxy",
        "implementation": "FFT zero-phase convolution proxy for DeepFilter FIRRemoveBL/FIRRemoveHF",
        "deepfilter_padding_convention": "for each 512-sample row, use reversed(row) + row + last_value * ones(3*N - 512), then extract samples [512:1024] after filtering",
        "fs": float(fs),
        "factor": 4.5,
        "highpass": {
            "fc": 0.67,
            "num_taps": int(hp.shape[0]),
            "pass_zero": "highpass",
            "sha256": sha_array(hp),
        },
        "lowpass": {
            "fc": 150.0,
            "num_taps": int(lp.shape[0]),
            "pass_zero": "lowpass",
            "sha256": sha_array(lp),
        },
        "proxy_note": "This is not scipy.signal.filtfilt. It applies the equivalent FIR autocorrelation kernel h * reverse(h) by FFT convolution with the DeepFilter row-extension convention. It is reported as FIR proxy.",
        "runtime_sec": elapsed,
    }
    return out.astype(np.float32), settings


def exact_external_subset(x: np.ndarray, fs: float, n_rows: int) -> np.ndarray:
    module_path = ROOT / "external_competitors/DeepFilter/digitalFilters/dfilters.py"
    spec = importlib.util.spec_from_file_location("deepfilter_external_dfilters", str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    outs = []
    for row in np.asarray(x[: int(n_rows)], dtype=np.float64):
        y, _n = mod.FIRRemoveBL(row.tolist(), float(fs), 0.67, 4.5)
        y, _n = mod.FIRRemoveHF(list(y), float(fs), 150.0, 4.5)
        outs.append(np.asarray(y, dtype=np.float64))
    return np.stack(outs, axis=0).astype(np.float32)


def metric_bundle(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray, latency_ms: float) -> Dict[str, Any]:
    metrics = exact_metrics(clean, noisy, pred, iir=iir)
    prd = per_sample_prd(clean, pred)
    metrics.update(
        {
            "p50": float(np.percentile(prd, 50)),
            "p90": float(np.percentile(prd, 90)),
            "p95": float(np.percentile(prd, 95)),
            "p99": float(np.percentile(prd, 99)),
            "latency_ms_per_window": float(latency_ms),
        }
    )
    return metrics


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Evaluate deterministic DeepFilter FIR proxy on already-opened released-test arrays.")
    p.add_argument("--npz", default=str(DEFAULT_NPZ))
    p.add_argument("--out_dir", default=str(OUT))
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--profile_rows", type=int, default=8)
    p.add_argument("--fs", type=float, default=360.0)
    args = p.parse_args()

    npz = Path(args.npz)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = file_sha256(npz)
    if sha != NPZ_SHA256:
        raise RuntimeError(f"NPZ SHA256 mismatch: {sha}")

    data = np.load(npz, allow_pickle=True)
    clean = np.asarray(data["test_clean"], dtype=np.float32)
    noisy_all = np.asarray(data["test_noisy"], dtype=np.float32)
    records = np.asarray(data["test_record"], dtype=object).astype(str)
    if noisy_all.shape[0] < 2:
        raise RuntimeError(f"Expected two released-test noise versions, got {noisy_all.shape}")

    iir = {
        1: np.load(PHASE8B / "predictions_iir_nv1.npy").astype(np.float32),
        2: np.load(PHASE8B / "predictions_iir_nv2.npy").astype(np.float32),
    }

    results: Dict[str, Any] = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "status": "ok",
        "public_test_already_used": True,
        "no_training_or_tuning": True,
        "model_label": "FIR proxy",
        "npz": str(npz.resolve()),
        "npz_sha256": sha,
        "row_count": int(clean.shape[0]),
        "record_count": int(np.unique(records).size),
        "prediction_hashes": {},
        "noise_versions": {},
    }

    preds: Dict[int, np.ndarray] = {}
    for nv in (1, 2):
        noisy = noisy_all[nv - 1]
        pred, settings = fir_proxy_batch(noisy, fs=float(args.fs), batch_size=int(args.batch_size))
        pred_path = out_dir / f"fir_predictions_nv{nv}.npy"
        np.save(pred_path, pred)
        preds[nv] = pred
        latency_ms = 1000.0 * float(settings["runtime_sec"]) / max(1, int(pred.shape[0]))
        mb = metric_bundle(clean, noisy, pred, iir[nv], latency_ms=latency_ms)
        results["prediction_hashes"][f"nv{nv}"] = sha_array(pred)
        results["noise_versions"][f"nv{nv}"] = {
            "prediction_path": str(pred_path.resolve()),
            "settings": settings,
            "metrics": mb,
        }

        n_profile = max(0, min(int(args.profile_rows), int(noisy.shape[0])))
        if n_profile > 0:
            t0 = time.perf_counter()
            exact = exact_external_subset(noisy, fs=float(args.fs), n_rows=n_profile)
            exact_sec = float(time.perf_counter() - t0)
            proxy_subset = pred[:n_profile]
            diff = proxy_subset.astype(np.float64) - exact.astype(np.float64)
            results["noise_versions"][f"nv{nv}"]["exact_subset_profile"] = {
                "rows": int(n_profile),
                "exact_runtime_sec": exact_sec,
                "exact_runtime_ms_per_window": 1000.0 * exact_sec / max(1, n_profile),
                "proxy_runtime_ms_per_window_full_run": latency_ms,
                "max_abs_difference_vs_exact_filtfilt": float(np.max(np.abs(diff))),
                "mean_abs_difference_vs_exact_filtfilt": float(np.mean(np.abs(diff))),
                "exact_metrics": metric_bundle(clean[:n_profile], noisy[:n_profile], exact, iir[nv][:n_profile], latency_ms=1000.0 * exact_sec / max(1, n_profile)),
                "proxy_metrics_same_rows": metric_bundle(clean[:n_profile], noisy[:n_profile], proxy_subset, iir[nv][:n_profile], latency_ms=latency_ms),
            }

    combined_clean = np.concatenate([clean, clean], axis=0)
    combined_noisy = np.concatenate([noisy_all[0], noisy_all[1]], axis=0)
    combined_pred = np.concatenate([preds[1], preds[2]], axis=0)
    combined_iir = np.concatenate([iir[1], iir[2]], axis=0)
    combined_latency = float(np.mean([results["noise_versions"]["nv1"]["metrics"]["latency_ms_per_window"], results["noise_versions"]["nv2"]["metrics"]["latency_ms_per_window"]]))
    results["combined"] = {
        "metrics": metric_bundle(combined_clean, combined_noisy, combined_pred, combined_iir, latency_ms=combined_latency),
        "prediction_hash": sha_array(combined_pred),
    }

    write_json(out_dir / "fir_public_test_eval.json", results)

    lines = [
        "# FIR Public-Test Evaluation",
        "",
        "- status: ok",
        "- label: FIR proxy",
        "- released test already used: true",
        "- training/tuning/model changes: false",
        "- output is deterministic and uses the same released-test arrays already opened in the evaluation",
        "",
        "## FIR Proxy Definition",
        "",
        "The proxy uses the DeepFilter FIR settings: high-pass 0.67 Hz, low-pass 150 Hz, fs 360 Hz, factor 4.5, Kaiser FIR taps from `kaiserord`, and the DeepFilter row-extension convention. Instead of slow `scipy.signal.filtfilt`, it applies the zero-phase FIR autocorrelation kernel `h * reverse(h)` by FFT convolution. It is therefore labeled `FIR proxy`, not exact DeepFilter `filtfilt` FIR.",
        "",
        "| version | PRD | cosine | SSD | MAD | SNR+ | worse-IIR | worse-noisy | p50 | p90 | p95 | p99 | latency ms/window |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("nv1", "NV1"), ("nv2", "NV2")]:
        m = results["noise_versions"][key]["metrics"]
        lines.append(
            f"| {label} | {m['prd']:.4f} | {m['cosine']:.6f} | {m['ssd']:.4f} | {m['mad']:.4f} | {m['snr_improvement']:.4f} | {m['worse_iir']:.4f} | {m['worse_noisy']:.4f} | {m['p50']:.4f} | {m['p90']:.4f} | {m['p95']:.4f} | {m['p99']:.4f} | {m['latency_ms_per_window']:.4f} |"
        )
    m = results["combined"]["metrics"]
    lines.append(
        f"| combined | {m['prd']:.4f} | {m['cosine']:.6f} | {m['ssd']:.4f} | {m['mad']:.4f} | {m['snr_improvement']:.4f} | {m['worse_iir']:.4f} | {m['worse_noisy']:.4f} | {m['p50']:.4f} | {m['p90']:.4f} | {m['p95']:.4f} | {m['p99']:.4f} | {m['latency_ms_per_window']:.4f} |"
    )
    lines.extend(["", "## Exact `filtfilt` Subset Profile", ""])
    for key, label in [("nv1", "NV1"), ("nv2", "NV2")]:
        prof = results["noise_versions"][key].get("exact_subset_profile", {})
        if prof:
            lines.append(
                f"- {label}: {prof['rows']} rows, exact {prof['exact_runtime_ms_per_window']:.2f} ms/window, proxy full-run {prof['proxy_runtime_ms_per_window_full_run']:.4f} ms/window, max abs diff {prof['max_abs_difference_vs_exact_filtfilt']:.6g}, mean abs diff {prof['mean_abs_difference_vs_exact_filtfilt']:.6g}."
            )
    lines.extend(
        [
            "",
            "## Result files",
            "",
            f"- NV1 predictions: `{out_dir / 'fir_predictions_nv1.npy'}`",
            f"- NV2 predictions: `{out_dir / 'fir_predictions_nv2.npy'}`",
            f"- JSON: `{out_dir / 'fir_public_test_eval.json'}`",
        ]
    )
    (out_dir / "fir_public_test_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "combined_prd": results["combined"]["metrics"]["prd"], "combined_p99": results["combined"]["metrics"]["p99"]}, indent=2))


if __name__ == "__main__":
    main()
