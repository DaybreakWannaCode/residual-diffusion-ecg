#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

NPZ_SHA256 = "6348d2bef336da5d63d8be9c73e736069120612face0141db2b5eed3225e1bd1"


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as f:
        for chunk in iter(lambda: f.read(int(chunk_size)), b""):
            h.update(chunk)
    return h.hexdigest()


def load_record_list(path: str | Path, key: str = "validation_records") -> List[str]:
    payload = json.loads(Path(path).expanduser().read_text())
    if key:
        payload = payload[key]
    if not isinstance(payload, list):
        raise ValueError(f"Record list {path} key {key!r} did not resolve to a list")
    return [str(x) for x in payload]


def train_arrays_only(npz_path: str | Path, *, noise_version: int | None = None) -> Dict[str, Any]:
    path = Path(npz_path).expanduser()
    sha = file_sha256(path)
    if sha != NPZ_SHA256:
        raise RuntimeError(f"NPZ SHA256 mismatch: {sha}")
    data = np.load(path, allow_pickle=True)
    required = {"train_clean", "train_noisy", "train_record", "noise_versions"}
    missing = sorted(required - set(data.files))
    if missing:
        raise RuntimeError(f"Missing train-role keys: {missing}")
    versions = [int(x) for x in np.asarray(data["noise_versions"]).tolist()]
    clean = np.asarray(data["train_clean"], dtype=np.float32)
    records = np.asarray(data["train_record"], dtype=object).astype(str)
    out: Dict[str, Any] = {
        "npz": str(path.resolve()),
        "npz_sha256": sha,
        "clean": clean,
        "records": records,
        "noise_versions": versions,
        "public_test_used": False,
        "test_clean_noisy_read": False,
    }
    if noise_version is not None:
        nv = int(noise_version)
        if nv not in versions:
            raise ValueError(f"Noise version {nv} not in {versions}")
        idx = versions.index(nv)
        out["noisy"] = np.asarray(data["train_noisy"], dtype=np.float32)[idx]
        out["noise_version"] = nv
    return out


def fixed_validation_indices(records: np.ndarray, val_records_json: str | Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    val_records = load_record_list(val_records_json, "validation_records")
    rec = np.asarray(records, dtype=object).astype(str)
    idx = np.where(np.isin(rec, val_records))[0].astype(np.int64)
    if idx.size <= 0:
        raise RuntimeError("Fixed validation records selected zero train rows")
    return idx, rec[idx], val_records


def nonvalidation_indices(records: np.ndarray, val_records: Sequence[str]) -> np.ndarray:
    rec = np.asarray(records, dtype=object).astype(str)
    return np.where(~np.isin(rec, list(val_records)))[0].astype(np.int64)


def dct_basis_np(k: int, n: int = 512) -> np.ndarray:
    k = int(k)
    n = int(n)
    if k < 0 or k > n:
        raise ValueError(f"DCT basis rank must be in [0, {n}], got {k}")
    if k == 0:
        return np.zeros((0, n), dtype=np.float32)
    from scipy.fft import idct as scipy_idct

    full = np.zeros((k, n), dtype=np.float32)
    full[np.arange(k), np.arange(k)] = 1.0
    return scipy_idct(full, type=2, norm="ortho", axis=1).astype(np.float32)


def dct_coeff(x: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    k = int(k)
    if k < 0 or k > arr.shape[1]:
        raise ValueError(f"DCT coefficient rank must be in [0, {arr.shape[1]}], got {k}")
    if k == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float32)
    from scipy.fft import dct as scipy_dct

    return scipy_dct(arr, type=2, norm="ortho", axis=1)[:, :k].astype(np.float32)


def dct_reconstruct(coeff: np.ndarray, n: int = 512) -> np.ndarray:
    coeff = np.asarray(coeff, dtype=np.float32)
    n = int(n)
    if coeff.shape[1] < 0 or coeff.shape[1] > n:
        raise ValueError(f"DCT coefficient width must be in [0, {n}], got {coeff.shape[1]}")
    if coeff.shape[1] == 0:
        return np.zeros((coeff.shape[0], n), dtype=np.float32)
    from scipy.fft import idct as scipy_idct

    full = np.zeros((coeff.shape[0], n), dtype=np.float32)
    full[:, : coeff.shape[1]] = coeff
    return scipy_idct(full, type=2, norm="ortho", axis=1).astype(np.float32)


def per_sample_prd(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    clean64 = np.asarray(clean, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    mean_clean = float(np.mean(clean64))
    err = pred64 - clean64
    denom = np.sum((pred64 - mean_clean) ** 2, axis=1) + 1e-12
    return (100.0 * np.sqrt(np.sum(err**2, axis=1) / denom)).astype(np.float64)


def exact_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray | None = None) -> Dict[str, float]:
    clean64 = np.asarray(clean, dtype=np.float64)
    noisy64 = np.asarray(noisy, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    err = pred64 - clean64
    noisy_err = noisy64 - clean64
    prd_rows = per_sample_prd(clean64, pred64)
    cos_rows = np.sum(clean64 * pred64, axis=1) / (np.sqrt(np.sum(clean64**2, axis=1) * np.sum(pred64**2, axis=1)) + 1e-12)
    ssd_rows = np.sum(err**2, axis=1)
    mad_rows = np.max(np.abs(err), axis=1)
    snr_in = 10.0 * np.log10((np.sum(clean64**2, axis=1) + 1e-12) / (np.sum(noisy_err**2, axis=1) + 1e-12))
    snr_out = 10.0 * np.log10((np.sum(clean64**2, axis=1) + 1e-12) / (np.sum(err**2, axis=1) + 1e-12))
    out = {
        "prd": float(np.mean(prd_rows)),
        "cosine": float(np.mean(cos_rows)),
        "ssd": float(np.mean(ssd_rows)),
        "mad": float(np.mean(mad_rows)),
        "snr_improvement": float(np.mean(snr_out - snr_in)),
        "p90": float(np.percentile(prd_rows, 90)),
        "p95": float(np.percentile(prd_rows, 95)),
        "p99": float(np.percentile(prd_rows, 99)),
    }
    if iir is not None:
        worse_iir = float(np.mean(prd_rows > per_sample_prd(clean64, iir)))
        out["worse_iir"] = worse_iir
        out["worse_prd_than_iir_fraction"] = worse_iir
    out["worse_noisy"] = float(np.mean(prd_rows > per_sample_prd(clean64, noisy64)))
    return out


def per_record_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray, records: np.ndarray) -> List[Dict[str, Any]]:
    rec = np.asarray(records, dtype=object).astype(str)
    prd = per_sample_prd(clean, pred)
    iir_prd = per_sample_prd(clean, iir)
    cos = np.sum(clean * pred, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(pred**2, axis=1)) + 1e-12)
    rows: List[Dict[str, Any]] = []
    for name in sorted(set(rec.tolist())):
        mask = rec == name
        rows.append(
            {
                "record": str(name),
                "rows": int(mask.sum()),
                "prd": float(np.mean(prd[mask])),
                "cosine": float(np.mean(cos[mask])),
                "worse_iir": float(np.mean(prd[mask] > iir_prd[mask])),
                "p95": float(np.percentile(prd[mask], 95)),
                "p99": float(np.percentile(prd[mask], 99)),
            }
        )
    rows.sort(key=lambda row: float(row["prd"]), reverse=True)
    return rows
