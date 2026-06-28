#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from deepfilter_dataset_io import file_sha256, load_record_list, noise_index, open_exact_npz
from ecg_filter_features import iir_batch
from released_dataset_io import append_public_test_evaluation, load_role_noise, require_public_test_evaluation


def _repo_commit(repo: Path) -> str:
    head = repo / ".git" / "HEAD"
    if not head.exists():
        return "unknown"
    text = head.read_text().strip()
    if text.startswith("ref:"):
        ref = repo / ".git" / text.split(" ", 1)[1]
        return ref.read_text().strip() if ref.exists() else text
    return text


def _pick_device(requested: str) -> torch.device:
    req = str(requested)
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _metric_vectors(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = clean - pred
    ssd = np.sum(err**2, axis=1)
    mad = np.max(np.abs(err), axis=1)
    den = np.sum((pred - np.mean(clean)) ** 2, axis=1) + 1e-12
    prd = np.sqrt(np.sum(err**2, axis=1) / den) * 100.0
    cos = np.sum(clean * pred, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(pred**2, axis=1)) + 1e-12)
    snr_noise = 10.0 * np.log10((np.sum(clean**2, axis=1) + 1e-12) / (np.sum((clean - noisy) ** 2, axis=1) + 1e-12))
    snr_pred = 10.0 * np.log10((np.sum(clean**2, axis=1) + 1e-12) / (np.sum((clean - pred) ** 2, axis=1) + 1e-12))
    return {
        "ssd": float(np.mean(ssd)),
        "mad": float(np.mean(mad)),
        "prd": float(np.mean(prd)),
        "cosine": float(np.mean(cos)),
        "snr_in": float(np.mean(snr_noise)),
        "snr_out": float(np.mean(snr_pred)),
        "snr_improvement": float(np.mean(snr_pred - snr_noise)),
    }


def _per_sample_prd(clean: np.ndarray, pred: np.ndarray) -> np.ndarray:
    clean = np.asarray(clean, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mean_clean = float(np.mean(clean))
    err = pred - clean
    return np.sqrt(np.sum(err**2, axis=1) / (np.sum((pred - mean_clean) ** 2, axis=1) + 1e-12)) * 100.0


def _metric_vectors_with_iir(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray) -> Dict[str, float]:
    out = _metric_vectors(clean, noisy, pred)
    clean64 = np.asarray(clean, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    iir64 = np.asarray(iir, dtype=np.float64)
    pred_err = pred64 - clean64
    iir_err = iir64 - clean64
    pred_prd = _per_sample_prd(clean64, pred64)
    iir_prd = _per_sample_prd(clean64, iir64)
    pred_cos = np.sum(clean64 * pred64, axis=1) / (np.sqrt(np.sum(clean64**2, axis=1) * np.sum(pred64**2, axis=1)) + 1e-12)
    iir_cos = np.sum(clean64 * iir64, axis=1) / (np.sqrt(np.sum(clean64**2, axis=1) * np.sum(iir64**2, axis=1)) + 1e-12)
    out.update(
        {
            "iir_prd": float(np.mean(iir_prd)),
            "iir_cosine": float(np.mean(iir_cos)),
            "iir_ssd": float(np.mean(np.sum(iir_err**2, axis=1))),
            "worse_mse_than_iir_fraction": float(np.mean(np.mean(pred_err**2, axis=1) > np.mean(iir_err**2, axis=1))),
            "worse_prd_than_iir_fraction": float(np.mean(pred_prd > iir_prd)),
            "worse_cosine_than_iir_fraction": float(np.mean(pred_cos < iir_cos)),
            "prd_p90": float(np.percentile(pred_prd, 90.0)),
            "prd_p95": float(np.percentile(pred_prd, 95.0)),
            "prd_p99": float(np.percentile(pred_prd, 99.0)),
            "iir_prd_p90": float(np.percentile(iir_prd, 90.0)),
            "iir_prd_p95": float(np.percentile(iir_prd, 95.0)),
            "iir_prd_p99": float(np.percentile(iir_prd, 99.0)),
        }
    )
    return out


def _per_record_metrics(clean: np.ndarray, pred: np.ndarray, records: np.ndarray, iir: np.ndarray) -> List[Dict[str, object]]:
    clean64 = np.asarray(clean, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    records = np.asarray(records, dtype=object).astype(str)
    prd = _per_sample_prd(clean64, pred64)
    iir_prd = _per_sample_prd(clean64, iir)
    cos = np.sum(clean64 * pred64, axis=1) / (np.sqrt(np.sum(clean64**2, axis=1) * np.sum(pred64**2, axis=1)) + 1e-12)
    rows: List[Dict[str, object]] = []
    for record in sorted(set(records.tolist())):
        mask = records == record
        rows.append(
            {
                "record": str(record),
                "rows": int(mask.sum()),
                "prd": float(np.mean(prd[mask])),
                "cosine": float(np.mean(cos[mask])),
                "iir_prd": float(np.mean(iir_prd[mask])),
                "prd_delta_vs_iir": float(np.mean(prd[mask]) - np.mean(iir_prd[mask])),
            }
        )
    rows.sort(key=lambda row: float(row["prd"]), reverse=True)
    return rows


def _load_fixed_validation_arrays(
    npz_path: str,
    *,
    noise_version: int,
    val_records_json: str,
    val_records_key: str,
    max_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    if not str(val_records_json):
        raise ValueError("--val_records_json is required for --split val")
    data = open_exact_npz(npz_path)
    requested_records = sorted(load_record_list(val_records_json, val_records_key))
    train_records = np.asarray(data["train_record"], dtype=object).astype(str)
    val_set = set(requested_records)
    idx = np.flatnonzero(np.asarray([record in val_set for record in train_records], dtype=bool)).astype(np.int64)
    if idx.size == 0:
        raise ValueError("Fixed validation record list selected zero training rows")
    actual_records = sorted(set(train_records[idx].tolist()))
    missing = sorted(val_set - set(actual_records))
    extra = sorted(set(actual_records) - val_set)
    if missing or extra:
        raise ValueError(f"Validation record mismatch: missing={missing}, extra={extra}")
    full_idx = idx.copy()
    subset_mode = "all_fixed_validation_records"
    if int(max_rows) > 0 and int(max_rows) < int(idx.size):
        idx = idx[: int(max_rows)]
        subset_mode = "first_n_fixed_validation_rows"
    nv_idx = noise_index(data, int(noise_version))
    clean = np.asarray(data["train_clean"], dtype=np.float32)[idx]
    noisy = np.asarray(data["train_noisy"], dtype=np.float32)[nv_idx, idx]
    records = train_records[idx]
    meta = {
        "split": "val",
        "role": "train",
        "mode": "fixed_record_heldout_validation",
        "subset_mode": subset_mode,
        "noise_version": int(noise_version),
        "noise_index": int(nv_idx),
        "val_records_json": str(Path(val_records_json).expanduser().resolve()),
        "val_records_key": str(val_records_key),
        "validation_records_requested": requested_records,
        "validation_records_actual": actual_records,
        "validation_record_match": actual_records == requested_records,
        "full_validation_rows": int(full_idx.size),
        "rows": int(idx.size),
        "row_indices": idx.astype(int).tolist(),
        "record_count": int(len(actual_records)),
        "expected_full_rows": 3831,
        "expected_full_rows_match": bool(int(full_idx.size) == 3831),
        "test_arrays_accessed": False,
        "public_test_used": False,
    }
    return clean, noisy, records, idx, meta


def _write_morphology_panel(
    path: Path,
    clean: np.ndarray,
    noisy: np.ndarray,
    iir: np.ndarray,
    pred: np.ndarray,
    records: np.ndarray,
    *,
    title: str,
    n_each: int = 12,
) -> Dict[str, object]:
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        return {"status": "skipped", "reason": repr(exc)}
    path.mkdir(parents=True, exist_ok=True)
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    iir = np.asarray(iir, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    records = np.asarray(records, dtype=object).astype(str)
    descod_prd = _per_sample_prd(clean, pred)
    iir_prd = _per_sample_prd(clean, iir)
    delta = descod_prd - iir_prd
    order = np.argsort(delta)
    n_each = min(int(n_each), int(order.size))
    mid = int(order.size // 2)
    selections = {
        "best": order[:n_each],
        "median": order[max(0, mid - n_each // 2) : max(0, mid - n_each // 2) + n_each],
        "worst": order[-n_each:][::-1],
    }
    colors = {
        "clean": (20, 90, 190),
        "noisy": (170, 170, 170),
        "iir": (70, 150, 70),
        "pred": (215, 80, 40),
        "err_iir": (70, 150, 70),
        "err_pred": (215, 80, 40),
    }

    def draw_trace(draw: "ImageDraw.ImageDraw", values: np.ndarray, color: tuple[int, int, int], box: tuple[int, int, int, int], width: int = 1) -> None:
        x0, y0, x1, y1 = box
        vals = np.asarray(values, dtype=np.float64)
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        if hi - lo < 1e-12:
            hi = lo + 1.0
        pts = []
        for i, v in enumerate(vals):
            x = x0 + int(round(i * (x1 - x0) / max(1, vals.size - 1)))
            y = y1 - int(round((float(v) - lo) * (y1 - y0) / (hi - lo)))
            pts.append((x, y))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=width)

    out: Dict[str, object] = {"status": "ok", "panels": {}, "metadata": {}}
    for group, idxs in selections.items():
        row_h = 132
        width = 1500
        height = 70 + row_h * len(idxs)
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 18), f"{title} {group} {len(idxs)} by PRD delta vs IIR", fill=(0, 0, 0))
        draw.text((650, 18), "signals: blue clean, gray noisy, green IIR, orange DeScoD; errors below", fill=(0, 0, 0))
        meta_rows = []
        for row_i, idx in enumerate(idxs):
            y0 = 58 + row_i * row_h
            sig_box = (310, y0 + 8, width - 30, y0 + 64)
            err_box = (310, y0 + 76, width - 30, y0 + 122)
            draw.text(
                (20, y0 + 12),
                f"row {int(idx)} rec {records[idx]}\nDeScoD {descod_prd[idx]:.2f} IIR {iir_prd[idx]:.2f}\ndelta {delta[idx]:+.2f}",
                fill=(0, 0, 0),
            )
            draw.rectangle(sig_box, outline=(220, 220, 220))
            draw.rectangle(err_box, outline=(220, 220, 220))
            row_min = np.min([clean[idx], noisy[idx], iir[idx], pred[idx]])
            row_max = np.max([clean[idx], noisy[idx], iir[idx], pred[idx]])

            def scaled(v: np.ndarray) -> np.ndarray:
                return (np.asarray(v) - row_min) / max(row_max - row_min, 1e-12)

            draw_trace(draw, scaled(noisy[idx]), colors["noisy"], sig_box)
            draw_trace(draw, scaled(clean[idx]), colors["clean"], sig_box, width=2)
            draw_trace(draw, scaled(iir[idx]), colors["iir"], sig_box)
            draw_trace(draw, scaled(pred[idx]), colors["pred"], sig_box, width=2)
            err_stack = np.concatenate([clean[idx] - iir[idx], clean[idx] - pred[idx]])
            err_min = float(np.min(err_stack))
            err_max = float(np.max(err_stack))

            def err_scaled(v: np.ndarray) -> np.ndarray:
                return (np.asarray(v) - err_min) / max(err_max - err_min, 1e-12)

            draw_trace(draw, err_scaled(clean[idx] - iir[idx]), colors["err_iir"], err_box)
            draw_trace(draw, err_scaled(clean[idx] - pred[idx]), colors["err_pred"], err_box, width=2)
            meta_rows.append(
                {
                    "row": int(idx),
                    "record": str(records[idx]),
                    "descod_prd": float(descod_prd[idx]),
                    "iir_prd": float(iir_prd[idx]),
                    "prd_delta_descod_minus_iir": float(delta[idx]),
                }
            )
        out_path = path / f"{title}_{group}_morphology_panel.png"
        img.save(out_path)
        out["panels"][group] = str(out_path.resolve())
        out["metadata"][group] = meta_rows
    meta_path = path / f"{title}_morphology_metadata.json"
    meta_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    out["metadata_json"] = str(meta_path.resolve())
    return out


def _write_md(path: Path, result: Dict[str, object]) -> None:
    lines = [
        "# DeScoD Fixed Validation Evaluation",
        "",
        f"- Status: {result.get('status')}",
        f"- Split: {result.get('split')}",
        f"- Role: {result.get('role')}",
        f"- NPZ: `{result.get('npz')}`",
        f"- NPZ SHA256: `{result.get('npz_sha256')}`",
        f"- Released test used: {result.get('public_test_used')}",
        f"- Rows: {result.get('split_meta', {}).get('rows')}",
        f"- Records: {result.get('split_meta', {}).get('validation_records_actual')}",
        f"- Params: {result.get('model', {}).get('params')}",
        f"- Diffusion steps: {result.get('model', {}).get('diffusion_steps')}",
        "",
        "| shots | PRD | cosine | SSD | MAD | SNR+ | worse PRD than IIR | p95 PRD | p99 PRD | latency ms/window |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result.get("results", []):
        lines.append(
            "| {shots} | {prd:.4f} | {cos:.6f} | {ssd:.4f} | {mad:.4f} | {snr:.4f} | {worse:.4f} | {p95:.4f} | {p99:.4f} | {lat:.4f} |".format(
                shots=int(row.get("shots", 0)),
                prd=float(row.get("prd", 0.0)),
                cos=float(row.get("cosine", 0.0)),
                ssd=float(row.get("ssd", 0.0)),
                mad=float(row.get("mad", 0.0)),
                snr=float(row.get("snr_improvement", 0.0)),
                worse=float(row.get("worse_prd_than_iir_fraction", 0.0)),
                p95=float(row.get("prd_p95", 0.0)),
                p99=float(row.get("prd_p99", 0.0)),
                lat=1000.0 * float(row.get("latency_per_window_sec", row.get("latency_per_beat_sec", 0.0))),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def _stratified_subset_indices(records: np.ndarray, rnd: np.ndarray | None, n: int, seed: int) -> np.ndarray:
    records = np.asarray(records, dtype=object).astype(str)
    total = int(records.shape[0])
    if int(n) <= 0 or int(n) >= total:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    if rnd is None:
        bins = np.zeros(total, dtype=np.int64)
    else:
        rnd_arr = np.asarray(rnd, dtype=np.float64)
        bins = np.zeros(total, dtype=np.int64)
        finite = np.isfinite(rnd_arr)
        if finite.any() and np.unique(rnd_arr[finite]).size > 1:
            bins = np.digitize(rnd_arr, np.quantile(rnd_arr[finite], [0.25, 0.50, 0.75]), right=False).astype(np.int64)
    groups: Dict[tuple[str, int], np.ndarray] = {}
    for rec in np.unique(records):
        rec_mask = records == rec
        for b in np.unique(bins[rec_mask]):
            idx = np.flatnonzero(rec_mask & (bins == int(b)))
            if idx.size:
                groups[(str(rec), int(b))] = rng.permutation(idx)
    keys = list(groups)
    rng.shuffle(keys)
    cursor = {k: 0 for k in keys}
    selected: List[int] = []
    while len(selected) < int(n):
        progressed = False
        for k in keys:
            pos = cursor[k]
            arr = groups[k]
            if pos < arr.size:
                selected.append(int(arr[pos]))
                cursor[k] = pos + 1
                progressed = True
                if len(selected) >= int(n):
                    break
        if not progressed:
            break
    return np.asarray(selected, dtype=np.int64)


def _load_tracka_role_arrays(npz_path: str, role: str, noise_type: int, max_rows: int, stratified: bool, seed: int) -> tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    data = load_role_noise(npz_path, role=role, noise_version=int(noise_type))
    clean = np.asarray(data["clean"], dtype=np.float32)
    noisy = np.asarray(data["noisy"], dtype=np.float32)
    records = np.asarray(data["records"], dtype=object)
    rnd = np.asarray(data["rnd_amplitude"], dtype=np.float32) if "rnd_amplitude" in data else None
    idx = np.arange(clean.shape[0], dtype=np.int64)
    subset_meta: Dict[str, object] = {"mode": "all", "rows": int(clean.shape[0]), "record_count": int(np.unique(records).size)}
    if int(max_rows) > 0:
        if bool(stratified):
            idx = _stratified_subset_indices(records, rnd, int(max_rows), int(seed))
            subset_meta = {
                "mode": "stratified_record_rnd",
                "seed": int(seed),
                "rows": int(idx.size),
                "record_count": int(np.unique(records[idx]).size),
            }
        else:
            idx = idx[: int(max_rows)]
            subset_meta = {"mode": "first_n", "rows": int(idx.size), "record_count": int(np.unique(records[idx]).size)}
    return clean[idx], noisy[idx], subset_meta


def main() -> None:
    p = argparse.ArgumentParser(description="DeScoD direct evaluation wrapper/status report for Track A comparison.")
    p.add_argument("--repo", default="external_competitors/Score-based-ECG-Denoising")
    p.add_argument("--shots", default="1,3,5,10")
    p.add_argument("--noise_types", default="1,2")
    p.add_argument("--noise_version", default="")
    p.add_argument("--split", default="", choices=["", "val"])
    p.add_argument("--val_records_json", default="")
    p.add_argument("--val_records_key", default="validation_records")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--max_batches", type=int, default=0)
    p.add_argument("--npz", default="")
    p.add_argument("--role", default="test", choices=["train", "test"])
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--stratified_subset", action="store_true")
    p.add_argument("--subset_seed", type=int, default=1234)
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--ack_public_test_evaluation", action="store_true")
    p.add_argument("--evaluation_log", default="")
    p.add_argument("--evaluation_reason", default="")
    p.add_argument("--seed", type=int, default=20260527)
    p.add_argument("--pred_dir", default="")
    p.add_argument("--morphology_dir", default="")
    p.add_argument("--out_md", default="")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    eval_role = "train" if str(args.split) == "val" else str(args.role)
    if bool(args.run_eval) and eval_role == "test":
        require_public_test_evaluation(role=eval_role, ack=bool(args.ack_public_test_evaluation), evaluation_log=str(args.evaluation_log))

    repo = Path(args.repo).expanduser().resolve()
    out_path = Path(args.out_json).expanduser().resolve()
    out_md = Path(args.out_md).expanduser().resolve() if str(args.out_md) else out_path.with_suffix(".md")
    npz_path = str(Path(args.npz).expanduser().resolve()) if str(args.npz) else ""
    val_records_path = str(Path(args.val_records_json).expanduser().resolve()) if str(args.val_records_json) else ""
    pred_dir_arg = str(Path(args.pred_dir).expanduser().resolve()) if str(args.pred_dir) else ""
    morphology_dir_arg = str(Path(args.morphology_dir).expanduser().resolve()) if str(args.morphology_dir) else ""
    shots = [int(x) for x in str(args.shots).split(",") if str(x).strip()]
    noise_types = [int(args.noise_version)] if str(args.noise_version).strip() else [int(x) for x in str(args.noise_types).split(",") if str(x).strip()]
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    device = _pick_device(args.device)
    result: Dict[str, object] = {
        "status": "started",
        "repo": str(repo),
        "commit": _repo_commit(repo),
        "expected_commit": "f32cd5a47bd99e6064a894711af49366e627b748",
        "device": str(device),
        "shots": shots,
        "noise_types": noise_types,
        "batch_size": int(args.batch_size),
        "npz": npz_path,
        "npz_sha256": file_sha256(npz_path) if npz_path else "",
        "split": str(args.split) if str(args.split) else str(args.role),
        "role": eval_role,
        "max_rows": int(args.max_rows),
        "stratified_subset": bool(args.stratified_subset),
        "run_eval": bool(args.run_eval),
        "seed": int(args.seed),
        "public_test_used": False,
        "split_meta": {},
        "checkpoints": {},
        "model": {},
        "results": [],
        "blockers": [],
        "dependency_shims": [],
    }
    cwd = os.getcwd()
    try:
        sys.path.insert(0, str(repo))
        os.chdir(str(repo))
        try:
            __import__("torchsummary")
        except Exception:
            sys.modules["torchsummary"] = types.SimpleNamespace(summary=lambda *args, **kwargs: None)
            result["dependency_shims"].append("torchsummary.summary")
        try:
            __import__("leaf_audio_pytorch.frontend")
        except Exception:
            leaf_pkg = types.ModuleType("leaf_audio_pytorch")
            leaf_frontend = types.ModuleType("leaf_audio_pytorch.frontend")
            setattr(leaf_pkg, "frontend", leaf_frontend)
            sys.modules["leaf_audio_pytorch"] = leaf_pkg
            sys.modules["leaf_audio_pytorch.frontend"] = leaf_frontend
            result["dependency_shims"].append("leaf_audio_pytorch.frontend")
        import yaml  # type: ignore
        from denoising_model_small import ConditionalModel  # type: ignore
        from main_model import DDPM  # type: ignore

        with open("config/base.yaml", "r") as f:
            config = yaml.safe_load(f)
        base_model = ConditionalModel(config["train"]["feats"]).to(device)
        model = DDPM(base_model, config, str(device)).to(device)
        params = int(sum(p.numel() for p in model.parameters()))
        result["model"] = {
            "built": True,
            "params": params,
            "diffusion_steps": int(config["diffusion"]["num_steps"]),
            "feats": int(config["train"]["feats"]),
        }
        for n_type in noise_types:
            ckpt = Path("check_points") / f"noise_type_{n_type}" / "model.pth"
            result["checkpoints"][str(n_type)] = {"path": str((repo / ckpt).resolve()), "exists": ckpt.exists()}
            if not ckpt.exists():
                result["blockers"].append(f"missing checkpoint for noise_type_{n_type}: {ckpt}")
                continue
            state = torch.load(str(ckpt), map_location=device)
            model.load_state_dict(state)
            result["checkpoints"][str(n_type)]["loads"] = True

            if not bool(args.run_eval):
                continue

            from torch.utils.data import DataLoader, TensorDataset  # type: ignore

            if str(args.npz):
                if str(args.split) == "val":
                    clean_np_role, noisy_np_role, records_np_role, row_idx, subset_meta = _load_fixed_validation_arrays(
                        npz_path,
                        noise_version=int(n_type),
                        val_records_json=val_records_path,
                        val_records_key=str(args.val_records_key),
                        max_rows=int(args.max_rows),
                    )
                    result["split_meta"] = subset_meta
                else:
                    clean_np_role, noisy_np_role, subset_meta = _load_tracka_role_arrays(
                        npz_path,
                        role=str(args.role),
                        noise_type=int(n_type),
                        max_rows=int(args.max_rows),
                        stratified=bool(args.stratified_subset),
                        seed=int(args.subset_seed),
                    )
                    records_np_role = np.asarray(["unknown"] * clean_np_role.shape[0], dtype=object)
                    row_idx = np.arange(clean_np_role.shape[0], dtype=np.int64)
                clean = torch.FloatTensor(clean_np_role[:, None, :])
                noisy = torch.FloatTensor(noisy_np_role[:, None, :])
                iir_np_role = iir_batch(noisy_np_role, fs=360.0)
                preprocessing_path = "codex_exact_trackA_npz"
            else:
                if str(args.role) != "test":
                    raise ValueError("--role train requires --npz exact Track A arrays")
                from Data_Preparation.data_preparation import Data_Preparation  # type: ignore

                _x_train, _y_train, x_test, y_test = Data_Preparation(n_type)
                noisy = torch.FloatTensor(x_test).permute(0, 2, 1)
                clean = torch.FloatTensor(y_test).permute(0, 2, 1)
                subset_meta = {"mode": "descod_Data_Preparation_test", "rows": int(clean.shape[0])}
                records_np_role = np.asarray(["unknown"] * clean.shape[0], dtype=object)
                row_idx = np.arange(clean.shape[0], dtype=np.int64)
                iir_np_role = iir_batch(noisy.numpy().squeeze(1), fs=360.0)
                preprocessing_path = "descod_Data_Preparation"
            loader = DataLoader(TensorDataset(clean, noisy), batch_size=int(args.batch_size), num_workers=0)
            clean_out: List[np.ndarray] = []
            noisy_out: List[np.ndarray] = []
            pred_by_shot: Dict[int, List[np.ndarray]] = {s: [] for s in shots}
            elapsed_by_shot: Dict[int, float] = {s: 0.0 for s in shots}
            t0 = time.perf_counter()
            for batch_no, (clean_batch, noisy_batch) in enumerate(loader, start=1):
                if int(args.max_batches) > 0 and batch_no > int(args.max_batches):
                    break
                clean_batch = clean_batch.to(device)
                noisy_batch = noisy_batch.to(device)
                clean_out.append(clean_batch.permute(0, 2, 1).detach().cpu().numpy().squeeze(-1))
                noisy_out.append(noisy_batch.permute(0, 2, 1).detach().cpu().numpy().squeeze(-1))
                for s in shots:
                    shot_t0 = time.perf_counter()
                    acc = None
                    for _ in range(int(s)):
                        denoised = model.denoising(noisy_batch)
                        acc = denoised if acc is None else acc + denoised
                    elapsed_by_shot[int(s)] += float(time.perf_counter() - shot_t0)
                    pred = (acc / float(s)).permute(0, 2, 1).detach().cpu().numpy().squeeze(-1)
                    pred_by_shot[int(s)].append(pred)
            elapsed = float(time.perf_counter() - t0)
            clean_np = np.concatenate(clean_out, axis=0)
            noisy_np = np.concatenate(noisy_out, axis=0)
            for s in shots:
                pred_np = np.concatenate(pred_by_shot[int(s)], axis=0)
                if pred_dir_arg:
                    pred_dir = Path(pred_dir_arg)
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    np.save(pred_dir / f"preds_shot{int(s)}.npy", pred_np.astype(np.float32))
                metrics = _metric_vectors_with_iir(clean_np, noisy_np, pred_np, iir_np_role[: pred_np.shape[0]])
                per_record = _per_record_metrics(clean_np, pred_np, records_np_role[: pred_np.shape[0]], iir_np_role[: pred_np.shape[0]])
                morphology = {}
                if morphology_dir_arg and int(s) in {1, 3}:
                    morphology = _write_morphology_panel(
                        Path(morphology_dir_arg) / f"shot{int(s)}",
                        clean_np,
                        noisy_np,
                        iir_np_role[: pred_np.shape[0]],
                        pred_np,
                        records_np_role[: pred_np.shape[0]],
                        title=f"descod_nv{int(n_type)}_shot{int(s)}",
                    )
                row = {
                    "noise_type": int(n_type),
                    "shots": int(s),
                    "passes": int(s),
                    "diffusion_steps": int(config["diffusion"]["num_steps"]),
                    "rows": int(clean_np.shape[0]),
                    "latency_total_sec_all_shots_for_noise": elapsed,
                    "latency_total_sec": float(elapsed_by_shot[int(s)]),
                    "latency_per_window_sec": float(elapsed_by_shot[int(s)]) / max(1, int(clean_np.shape[0])),
                    "latency_per_beat_sec": float(elapsed_by_shot[int(s)]) / max(1, int(clean_np.shape[0])),
                    "latency_per_512beat_sec": float(elapsed_by_shot[int(s)]) / max(1, int(clean_np.shape[0])),
                    "device": str(device),
                    "batch_size": int(args.batch_size),
                    "checkpoint_path": str((repo / ckpt).resolve()),
                    "preprocessing_path": preprocessing_path,
                    "subset": subset_meta,
                    "row_indices": row_idx[: pred_np.shape[0]].astype(int).tolist() if str(args.split) == "val" else [],
                    "per_record": per_record,
                    "morphology_panels": morphology,
                    **metrics,
                }
                result["results"].append(row)
        result["status"] = "ok" if not result["blockers"] else "blocked"
        if not bool(args.run_eval):
            result["status"] = "dry_run_ok" if not result["blockers"] else "dry_run_blocked"
            result["blockers"].append("Evaluation not run because --run_eval was not supplied; this avoids touching test data before evaluation approval.")
    except Exception as exc:
        result["status"] = "blocked"
        result["blockers"].append(repr(exc))
        result["traceback"] = traceback.format_exc(limit=40)
    finally:
        os.chdir(cwd)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    _write_md(out_md, result)
    if bool(args.run_eval) and eval_role == "test":
        append_public_test_evaluation(
            str(args.evaluation_log),
            script=Path(__file__).name,
            role="test",
            noise_versions=noise_types,
            methods=[f"DeScoD-{s}" for s in shots],
            model="DeScoD",
            reason=args.evaluation_reason,
            metrics_summary={"rows": result.get("results", [])},
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
