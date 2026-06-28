#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

try:
    from deepfilter_dataset_io import DEFAULT_NPZ, file_sha256, load_role_arrays
    from train_o2_residual_diffusion import (
        CardDiffConfig,
        CardDiffNet,
        anchor_from_weights,
        apply_lowrank_coeff_targets,
        apply_split_baseline_local_targets,
        build_card_arrays,
        build_candidates,
        canonical_anchor_mode,
        canonical_target_mode,
        exact_metrics,
        per_sample_prd,
        pick_device,
        predict_numpy,
        predict_posterior_numpy,
        residual_stats,
        validation_score,
    )
except ImportError:
    from .deepfilter_dataset_io import DEFAULT_NPZ, file_sha256, load_role_arrays
    from .train_o2_residual_diffusion import (
        CardDiffConfig,
        CardDiffNet,
        anchor_from_weights,
        apply_lowrank_coeff_targets,
        apply_split_baseline_local_targets,
        build_card_arrays,
        build_candidates,
        canonical_anchor_mode,
        canonical_target_mode,
        exact_metrics,
        per_sample_prd,
        pick_device,
        predict_numpy,
        predict_posterior_numpy,
        residual_stats,
        validation_score,
    )


def require_test_ack(split: str, ack: bool, evaluation_log: str) -> None:
    if str(split) != "test":
        return
    if not bool(ack):
        raise SystemExit("--ack_released_test_evaluation is required for split=test")
    if not str(evaluation_log):
        raise SystemExit("--evaluation_log is required for split=test")


def parse_steps(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if str(x).strip()]


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def load_checkpoint(path: str, device: torch.device) -> Tuple[CardDiffNet, Dict[str, object]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = CardDiffConfig(**ckpt["config"])
    model = CardDiffNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def load_eval_role(args: argparse.Namespace, ckpt: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    split = str(args.split)
    npz = args.npz or ckpt.get("npz") or DEFAULT_NPZ
    noise_version = int(args.noise_version or ckpt.get("noise_version", "1"))
    if split == "test":
        role = load_role_arrays(npz, role="test", noise_version=noise_version)
        idx = np.arange(role.clean.shape[0], dtype=np.int64)
        if int(args.max_rows) > 0:
            idx = idx[: int(args.max_rows)]
            role = load_role_arrays(npz, role="test", noise_version=noise_version, indices=idx)
        meta = {"split": "test", "role": "test", "indices": idx.astype(int).tolist(), "test_evaluation_required": True}
        return role.clean, role.noisy, role.records, meta
    if split not in {"val", "train", "all_train"}:
        raise ValueError(f"Unsupported split {split!r}")
    if split == "val":
        idx = np.asarray(ckpt["val_indices"], dtype=np.int64)
    elif split == "train":
        idx = np.asarray(ckpt["train_indices"], dtype=np.int64)
    else:
        idx = None
    if idx is not None and int(args.max_rows) > 0:
        idx = idx[: int(args.max_rows)]
    role = load_role_arrays(npz, role="train", noise_version=noise_version, indices=idx)
    meta = {
        "split": split,
        "role": "train",
        "rows": int(role.clean.shape[0]),
        "uses_checkpoint_indices": split in {"val", "train"},
        "test_rows_used": False,
    }
    return role.clean, role.noisy, role.records, meta


def candidate_metrics(clean: np.ndarray, noisy: np.ndarray, candidates: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {
        "noisy": exact_metrics(clean, noisy, noisy, iir=candidates.get("iir")),
    }
    for name, pred in candidates.items():
        out[name] = exact_metrics(clean, noisy, pred, iir=candidates.get("iir"))
    return out


def per_record_summary(clean: np.ndarray, pred: np.ndarray, records: np.ndarray, iir: np.ndarray | None = None, anchor: np.ndarray | None = None) -> List[Dict[str, object]]:
    records = np.asarray(records, dtype=object).astype(str)
    rows: List[Dict[str, object]] = []
    prd = per_sample_prd(clean, pred)
    cos = np.sum(clean * pred, axis=1) / (np.sqrt(np.sum(clean**2, axis=1) * np.sum(pred**2, axis=1)) + 1e-12)
    iir_prd = per_sample_prd(clean, iir) if iir is not None else None
    anchor_prd = per_sample_prd(clean, anchor) if anchor is not None else None
    for record in sorted(set(records.tolist())):
        mask = records == record
        row = {"record": record, "rows": int(mask.sum()), "prd": float(np.mean(prd[mask])), "cosine": float(np.mean(cos[mask]))}
        if iir_prd is not None:
            row["iir_prd"] = float(np.mean(iir_prd[mask]))
            row["prd_delta_vs_iir"] = float(row["prd"] - row["iir_prd"])
        if anchor_prd is not None:
            row["anchor_prd"] = float(np.mean(anchor_prd[mask]))
            row["prd_delta_vs_anchor"] = float(row["prd"] - row["anchor_prd"])
        rows.append(row)
    rows.sort(key=lambda row: float(row["prd"]), reverse=True)
    return rows


def tail_and_scatter(clean: np.ndarray, pred: np.ndarray, iir: np.ndarray, records: np.ndarray) -> Dict[str, object]:
    card_prd = per_sample_prd(clean, pred)
    iir_prd = per_sample_prd(clean, iir)
    records = np.asarray(records, dtype=object).astype(str)
    scatter = [
        {
            "row": int(i),
            "record": str(records[i]),
            "card_prd": float(card_prd[i]),
            "iir_prd": float(iir_prd[i]),
            "prd_delta_card_minus_iir": float(card_prd[i] - iir_prd[i]),
        }
        for i in range(int(card_prd.shape[0]))
    ]
    return {
        "card_prd_percentiles": {
            "p90": float(np.percentile(card_prd, 90.0)),
            "p95": float(np.percentile(card_prd, 95.0)),
            "p99": float(np.percentile(card_prd, 99.0)),
        },
        "iir_prd_percentiles": {
            "p90": float(np.percentile(iir_prd, 90.0)),
            "p95": float(np.percentile(iir_prd, 95.0)),
            "p99": float(np.percentile(iir_prd, 99.0)),
        },
        "scatter_card_vs_iir_prd": scatter,
    }


def write_failure_plots(
    out_dir: Path,
    clean: np.ndarray,
    noisy: np.ndarray,
    pred: np.ndarray,
    records: np.ndarray,
    *,
    top_k: int,
    tag: str,
) -> List[str]:
    if int(top_k) <= 0:
        return []
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    prd = per_sample_prd(clean, pred)
    order = np.argsort(prd)[::-1][: int(top_k)]
    paths: List[str] = []

    def draw_trace(draw: "ImageDraw.ImageDraw", values: np.ndarray, color: tuple[int, int, int], box: tuple[int, int, int, int]) -> None:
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
            draw.line(pts, fill=color, width=2)

    for rank, idx in enumerate(order, start=1):
        width, height = 1000, 420
        margin = 50
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        box = (margin, 70, width - margin, height - margin)
        draw.rectangle(box, outline=(210, 210, 210))
        for frac in (0.25, 0.50, 0.75):
            y = box[1] + int(round(frac * (box[3] - box[1])))
            draw.line([(box[0], y), (box[2], y)], fill=(235, 235, 235), width=1)
        draw_trace(draw, noisy[idx], (180, 180, 180), box)
        draw_trace(draw, clean[idx], (20, 90, 190), box)
        draw_trace(draw, pred[idx], (210, 80, 40), box)
        draw.text((margin, 18), f"{tag} rank {rank} row {int(idx)} record {str(records[idx])} PRD {float(prd[idx]):.2f}", fill=(0, 0, 0))
        draw.text((margin, height - 28), "blue=clean  gray=noisy  orange=CARD-Diff", fill=(0, 0, 0))
        path = out_dir / f"{tag}_failure_rank{rank:02d}_row{int(idx)}.png"
        img.save(path)
        paths.append(str(path.resolve()))
    return paths


def write_morphology_panels(
    out_dir: Path,
    clean: np.ndarray,
    noisy: np.ndarray,
    iir: np.ndarray,
    anchor: np.ndarray,
    pred: np.ndarray,
    records: np.ndarray,
    *,
    tag: str,
    n_each: int = 12,
) -> Dict[str, object]:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return {"status": "skipped", "reason": "Pillow unavailable"}
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    iir = np.asarray(iir, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    records = np.asarray(records, dtype=object).astype(str)
    card_prd = per_sample_prd(clean, pred)
    iir_prd = per_sample_prd(clean, iir)
    delta = card_prd - iir_prd
    order = np.argsort(delta)
    n_each = min(int(n_each), int(order.size))
    mid = int(order.size // 2)
    half = n_each // 2
    selections = {
        "best": order[:n_each],
        "median": order[max(0, mid - half) : max(0, mid - half) + n_each],
        "worst": order[-n_each:][::-1],
    }
    colors = {
        "clean": (20, 90, 190),
        "noisy": (170, 170, 170),
        "iir": (70, 150, 70),
        "anchor": (130, 80, 190),
        "card": (215, 80, 40),
        "err_iir": (70, 150, 70),
        "err_anchor": (130, 80, 190),
        "err_card": (215, 80, 40),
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

    outputs: Dict[str, object] = {"status": "ok", "panels": {}, "metadata": {}}
    for group, idxs in selections.items():
        row_h = 132
        width = 1500
        height = 70 + row_h * len(idxs)
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 18), f"{tag} {group} {len(idxs)} by PRD delta vs IIR", fill=(0, 0, 0))
        draw.text((650, 18), "signals: blue clean, gray noisy, green IIR, purple anchor, orange CARD; errors below", fill=(0, 0, 0))
        meta_rows = []
        for row_i, idx in enumerate(idxs):
            y0 = 58 + row_i * row_h
            sig_box = (310, y0 + 8, width - 30, y0 + 64)
            err_box = (310, y0 + 76, width - 30, y0 + 122)
            draw.text(
                (20, y0 + 12),
                f"row {int(idx)} rec {records[idx]}\nCARD {card_prd[idx]:.2f} IIR {iir_prd[idx]:.2f}\ndelta {delta[idx]:+.2f}",
                fill=(0, 0, 0),
            )
            draw.rectangle(sig_box, outline=(220, 220, 220))
            draw.rectangle(err_box, outline=(220, 220, 220))
            row_min = np.min([clean[idx], noisy[idx], iir[idx], anchor[idx], pred[idx]])
            row_max = np.max([clean[idx], noisy[idx], iir[idx], anchor[idx], pred[idx]])

            def scaled(v: np.ndarray) -> np.ndarray:
                return (np.asarray(v) - row_min) / max(row_max - row_min, 1e-12)

            draw_trace(draw, scaled(noisy[idx]), colors["noisy"], sig_box)
            draw_trace(draw, scaled(clean[idx]), colors["clean"], sig_box, width=2)
            draw_trace(draw, scaled(iir[idx]), colors["iir"], sig_box)
            draw_trace(draw, scaled(anchor[idx]), colors["anchor"], sig_box)
            draw_trace(draw, scaled(pred[idx]), colors["card"], sig_box, width=2)
            err_stack = np.concatenate([clean[idx] - iir[idx], clean[idx] - anchor[idx], clean[idx] - pred[idx]])
            err_min = float(np.min(err_stack))
            err_max = float(np.max(err_stack))

            def err_scaled(v: np.ndarray) -> np.ndarray:
                return (np.asarray(v) - err_min) / max(err_max - err_min, 1e-12)

            draw_trace(draw, err_scaled(clean[idx] - iir[idx]), colors["err_iir"], err_box)
            draw_trace(draw, err_scaled(clean[idx] - anchor[idx]), colors["err_anchor"], err_box)
            draw_trace(draw, err_scaled(clean[idx] - pred[idx]), colors["err_card"], err_box, width=2)
            meta_rows.append(
                {
                    "row": int(idx),
                    "record": str(records[idx]),
                    "card_prd": float(card_prd[idx]),
                    "iir_prd": float(iir_prd[idx]),
                    "prd_delta_card_minus_iir": float(delta[idx]),
                }
            )
        path = out_dir / f"{tag}_{group}_morphology_panel.png"
        img.save(path)
        outputs["panels"][group] = str(path.resolve())
        outputs["metadata"][group] = meta_rows
    meta_path = out_dir / f"{tag}_morphology_metadata.json"
    meta_path.write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n")
    outputs["metadata_json"] = str(meta_path.resolve())
    return outputs


def write_md(path: Path, result: Dict[str, object]) -> None:
    lines = [
        "# CARD-Diff DeepFilter Evaluation",
        "",
        f"- Split: {result.get('split')}",
        f"- Noise version: {result.get('noise_version')}",
        f"- Checkpoint: `{result.get('checkpoint')}`",
        f"- Parameters: {result.get('params')}",
        f"- Rows: {result.get('rows')}",
        f"- Test evaluation: {result.get('test_evaluation')}",
        "",
        "## CARD-Diff",
        "",
        "| steps | k | start | PRD | cosine | SNR improvement | latency/beat | score |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in result.get("card_results", []):
        metrics = row["metrics"]
        lines.append(
            f"| {row['steps']} | {row['k_shot']} | {row['start_mode']} | {metrics['prd']:.4f} | {metrics['cosine']:.6f} | {metrics['snr_improvement']:.4f} | {metrics['latency_per_512beat_sec']:.6f}s | {row['score']:.4f} |"
        )
    lines.extend(["", "## Deterministic Candidates", "", "| method | PRD | cosine | SNR improvement | worse PRD than IIR |", "|---|---:|---:|---:|---:|"])
    for name, metrics in result.get("candidate_metrics", {}).items():
        lines.append(
            f"| {name} | {metrics['prd']:.4f} | {metrics['cosine']:.6f} | {metrics['snr_improvement']:.4f} | {metrics.get('worse_prd_than_iir_fraction', 0.0):.4f} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a frozen O2 residual diffusion checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--npz", default="")
    p.add_argument("--noise_version", default="")
    p.add_argument("--split", default="val", choices=["val", "train", "all_train", "test"])
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--steps", default="1,2,4,8,16,30")
    p.add_argument("--k_shot", type=int, default=1)
    p.add_argument("--sampler", default="", choices=["", "euler", "heun"])
    p.add_argument("--sampler_start", default="", choices=["", "zero", "noise"])
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--out_json", default="")
    p.add_argument("--out_md", default="")
    p.add_argument("--pred_out", default="", help="Optional .npy path for the best-scoring prediction array.")
    p.add_argument("--failure_plot_dir", default="")
    p.add_argument("--plot_failures", type=int, default=0)
    p.add_argument("--morphology_dir", default="")
    p.add_argument("--seed", type=int, default=20260527)
    p.add_argument("--ack_public_test_evaluation", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--ack_released_test_evaluation", action="store_true")
    p.add_argument("--evaluation_log", default="")
    p.add_argument("--evaluation_reason", default="")
    args = p.parse_args()

    require_test_ack(args.split, bool(args.ack_public_test_evaluation or args.ack_released_test_evaluation), str(args.evaluation_log))
    set_seed(int(args.seed))
    device = pick_device(str(args.device))
    model, ckpt = load_checkpoint(args.checkpoint, device)
    noise_version = int(args.noise_version or ckpt.get("noise_version", "1"))
    clean, noisy, records, split_meta = load_eval_role(args, ckpt)
    anchor_weights = {str(k): float(v) for k, v in ckpt["anchor_weights"].items()}
    condition_mode = str(ckpt.get("condition_mode", ckpt.get("train_args", {}).get("condition_mode", "full")))
    anchor_mode = canonical_anchor_mode(str(ckpt.get("anchor_mode", ckpt.get("train_args", {}).get("anchor_mode", "iir"))))
    target_mode = canonical_target_mode(str(getattr(model.config, "target_mode", ckpt.get("train_args", {}).get("target_mode", "anchor_residual"))))
    target_lowrank_k = int(getattr(model.config, "target_lowrank_k", ckpt.get("train_args", {}).get("target_lowrank_k", 0)))
    input_norm = str(ckpt.get("train_args", {}).get("input_norm", "scale_only"))
    arrays = build_card_arrays(
        clean,
        noisy,
        fs=float(ckpt.get("fs", 360.0)),
        anchor_weights=anchor_weights,
        candidate_names=ckpt.get("candidate_names"),
        condition_mode=condition_mode,
        anchor_mode=anchor_mode,
        target_mode=target_mode,
        target_lowrank_k=target_lowrank_k,
        input_norm=input_norm,
    )
    if target_mode in {"lowrank_coeff", "split_baseline_local"}:
        coeff_meta = ckpt.get("coefficient_target", {})
        if not isinstance(coeff_meta, dict) or "coeff_mean" not in coeff_meta or "coeff_std" not in coeff_meta:
            raise RuntimeError(f"{target_mode} checkpoint is missing coefficient_target coeff_mean/coeff_std metadata")
        apply_fn = apply_lowrank_coeff_targets if target_mode == "lowrank_coeff" else apply_split_baseline_local_targets
        apply_fn(
            arrays,
            k=int(target_lowrank_k),
            coeff_mean=np.asarray(coeff_meta["coeff_mean"], dtype=np.float32),
            coeff_std=np.asarray(coeff_meta["coeff_std"], dtype=np.float32),
            coeff_norm=str(coeff_meta.get("coeff_norm", ckpt.get("train_args", {}).get("coeff_norm", "standard"))),
        )
    candidates = build_candidates(noisy, fs=float(ckpt.get("fs", 360.0)))
    cand_metrics = candidate_metrics(clean, noisy, candidates)
    cand_metrics["anchor"] = exact_metrics(clean, noisy, arrays["anchor"], iir=arrays["iir"])
    diagnostic_weights = ckpt.get("split", {}).get("diagnostic_train_convex_weights", {}) if isinstance(ckpt.get("split", {}), dict) else {}
    if isinstance(diagnostic_weights, dict) and diagnostic_weights:
        train_convex_anchor = anchor_from_weights(candidates, {str(k): float(v) for k, v in diagnostic_weights.items()})
        cand_metrics["train_convex_anchor"] = exact_metrics(clean, noisy, train_convex_anchor, iir=arrays["iir"])

    sampler_meta = ckpt.get("sampler", {}) if isinstance(ckpt.get("sampler", {}), dict) else {}
    sampler = str(args.sampler or sampler_meta.get("sampler", "heun"))
    start_mode = str(args.sampler_start or sampler_meta.get("start_mode", "zero"))
    card_rows: List[Dict[str, object]] = []
    best_pred = None
    best_score = float("inf")
    for steps in parse_steps(args.steps):
        pred, timing = predict_numpy(
            model,
            arrays,
            device=device,
            batch_size=int(args.batch_size),
            steps=int(steps),
            k_shot=int(args.k_shot),
            start_mode=start_mode,
            sampler=sampler,
        )
        metrics = exact_metrics(clean, noisy, pred, iir=arrays["iir"])
        metrics.update(timing)
        metrics["rows"] = int(clean.shape[0])
        score = validation_score(metrics)
        card_rows.append({"steps": int(steps), "k_shot": int(args.k_shot), "sampler": sampler, "start_mode": start_mode, "score": float(score), "metrics": metrics})
        if score < best_score:
            best_score = float(score)
            best_pred = pred

    failure_paths: List[str] = []
    morphology = {}
    if best_pred is not None:
        if str(args.pred_out):
            pred_out = Path(args.pred_out)
            pred_out.parent.mkdir(parents=True, exist_ok=True)
            np.save(pred_out, np.asarray(best_pred, dtype=np.float32))
        plot_dir = Path(args.failure_plot_dir or Path(args.out_json or "outputs/card_diff_eval.json").with_suffix("").as_posix() + "_failures")
        failure_paths = write_failure_plots(plot_dir, clean, noisy, best_pred, records, top_k=int(args.plot_failures), tag=f"{args.split}_nv{noise_version}")
        if str(args.morphology_dir):
            morphology = write_morphology_panels(
                Path(args.morphology_dir),
                clean,
                noisy,
                arrays["iir"],
                arrays["anchor"],
                best_pred,
                records,
                tag=f"{args.split}_nv{noise_version}",
                n_each=12,
            )
    result = {
        "status": "ok",
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "npz": str(Path(args.npz or ckpt.get("npz") or DEFAULT_NPZ).expanduser().resolve()),
        "npz_sha256": file_sha256(args.npz or ckpt.get("npz") or DEFAULT_NPZ),
        "split": str(args.split),
        "split_meta": split_meta,
        "noise_version": int(noise_version),
        "rows": int(clean.shape[0]),
        "params": int(ckpt.get("params", 0)),
        "seed": int(args.seed),
        "card_results": card_rows,
        "candidate_metrics": cand_metrics,
        "condition_mode": condition_mode,
        "anchor_mode": anchor_mode,
        "target_mode": target_mode,
        "target_lowrank_k": int(target_lowrank_k),
        "residual_stats": {
            "iir": residual_stats(clean, arrays["iir"], records=records),
            "anchor": residual_stats(clean, arrays["anchor"], records=records),
        },
        "per_record_best": per_record_summary(clean, best_pred, records, iir=arrays["iir"], anchor=arrays["anchor"]) if best_pred is not None else [],
        "tail_and_scatter_best": tail_and_scatter(clean, best_pred, arrays["iir"], records) if best_pred is not None else {},
        "failure_plots": failure_paths,
        "prediction_path": str(Path(args.pred_out).expanduser().resolve()) if str(args.pred_out) else "",
        "morphology_panels": morphology,
        "test_evaluation": bool(args.split == "test"),
        "test_rows_used_for_model_selection": False,
    }
    out_json = Path(args.out_json or f"outputs/card_diff_eval_{args.split}_nv{noise_version}.json")
    out_md = Path(args.out_md or out_json.with_suffix(".md"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    write_md(out_md, result)
    if args.split == "test":
        evaluation_path = Path(args.evaluation_log)
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        evaluation_entry = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "script": Path(__file__).name,
            "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "npz": result["npz"],
            "npz_sha256": result["npz_sha256"],
            "split": "test",
            "noise_version": int(noise_version),
            "evaluation_reason": str(args.evaluation_reason),
            "rows": int(clean.shape[0]),
            "results": card_rows,
        }
        with evaluation_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evaluation_entry, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "out_json": str(out_json), "rows": int(clean.shape[0]), "card_results": card_rows}, indent=2))


if __name__ == "__main__":
    main()
