#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

try:
    from deepfilter_torch_models import build_model
    from released_dataset_io import (
        append_released_test_evaluation,
        load_role_noise,
        require_released_test_evaluation,
    )
    from result_io_and_metrics import exact_metrics, per_sample_prd, write_json
    from ecg_filter_features import iir_batch
except ImportError:  # pragma: no cover
    from .deepfilter_torch_models import build_model
    from .released_dataset_io import (
        append_released_test_evaluation,
        load_role_noise,
        require_released_test_evaluation,
    )
    from .result_io_and_metrics import exact_metrics, per_sample_prd, write_json
    from .ecg_filter_features import iir_batch


def sha_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(contiguous.view(np.uint8))
    return h.hexdigest()


@torch.no_grad()
def predict(model: torch.nn.Module, noisy: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outs = []
    for pos in range(0, noisy.shape[0], batch_size):
        x = torch.tensor(noisy[pos : pos + batch_size], dtype=torch.float32, device=device)[:, None, :]
        outs.append(model(x)[:, 0, :].cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def metric_bundle(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray) -> Dict[str, float]:
    m = exact_metrics(clean, noisy, pred, iir=iir)
    prd = per_sample_prd(clean, pred)
    m.update({"p50": float(np.percentile(prd, 50)), "p90": float(np.percentile(prd, 90)), "p95": float(np.percentile(prd, 95)), "p99": float(np.percentile(prd, 99))})
    return m


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a DeepFilter-zoo baseline on the released test set.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--npz", default="outputs/deepfilter_trackA_original_train_test_meta.npz")
    p.add_argument("--noise_versions", default="1,2")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--out_dir", default="outputs/released_test_deepfilter_reference")
    p.add_argument("--label", default="DeepFilter")
    p.add_argument("--ack_released_test_evaluation", action="store_true")
    p.add_argument("--evaluation_log", default="outputs/released_test_deepfilter_reference/released_test_evaluation_log.jsonl")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_released_test_evaluation(role="test", split="test", ack=bool(args.ack_released_test_evaluation), evaluation_log=str(args.evaluation_log))

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(str(ckpt.get("model_name", "deepfilter"))).to(device)
    model.load_state_dict(ckpt["model_state"])
    noise_versions = [int(x) for x in str(args.noise_versions).split(",") if x.strip()]

    results: Dict[str, Any] = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "status": "ok",
        "label": str(args.label),
        "model_name": str(ckpt.get("model_name", "deepfilter")),
        "params": int(ckpt.get("params", sum(q.numel() for q in model.parameters()))),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "public_test_used": True,
        "no_training_or_tuning_on_test": True,
        "noise_versions": {},
        "prediction_hashes": {},
    }

    preds: Dict[int, np.ndarray] = {}
    cleans: List[np.ndarray] = []
    noisys: List[np.ndarray] = []
    iirs: List[np.ndarray] = []
    for nv in noise_versions:
        role = load_role_noise(args.npz, "test", nv)
        clean = np.asarray(role["clean"], dtype=np.float32)
        noisy = np.asarray(role["noisy"], dtype=np.float32)
        iir = iir_batch(noisy, fs=360.0).astype(np.float32)
        pred = predict(model, noisy, device, int(args.batch_size))
        np.save(out_dir / f"deepfilter_predictions_nv{nv}.npy", pred)
        preds[nv] = pred
        cleans.append(clean)
        noisys.append(noisy)
        iirs.append(iir)
        results["noise_versions"][f"nv{nv}"] = {"rows": int(clean.shape[0]), "metrics": metric_bundle(clean, noisy, pred, iir)}
        results["prediction_hashes"][f"nv{nv}"] = sha_array(pred)

    cc = np.concatenate(cleans, axis=0)
    nn_ = np.concatenate(noisys, axis=0)
    pp = np.concatenate([preds[nv] for nv in noise_versions], axis=0)
    ii = np.concatenate(iirs, axis=0)
    results["combined"] = {"rows": int(cc.shape[0]), "metrics": metric_bundle(cc, nn_, pp, ii), "prediction_hash": sha_array(pp)}

    write_json(out_dir / "deepfilter_released_test_eval.json", results)
    lines = [
        f"# {args.label} Released-Test Evaluation",
        "",
        f"- model: {results['model_name']}  ({results['params']:,} params)",
        f"- checkpoint: `{results['checkpoint']}`",
        "",
        "| version | PRD | cosine | SSD | MAD | SNR+ | worse-IIR | p95 | p99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nv in noise_versions:
        m = results["noise_versions"][f"nv{nv}"]["metrics"]
        lines.append(f"| nv{nv} | {m['prd']:.4f} | {m['cosine']:.6f} | {m['ssd']:.4f} | {m['mad']:.4f} | {m['snr_improvement']:.4f} | {m.get('worse_iir', float('nan')):.4f} | {m['p95']:.4f} | {m['p99']:.4f} |")
    m = results["combined"]["metrics"]
    lines.append(f"| combined | {m['prd']:.4f} | {m['cosine']:.6f} | {m['ssd']:.4f} | {m['mad']:.4f} | {m['snr_improvement']:.4f} | {m.get('worse_iir', float('nan')):.4f} | {m['p95']:.4f} | {m['p99']:.4f} |")
    (out_dir / "deepfilter_released_test_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    append_released_test_evaluation(str(args.evaluation_log), created=results["created"], label=str(args.label), checkpoint=results["checkpoint"], combined_prd=results["combined"]["metrics"]["prd"], prediction_hash=results["combined"]["prediction_hash"])
    print(json.dumps({"status": "ok", "label": args.label, "params": results["params"], "combined_prd": results["combined"]["metrics"]["prd"], "combined_p99": results["combined"]["metrics"]["p99"]}, indent=2))


if __name__ == "__main__":
    main()
