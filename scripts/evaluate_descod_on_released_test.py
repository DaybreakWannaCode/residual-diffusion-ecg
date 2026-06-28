#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

try:
    from deepfilter_dataset_io import file_sha256
    from descod_direct_evaluation import _per_record_metrics, _repo_commit, _write_morphology_panel
    from result_io_and_metrics import exact_metrics, json_default, per_sample_prd, write_json
    from ecg_filter_features import iir_batch
    from released_dataset_io import append_released_test_evaluation, load_role_noise, require_released_test_evaluation
except ImportError:
    from .deepfilter_dataset_io import file_sha256
    from .descod_direct_evaluation import _per_record_metrics, _repo_commit, _write_morphology_panel
    from .result_io_and_metrics import exact_metrics, json_default, per_sample_prd, write_json
    from .ecg_filter_features import iir_batch
    from .released_dataset_io import append_released_test_evaluation, load_role_noise, require_released_test_evaluation


ROOT = Path(__file__).resolve().parents[1]
NPZ_SHA256 = "6348d2bef336da5d63d8be9c73e736069120612face0141db2b5eed3225e1bd1"


def sha_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(contiguous.view(np.uint8))
    return h.hexdigest()


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def metric_row(label: str, clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray, iir: np.ndarray, *, latency_sec: float, params: int, nv: int, shots: int, diffusion_steps: int) -> Dict[str, Any]:
    m = exact_metrics(clean, noisy, pred.astype(np.float32), iir=iir)
    prd = per_sample_prd(clean, pred)
    noisy_prd = per_sample_prd(clean, noisy)
    return {
        "label": label,
        "model": label,
        "noise_type": int(nv),
        "noise_version": int(nv),
        "shots": int(shots),
        "passes": int(shots),
        "diffusion_steps": int(diffusion_steps),
        "rows": int(pred.shape[0]),
        "params": int(params),
        "prd": float(m["prd"]),
        "cosine": float(m["cosine"]),
        "ssd": float(m["ssd"]),
        "mad": float(m["mad"]),
        "snr_improvement": float(m["snr_improvement"]),
        "worse_iir": float(m.get("worse_iir", m.get("worse_prd_than_iir_fraction", 0.0))),
        "worse_prd_than_iir_fraction": float(m.get("worse_iir", m.get("worse_prd_than_iir_fraction", 0.0))),
        "worse_noisy": float(np.mean(prd > noisy_prd)),
        "p50": float(np.percentile(prd, 50)),
        "p90": float(np.percentile(prd, 90)),
        "p95": float(np.percentile(prd, 95)),
        "p99": float(np.percentile(prd, 99)),
        "prd_p90": float(np.percentile(prd, 90)),
        "prd_p95": float(np.percentile(prd, 95)),
        "prd_p99": float(np.percentile(prd, 99)),
        "latency_total_sec": float(latency_sec),
        "latency_per_window_sec": float(latency_sec) / max(1, int(pred.shape[0])),
        "latency_per_512beat_sec": float(latency_sec) / max(1, int(pred.shape[0])),
        "public_test_used": True,
    }


def write_md(path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "# Optimized Released DeScoD Same-Test Public Evaluation",
        "",
        f"- status: {payload['status']}",
        "- released test already used: true",
        "- no training/tuning/model changes: true",
        "- sampling optimization: shot1/3/5 derived from one shared stochastic sample bank per batch.",
        "",
        "| NV | shot | PRD | cosine | worse-IIR | worse-noisy | p95 | p99 | latency ms/window |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload.get("results", []):
        lines.append(
            f"| {row['noise_version']} | {row['shots']} | {row['prd']:.4f} | {row['cosine']:.6f} | {row['worse_iir']:.4f} | {row['worse_noisy']:.4f} | {row['p95']:.4f} | {row['p99']:.4f} | {row['latency_per_window_sec'] * 1000.0:.4f} |"
        )
    if payload.get("blockers"):
        lines.extend(["", "## Blockers", ""])
        lines.extend([f"- {b}" for b in payload["blockers"]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate released DeScoD checkpoints on the released test arrays.")
    p.add_argument("--repo", default="external_competitors/Score-based-ECG-Denoising")
    p.add_argument("--npz", default="outputs/deepfilter_trackA_original_train_test_meta.npz")
    p.add_argument("--noise_versions", default="1,2")
    p.add_argument("--shots", default="1,3,5")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--seed", type=int, default=20260527)
    p.add_argument("--out_dir", default="outputs/released_test_descod_reference")
    p.add_argument("--evaluation_log", default="outputs/released_test_descod_reference/released_test_evaluation_log.jsonl")
    p.add_argument("--ack_released_test_evaluation", action="store_true")
    args = p.parse_args()

    require_released_test_evaluation(role="test", ack=bool(args.ack_released_test_evaluation), evaluation_log=str(args.evaluation_log))
    repo = (ROOT / args.repo).resolve() if not Path(args.repo).is_absolute() else Path(args.repo).resolve()
    npz = (ROOT / args.npz).resolve() if not Path(args.npz).is_absolute() else Path(args.npz).resolve()
    out_dir = (ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if file_sha256(npz) != NPZ_SHA256:
        raise RuntimeError("NPZ SHA256 mismatch")
    shots = sorted({int(x) for x in str(args.shots).split(",") if x.strip()})
    max_shot = max(shots)
    nvs = [int(x) for x in str(args.noise_versions).split(",") if x.strip()]
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = pick_device(str(args.device))
    if device.type == "mps":
        probe = torch.ones(1, device=device)
        if probe.device.type != "mps":
            raise RuntimeError(f"MPS tensor placement failed: {probe.device}")

    result: Dict[str, Any] = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "status": "started",
        "repo": str(repo),
        "commit": _repo_commit(repo),
        "npz": str(npz),
        "npz_sha256": NPZ_SHA256,
        "noise_versions": nvs,
        "shots": shots,
        "max_shot": int(max_shot),
        "device": str(device),
        "batch_size": int(args.batch_size),
        "public_test_used": True,
        "no_training_or_tuning": True,
        "sampling_note": "shot1/3/5 derived from one shared stochastic sample bank per batch to avoid redundant inference",
        "model": {},
        "checkpoints": {},
        "results": [],
        "prediction_hashes": {},
        "blockers": [],
    }
    cwd = os.getcwd()
    try:
        sys.path.insert(0, str(repo))
        os.chdir(str(repo))
        try:
            __import__("torchsummary")
        except Exception:
            sys.modules["torchsummary"] = types.SimpleNamespace(summary=lambda *args, **kwargs: None)
        try:
            __import__("leaf_audio_pytorch.frontend")
        except Exception:
            leaf_pkg = types.ModuleType("leaf_audio_pytorch")
            leaf_frontend = types.ModuleType("leaf_audio_pytorch.frontend")
            setattr(leaf_pkg, "frontend", leaf_frontend)
            sys.modules["leaf_audio_pytorch"] = leaf_pkg
            sys.modules["leaf_audio_pytorch.frontend"] = leaf_frontend
        import yaml  # type: ignore
        from denoising_model_small import ConditionalModel  # type: ignore
        from main_model import DDPM  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore

        with open("config/base.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        base_model = ConditionalModel(config["train"]["feats"]).to(device)
        model = DDPM(base_model, config, str(device)).to(device)
        model.eval()
        params = int(sum(p.numel() for p in model.parameters()))
        result["model"] = {"params": params, "diffusion_steps": int(config["diffusion"]["num_steps"]), "feats": int(config["train"]["feats"])}
        for nv in nvs:
            ckpt = Path("check_points") / f"noise_type_{nv}" / "model.pth"
            result["checkpoints"][f"nv{nv}"] = {"path": str((repo / ckpt).resolve()), "exists": ckpt.exists()}
            if not ckpt.exists():
                result["blockers"].append(f"missing checkpoint {ckpt}")
                continue
            model.load_state_dict(torch.load(str(ckpt), map_location=device))
            model.eval()
            role = load_role_noise(npz, role="test", noise_version=int(nv))
            clean_np = np.asarray(role["clean"], dtype=np.float32)
            noisy_np = np.asarray(role["noisy"], dtype=np.float32)
            records = np.asarray(role["records"], dtype=object).astype(str)
            iir_np = iir_batch(noisy_np, fs=360.0).astype(np.float32)
            clean_t = torch.FloatTensor(clean_np[:, None, :])
            noisy_t = torch.FloatTensor(noisy_np[:, None, :])
            loader = DataLoader(TensorDataset(clean_t, noisy_t), batch_size=int(args.batch_size), shuffle=False, num_workers=0)
            pred_parts: Dict[int, List[np.ndarray]] = {s: [] for s in shots}
            elapsed_by_shot: Dict[int, float] = {s: 0.0 for s in shots}
            for clean_batch, noisy_batch in loader:
                noisy_batch = noisy_batch.to(device)
                acc = None
                start_for_shot: Dict[int, float] = {s: 0.0 for s in shots}
                for sample_i in range(1, int(max_shot) + 1):
                    t0 = time.perf_counter()
                    denoised = model.denoising(noisy_batch)
                    elapsed_sample = float(time.perf_counter() - t0)
                    acc = denoised if acc is None else acc + denoised
                    for s in shots:
                        if sample_i <= s:
                            elapsed_by_shot[s] += elapsed_sample
                    if sample_i in shots:
                        pred = (acc / float(sample_i)).permute(0, 2, 1).detach().cpu().numpy().squeeze(-1)
                        pred_parts[sample_i].append(pred.astype(np.float32))
            for s in shots:
                pred_np = np.concatenate(pred_parts[s], axis=0).astype(np.float32)
                pred_path = out_dir / f"descod_predictions_nv{nv}_shot{s}.npy"
                np.save(pred_path, pred_np)
                result["prediction_hashes"][f"nv{nv}_shot{s}"] = sha_array(pred_np)
                row = metric_row(
                    f"released DeScoD shot{s}",
                    clean_np,
                    noisy_np,
                    pred_np,
                    iir_np,
                    latency_sec=float(elapsed_by_shot[s]),
                    params=params,
                    nv=int(nv),
                    shots=int(s),
                    diffusion_steps=int(config["diffusion"]["num_steps"]),
                )
                row["checkpoint_path"] = str((repo / ckpt).resolve())
                row["pred_path"] = str(pred_path.resolve())
                row["per_record"] = _per_record_metrics(clean_np, pred_np, records, iir_np)
                if int(s) in {1, 3, 5}:
                    row["morphology_panels"] = _write_morphology_panel(
                        out_dir / f"descod_morphology_nv{nv}" / f"shot{s}",
                        clean_np,
                        noisy_np,
                        iir_np,
                        pred_np,
                        records,
                        title=f"descod_public_nv{nv}_shot{s}",
                    )
                result["results"].append(row)
            # Compatibility files for the consolidation script.
            compat = {
                **result,
                "noise_versions": [int(nv)],
                "noise_types": [int(nv)],
                "results": [r for r in result["results"] if int(r["noise_version"]) == int(nv)],
                "checkpoints": {str(nv): result["checkpoints"][f"nv{nv}"]},
            }
            write_json(out_dir / f"descod_released_test_eval_nv{nv}.json", compat)
            write_md(out_dir / f"descod_released_test_eval_nv{nv}.md", compat)
        result["status"] = "ok" if not result["blockers"] else "blocked"
    except Exception as exc:
        result["status"] = "blocked"
        result["blockers"].append(repr(exc))
        result["traceback"] = traceback.format_exc(limit=50)
    finally:
        os.chdir(cwd)
    write_json(out_dir / "descod_released_test_eval.json", result)
    write_md(out_dir / "descod_released_test_eval.md", result)
    append_released_test_evaluation(
        str(args.evaluation_log),
        script=Path(__file__).name,
        role="test",
        noise_versions=nvs,
        methods=[f"DeScoD-shot{s}" for s in shots],
        model="released DeScoD",
        reason="post-test frozen competitor same-row evaluation; no model changes",
        metrics_summary={"results": result.get("results", [])},
    )
    print(json.dumps(result, indent=2, default=json_default))


if __name__ == "__main__":
    main()
