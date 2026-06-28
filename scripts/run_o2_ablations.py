#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
NPZ = "outputs/deepfilter_trackA_original_train_test_meta.npz"
VAL_JSON = "outputs/card_diff_phase15_fixed_validation_records.json"

BASE_FLAGS = {
    "--npz": NPZ, "--noise_version": "1", "--max_train_rows": "8192",
    "--subset_mode": "random", "--subset_seed": "20260527", "--split_mode": "record",
    "--val_records_json": VAL_JSON, "--val_records_key": "validation_records",
    "--anchor_mode": "iir", "--batch_size": "128", "--eval_batch_size": "512",
    "--train_eval_rows": "2048", "--lr": "0.0002", "--weight_decay": "0.0001",
    "--grad_clip": "1.0", "--seed": "20260527", "--width": "48", "--blocks": "12",
    "--kernel": "15", "--time_dim": "128", "--dropout": "0.0", "--z_std": "0.10",
    "--dct_head_k": "32", "--bridge_type": "flow", "--condition_mode": "full",
    "--recon_weight": "0.60", "--cosine_weight": "0.25", "--derivative_weight": "0.08",
    "--second_derivative_weight": "0.01", "--spectral_weight": "0.02",
    "--band_spectral_weight": "0.02", "--safety_weight": "0.02",
    "--endpoint_mode": "stochastic_endpoint_flow", "--endpoint_weight": "0.50",
    "--endpoint_fraction": "0.50", "--endpoint_t_min": "0.85", "--endpoint_t_max": "1.00",
    "--eval_steps": "1", "--eval_k_shot": "1", "--sampler": "euler",
    "--sampler_start": "noise", "--use_ema": None, "--ema_decay": "0.995",
    "--warmup_updates": "1000",
}

# None = valueless flag; "__del__" drops the flag
VARIANTS: Dict[str, Dict[str, object]] = {
    "baseline": {},
    "no_anchor": {"--anchor_mode": "identity"},
    "no_endpoint": {"--endpoint_mode": "off", "--endpoint_weight": "0.0", "--endpoint_fraction": "0.0"},
    "endpoint_simple": {"--endpoint_mode": "simple"},
    "no_dct_head": {"--dct_head_k": "0"},
    "flow_mse_only": {"--cosine_weight": "0.0", "--derivative_weight": "0.0", "--second_derivative_weight": "0.0", "--spectral_weight": "0.0", "--band_spectral_weight": "0.0", "--safety_weight": "0.0"},
    "vpred_bridge": {"--bridge_type": "vpred"},
    "no_multiprior": {"--condition_mode": "noisy_anchor"},
}


def build_cmd(flags: Dict[str, object]) -> List[str]:
    cmd = [PY, "-u", "scripts/train_o2_residual_diffusion.py"]
    for k, v in flags.items():
        if v == "__del__":
            continue
        cmd.append(k)
        if v is not None:
            cmd.append(str(v))
    return cmd


def run_variant(name: str, overrides: Dict[str, object], *, device: str, max_updates: int, epochs: int, log_dir: Path) -> Dict[str, object]:
    flags = dict(BASE_FLAGS)
    for k, v in overrides.items():
        if v == "__del__":
            flags.pop(k, None)
        else:
            flags[k] = v
    model_dir = ROOT / f"models/o2_ablations/{name}"
    flags.update({
        "--run_name": f"o2_abl_{name}", "--model_dir": str(model_dir),
        "--report_dir": str(ROOT / f"outputs/o2_ablations/{name}"),
        "--val_records_out": str(model_dir / "validation_records.json"),
        "--epochs": str(epochs), "--steps_per_epoch": "500", "--max_updates": str(max_updates),
        "--device": device,
    })
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{name}.log"
    print(f"[ablation] training {name} -> {log_path}", flush=True)
    with open(log_path, "w") as lf:
        rc = subprocess.run(build_cmd(flags), cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT).returncode
    ckpt = model_dir / "model_best.pt"
    if rc != 0 or not ckpt.exists():
        return {"variant": name, "status": "failed", "rc": rc, "log": str(log_path)}

    import torch
    rec = torch.load(ckpt, map_location="cpu", weights_only=False)["best"]["metrics"]
    res: Dict[str, object] = {"variant": name, "status": "ok", "recorded_val_prd_step1": float(rec["prd"]), "recorded_val_cos_step1": float(rec["cosine"])}

    eval_json = ROOT / f"outputs/o2_ablations/{name}/eval_val_steps.json"
    eval_cmd = [PY, "scripts/evaluate_o2_residual_diffusion.py", "--checkpoint", str(ckpt), "--npz", NPZ,
                "--noise_version", "1", "--split", "val", "--steps", "1,2,4", "--k_shot", "1",
                "--sampler", "euler", "--sampler_start", "noise", "--device", device, "--batch_size", "512",
                "--out_json", str(eval_json), "--seed", "20260527"]
    er = subprocess.run(eval_cmd, cwd=str(ROOT), capture_output=True, text=True)
    if er.returncode == 0 and eval_json.exists():
        j = json.loads(eval_json.read_text())
        for row in j.get("card_results", j.get("results", [])):
            res[f"val_prd_step{row['steps']}"] = float(row["metrics"]["prd"])
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Run O2 component ablations.")
    p.add_argument("--device", default="mps")
    p.add_argument("--max_updates", type=int, default=8000, help="Reduced, equal budget for all variants.")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--only", default="", help="Comma-separated subset of variant names to run.")
    p.add_argument("--out", default="outputs/o2_ablations/ablation_summary")
    args = p.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(VARIANTS)
    log_dir = ROOT / "outputs/o2_ablations/logs"
    results = []
    for name in names:
        results.append(run_variant(name, VARIANTS[name], device=args.device, max_updates=args.max_updates, epochs=args.epochs, log_dir=log_dir))
        print(f"[ablation] {name}: {results[-1]}", flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"max_updates": args.max_updates, "results": results}, indent=2), encoding="utf-8")

    base = next((r for r in results if r["variant"] == "baseline" and r["status"] == "ok"), None)
    lines = [f"# O2 Ablations (equal budget: {args.max_updates} updates)", "",
             "| variant | val PRD step1 | step2 | step4 | Δ step1 vs baseline |", "|---|---:|---:|---:|---:|"]
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['variant']} | FAILED (rc={r.get('rc')}) | | | |"); continue
        s1 = r.get("val_prd_step1", r.get("recorded_val_prd_step1", float("nan")))
        s2 = r.get("val_prd_step2", float("nan")); s4 = r.get("val_prd_step4", float("nan"))
        d = (s1 - base.get("val_prd_step1", base.get("recorded_val_prd_step1"))) if base else float("nan")
        lines.append(f"| {r['variant']} | {s1:.3f} | {s2:.3f} | {s4:.3f} | {d:+.3f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
