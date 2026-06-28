#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_o2_residual_diffusion import CardDiffConfig, CardDiffNet, predict_numpy
from deepfilter_torch_models import build_model
from emg_train import build_arrays, emg_metrics


def o2_recipe_predict(ckpt_path: str, arrays, device) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = CardDiffConfig(**ck["config"])
    model = CardDiffNet(cfg).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    pred, _ = predict_numpy(model, arrays, device=device, batch_size=512, steps=1, k_shot=3, start_mode="noise", sampler="euler")
    return pred


def fcn_predict(ckpt_path: str, noisy: np.ndarray, device) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model("fcn_dae").to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    scale = noisy.std(axis=1, keepdims=True).astype(np.float32) + 1e-8
    outs = []
    with torch.no_grad():
        for pos in range(0, noisy.shape[0], 512):
            x = torch.tensor((noisy[pos:pos + 512] / scale[pos:pos + 512])[:, None, :], device=device)
            outs.append(model(x)[:, 0, :].cpu().numpy() * scale[pos:pos + 512])
    return np.concatenate(outs, axis=0).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default="external_data/emg_ecg_artifact.npz")
    p.add_argument("--o2_ckpt", default="models/emg_o2_recipe/model_best.pt")
    p.add_argument("--fcn_ckpt", default="models/emg_fcn/model_best.pt")
    p.add_argument("--device", default="mps")
    p.add_argument("--out", default="outputs/emg_generalization/emg_results.json")
    args = p.parse_args()

    device = torch.device(args.device)
    d = np.load(args.npz, allow_pickle=True)
    clean = d["test_clean"].astype(np.float32)
    noisy = d["test_noisy"].astype(np.float32)
    arrays = build_arrays(clean, noisy)

    results = {"n_test_windows": int(clean.shape[0]), "methods": {}}
    results["methods"]["Band-pass anchor"] = emg_metrics(clean, noisy, arrays["anchor"])
    if Path(args.fcn_ckpt).exists():
        results["methods"]["FCN-DAE"] = emg_metrics(clean, noisy, fcn_predict(args.fcn_ckpt, noisy, device))
    if Path(args.o2_ckpt).exists():
        results["methods"]["O2 recipe"] = emg_metrics(clean, noisy, o2_recipe_predict(args.o2_ckpt, arrays, device))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{'method':18s} {'SNRimp(dB)':>11s} {'RMSE':>8s} {'ARV-RMSE':>9s} {'MF-RMSE':>8s}")
    for name, m in results["methods"].items():
        print(f"{name:18s} {m['snr_imp']:>11.3f} {m['rmse']:>8.3f} {m['arv_rmse']:>9.3f} {m['mf_rmse']:>8.2f}")


if __name__ == "__main__":
    main()
