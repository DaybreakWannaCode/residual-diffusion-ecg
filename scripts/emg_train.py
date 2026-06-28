#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from train_o2_residual_diffusion import (
    CardDiffConfig,
    CardDiffNet,
    bridge_loss,
    clone_state,
    load_state_for_eval,
    make_tensor_dict,
    predict_numpy,
    update_ema_state,
)

FS = 2000.0


def bp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=1).astype(np.float32)


def norm_abs(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x / scale).astype(np.float32)


def build_arrays(clean: np.ndarray, noisy: np.ndarray) -> Dict[str, np.ndarray]:
    anchor = bp(noisy, 20.0, 500.0)
    cands = {"c30": bp(noisy, 30.0, 500.0), "c40": bp(noisy, 40.0, 500.0), "c20_150": bp(noisy, 20.0, 150.0)}
    scale = (noisy.std(axis=1, keepdims=True) + 1e-8).astype(np.float32)
    center = np.zeros_like(scale)
    chans = [norm_abs(noisy, scale), norm_abs(anchor, scale)]
    for c in cands.values():
        chans.append(norm_abs(c, scale))
        chans.append(norm_abs(c - anchor, scale))
    condition = np.stack(chans, axis=1).astype(np.float32)
    return {
        "clean": clean.astype(np.float32),
        "noisy": noisy.astype(np.float32),
        "anchor": anchor,
        "iir": anchor,
        "scale": scale,
        "center": center,
        "clean_norm": norm_abs(clean, scale),
        "noisy_norm": norm_abs(noisy, scale),
        "anchor_norm": norm_abs(anchor, scale),
        "residual_norm": norm_abs(clean - anchor, scale),
        "condition": condition,
    }


def emg_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    def snr(ref, est):
        return 10.0 * np.log10((np.sum(ref ** 2, 1) + 1e-12) / (np.sum((est - ref) ** 2, 1) + 1e-12))
    snr_imp = float(np.mean(snr(clean, pred) - snr(clean, noisy)))
    rmse = float(np.sqrt(np.mean((pred - clean) ** 2)))
    arv = lambda x: np.mean(np.abs(x), axis=1)
    arv_rmse = float(np.sqrt(np.mean((arv(pred) - arv(clean)) ** 2)))
    f = np.fft.rfftfreq(clean.shape[1], d=1.0 / FS)
    def mf(x):
        P = np.abs(np.fft.rfft(x, axis=1)) ** 2
        return np.sum(f[None, :] * P, 1) / (np.sum(P, 1) + 1e-12)
    mf_rmse = float(np.sqrt(np.mean((mf(pred) - mf(clean)) ** 2)))
    return {"snr_imp": snr_imp, "rmse": rmse, "arv_rmse": arv_rmse, "mf_rmse": mf_rmse}


def iterate(arrays: Dict[str, np.ndarray], idx: np.ndarray, device) -> Dict[str, torch.Tensor]:
    sub = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[0] == arrays["clean"].shape[0] else v) for k, v in arrays.items()}
    return make_tensor_dict(sub, device)


def predict_arrays(arrays, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[0] == arrays["clean"].shape[0] else v) for k, v in arrays.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default="external_data/emg_ecg_artifact.npz")
    p.add_argument("--model_dir", default="models/emg_o2_recipe")
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max_updates", type=int, default=12000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=20260527)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    d = np.load(args.npz, allow_pickle=True)
    subj = d["train_subject"].astype(str)
    uniq = sorted(set(subj))
    rng = np.random.default_rng(args.seed)
    val_subj = set(rng.choice(uniq, size=4, replace=False).tolist())
    tr_mask = ~np.isin(subj, list(val_subj)); va_mask = np.isin(subj, list(val_subj))
    arr_tr = build_arrays(d["train_clean"][tr_mask], d["train_noisy"][tr_mask])
    arr_va = build_arrays(d["train_clean"][va_mask], d["train_noisy"][va_mask])
    n_tr = arr_tr["clean"].shape[0]
    cond_ch = arr_tr["condition"].shape[1]
    print(f"train {n_tr} val {arr_va['clean'].shape[0]} cond_channels {cond_ch} val_subj {sorted(val_subj)}", flush=True)

    cfg = CardDiffConfig(cond_channels=cond_ch, width=48, blocks=12, kernel=15, time_dim=128,
                         dropout=0.0, z_std=0.10, bridge_type="flow", dct_head_k=32,
                         training_mode="endpoint_flow", target_mode="anchor_residual")
    model = CardDiffNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ema = clone_state(model)
    weights = dict(recon_weight=0.60, cosine_weight=0.25, derivative_weight=0.08, second_derivative_weight=0.01,
                   spectral_weight=0.02, band_spectral_weight=0.02, safety_weight=0.02,
                   endpoint_mode="stochastic_endpoint_flow", endpoint_weight=0.50, endpoint_fraction=0.50,
                   endpoint_t_min=0.85, endpoint_t_max=1.00)

    best = {"snr_imp": -1e9}
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        for pos in range(0, n_tr, args.batch_size):
            sel = order[pos:pos + args.batch_size]
            batch = iterate(arr_tr, sel, device)
            loss, _ = bridge_loss(model, batch, **weights)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema_state(ema, model, decay=0.995)
            updates += 1
        restore = load_state_for_eval(model, ema)
        pred, _ = predict_numpy(model, predict_arrays(arr_va, np.arange(arr_va["clean"].shape[0])),
                                device=device, batch_size=512, steps=1, k_shot=1, start_mode="noise", sampler="euler")
        if restore is not None:
            model.load_state_dict(restore)
        m = emg_metrics(arr_va["clean"], arr_va["noisy"], pred)
        print(f"epoch={epoch} updates={updates} loss={float(loss):.4f} val_snr_imp={m['snr_imp']:.3f} rmse={m['rmse']:.3f} arv_rmse={m['arv_rmse']:.3f} mf_rmse={m['mf_rmse']:.2f}", flush=True)
        if m["snr_imp"] > best["snr_imp"]:
            best = {**m, "epoch": epoch}
            torch.save({"model_state": copy.deepcopy(ema), "config": cfg.to_mapping(), "cond_channels": cond_ch,
                        "best": best, "val_subj": sorted(val_subj)}, Path(args.model_dir) / "model_best.pt")
        if updates >= args.max_updates:
            break

    print(json.dumps({"status": "ok", "best": best}, indent=2))


if __name__ == "__main__":
    main()
