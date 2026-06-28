#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from deepfilter_torch_models import build_model
    from result_io_and_metrics import (
        exact_metrics,
        fixed_validation_indices,
        nonvalidation_indices,
        train_arrays_only,
    )
    from ecg_filter_features import iir_batch
except ImportError:  # pragma: no cover - allow running as a module
    from .deepfilter_torch_models import build_model
    from .result_io_and_metrics import (
        exact_metrics,
        fixed_validation_indices,
        nonvalidation_indices,
        train_arrays_only,
    )
    from .ecg_filter_features import iir_batch


def ssd_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sum((pred - target) ** 2, dim=-1).mean()


def combined_ssd_mad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    err2 = (pred - target) ** 2
    return (torch.sum(err2, dim=-1) + 50.0 * torch.amax(err2, dim=-1)).mean()


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def combined_huber_freq_loss(pred: torch.Tensor, target: torch.Tensor, fs: float = 360.0, delta: float = 0.05) -> torch.Tensor:
    err = pred - target
    sq = err ** 2
    lin = delta * (err.abs() - 0.5 * delta)
    huber = torch.where(err.abs() <= delta, sq, lin)
    w = torch.hann_window(pred.shape[-1], device=pred.device, dtype=pred.dtype)
    ps_t = (torch.fft.rfft(target * w, dim=-1).abs() ** 2) / fs
    ps_p = (torch.fft.rfft(pred * w, dim=-1).abs() ** 2) / fs
    a = ps_t - ps_t.mean(dim=-1, keepdim=True)
    b = ps_p - ps_p.mean(dim=-1, keepdim=True)
    corr = (a * b).sum(-1) / (torch.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)) + 1e-8)
    freq_w = torch.exp(1.0 - corr.abs().mean())
    cos = -F.cosine_similarity(pred, target, dim=-1).mean()
    return freq_w * huber.mean() + cos


LOSSES = {"deepfilter": combined_ssd_mad_loss, "fcn_dae": ssd_loss, "drnn": mse_loss, "tcdae": combined_huber_freq_loss}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_train_indices(all_train: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if int(max_rows) <= 0 or int(max_rows) >= all_train.size:
        return all_train
    rng = np.random.default_rng(int(seed))
    pick = rng.choice(all_train.size, size=int(max_rows), replace=False)
    return np.sort(all_train[pick])


@torch.no_grad()
def predict(model: torch.nn.Module, noisy: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outs = []
    for pos in range(0, noisy.shape[0], batch_size):
        x = torch.tensor(noisy[pos : pos + batch_size], dtype=torch.float32, device=device)[:, None, :]
        outs.append(model(x)[:, 0, :].cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def evaluate(model: torch.nn.Module, clean: np.ndarray, noisy: np.ndarray, device: torch.device, batch_size: int, loss_fn) -> Tuple[float, Dict[str, float]]:
    pred = predict(model, noisy, device, batch_size)
    iir = iir_batch(noisy, fs=360.0).astype(np.float32)
    metrics = exact_metrics(clean, noisy, pred, iir=iir)
    with torch.no_grad():
        p = torch.tensor(pred, dtype=torch.float32)
        t = torch.tensor(clean, dtype=torch.float32)
        vloss = float(loss_fn(p, t))
    return vloss, metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Train a DeepFilter-zoo baseline on the O2 split.")
    p.add_argument("--npz", default="outputs/deepfilter_trackA_original_train_test_meta.npz")
    p.add_argument("--noise_version", type=int, default=1)
    p.add_argument("--model", default="deepfilter", choices=["deepfilter", "fcn_dae", "drnn", "tcdae"])
    p.add_argument("--val_records_json", default="outputs/card_diff_phase15_fixed_validation_records.json")
    p.add_argument("--model_dir", default="")
    p.add_argument("--max_train_rows", type=int, default=0, help="0 = all non-validation rows (DeepFilter native).")
    p.add_argument("--subset_seed", type=int, default=20260527)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max_epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr_patience", type=int, default=2)
    p.add_argument("--lr_factor", type=float, default=0.5)
    p.add_argument("--min_delta", type=float, default=0.05)
    p.add_argument("--min_lr", type=float, default=1e-10)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=20260527)
    args = p.parse_args()

    set_seed(int(args.seed))
    device = torch.device(args.device)
    model_dir = Path(args.model_dir or f"models/deepfilter_baseline_{args.model}_nv{args.noise_version}")
    model_dir.mkdir(parents=True, exist_ok=True)

    data = train_arrays_only(args.npz, noise_version=int(args.noise_version))
    clean = data["clean"]
    noisy = data["noisy"]
    records = data["records"]

    val_idx, _, val_records = fixed_validation_indices(records, args.val_records_json)
    train_all = nonvalidation_indices(records, val_records)
    train_idx = select_train_indices(train_all, int(args.max_train_rows), int(args.subset_seed))
    print(f"[deepfilter-train] model={args.model} nv={args.noise_version} train_rows={train_idx.size} val_rows={val_idx.size} val_records={len(val_records)}", flush=True)

    Xtr, Ytr = noisy[train_idx], clean[train_idx]
    Xva, Yva = noisy[val_idx], clean[val_idx]

    model = build_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = LOSSES[args.model]
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=float(args.lr_factor), patience=int(args.lr_patience), min_lr=float(args.min_lr))

    best_vloss = float("inf")
    best_metrics: Dict[str, float] = {}
    best_epoch = -1
    bad_epochs = 0
    history = []
    rng = np.random.default_rng(int(args.seed))

    for epoch in range(1, int(args.max_epochs) + 1):
        model.train()
        order = rng.permutation(train_idx.size)
        losses = []
        for pos in range(0, order.size, int(args.batch_size)):
            sel = order[pos : pos + int(args.batch_size)]
            x = torch.tensor(Xtr[sel], dtype=torch.float32, device=device)[:, None, :]
            y = torch.tensor(Ytr[sel], dtype=torch.float32, device=device)[:, None, :]
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred[:, 0, :], y[:, 0, :])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        vloss, metrics = evaluate(model, Yva, Xva, device, int(args.batch_size), loss_fn)
        sched.step(vloss)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": vloss, "val_prd": metrics["prd"], "val_cosine": metrics["cosine"]})
        print(f"  epoch={epoch} train_loss={np.mean(losses):.4f} val_loss={vloss:.4f} val_prd={metrics['prd']:.4f} val_cos={metrics['cosine']:.4f} lr={opt.param_groups[0]['lr']:.2e}", flush=True)

        if best_vloss - vloss > float(args.min_delta):
            best_vloss, best_metrics, best_epoch, bad_epochs = vloss, metrics, epoch, 0
            torch.save(
                {
                    "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_name": args.model,
                    "params": int(n_params),
                    "noise_version": int(args.noise_version),
                    "npz_sha256": data["npz_sha256"],
                    "split": {"val_records": val_records, "train_rows": int(train_idx.size), "val_rows": int(val_idx.size)},
                    "best": {"epoch": epoch, "val_loss": vloss, "metrics": metrics},
                    "train_args": vars(args),
                },
                model_dir / "model_best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(args.patience):
                print(f"  early stopping at epoch {epoch} (no val improvement for {args.patience} epochs)", flush=True)
                break

    report = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "params": int(n_params),
        "noise_version": int(args.noise_version),
        "best_epoch": best_epoch,
        "best_val_loss": best_vloss,
        "best_val_metrics": best_metrics,
        "checkpoint": str((model_dir / "model_best.pt").resolve()),
        "history": history,
    }
    (model_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "model": args.model, "params": int(n_params), "best_epoch": best_epoch, "best_val_prd": best_metrics.get("prd")}, indent=2))


if __name__ == "__main__":
    main()
