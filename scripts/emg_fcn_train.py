#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from deepfilter_torch_models import build_model
from emg_train import build_arrays, emg_metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default="external_data/emg_ecg_artifact.npz")
    p.add_argument("--model_dir", default="models/emg_fcn")
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20260527)
    args = p.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    d = np.load(args.npz, allow_pickle=True)
    subj = d["train_subject"].astype(str)
    rng = np.random.default_rng(args.seed)
    val_subj = set(rng.choice(sorted(set(subj)), size=4, replace=False).tolist())
    tr = ~np.isin(subj, list(val_subj)); va = np.isin(subj, list(val_subj))

    def prep(clean, noisy):
        scale = noisy.std(axis=1, keepdims=True).astype(np.float32) + 1e-8
        return clean.astype(np.float32), noisy.astype(np.float32), scale

    ctr, ntr, str_ = prep(d["train_clean"][tr], d["train_noisy"][tr])
    cva, nva, sva = prep(d["train_clean"][va], d["train_noisy"][va])

    model = build_model("fcn_dae").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = ctr.shape[0]
    best = {"snr_imp": -1e9}
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n)
        for pos in range(0, n, args.batch_size):
            sel = order[pos:pos + args.batch_size]
            x = torch.tensor((ntr[sel] / str_[sel])[:, None, :], device=device)
            y = torch.tensor((ctr[sel] / str_[sel])[:, None, :], device=device)
            opt.zero_grad(); loss = F.mse_loss(model(x), y); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            preds = []
            for pos in range(0, cva.shape[0], 512):
                xb = torch.tensor((nva[pos:pos + 512] / sva[pos:pos + 512])[:, None, :], device=device)
                preds.append((model(xb)[:, 0, :].cpu().numpy() * sva[pos:pos + 512]))
            pred = np.concatenate(preds, axis=0)
        m = emg_metrics(cva, nva, pred)
        if m["snr_imp"] > best["snr_imp"]:
            best = {**m, "epoch": epoch}
            torch.save({"model_state": copy.deepcopy(model.state_dict()), "best": best}, Path(args.model_dir) / "model_best.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch={epoch} val_snr_imp={m['snr_imp']:.3f} rmse={m['rmse']:.3f} (best {best['snr_imp']:.3f}@{best['epoch']})", flush=True)
    print("best:", best, flush=True)


if __name__ == "__main__":
    main()
