#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt, resample_poly


ROOT = Path(__file__).resolve().parents[1]


def bandpass(x: np.ndarray, fs: float, lo: float = 20.0, hi: float = 500.0) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def load_subject_semg(rec_path: str) -> np.ndarray:
    rec = wfdb.rdrecord(rec_path)
    sig = np.asarray(rec.p_signal, dtype=np.float64)
    chans = [i for i, n in enumerate(rec.sig_name) if "semg" in n.lower()]
    out = [np.nan_to_num(sig[:, c]) for c in chans]
    return np.stack(out, axis=0) if out else np.zeros((0, sig.shape[0]))


def window_signal(sig: np.ndarray, fs: float, win: int, stride: int, max_windows: int, min_rms_frac: float, rng: np.random.Generator) -> np.ndarray:
    wins = []
    for ch in sig:
        for start in range(0, ch.shape[0] - win, stride):
            wins.append(ch[start : start + win])
    wins = np.asarray(wins, dtype=np.float32)
    wins = bandpass(wins, fs).astype(np.float32)
    rms = np.sqrt(np.mean(wins ** 2, axis=1))
    wins = wins[rms > min_rms_frac * np.median(rms)]
    if wins.shape[0] > max_windows:
        idx = rng.choice(wins.shape[0], size=max_windows, replace=False)
        wins = wins[np.sort(idx)]
    return wins


def ecg_bank(ecg_npz: str, fs_in: float, fs_out: float) -> np.ndarray:
    data = np.load(ecg_npz, allow_pickle=True)
    clean = np.asarray(data["test_clean"], dtype=np.float64)
    up, down = int(fs_out), int(fs_in)
    g = np.gcd(up, down)
    flat = clean.reshape(-1)
    return resample_poly(flat, up // g, down // g).astype(np.float32)


def contaminate(clean: np.ndarray, ecg: np.ndarray, snr_lo: float, snr_hi: float, rng: np.random.Generator) -> tuple:
    n, win = clean.shape
    noisy = np.empty_like(clean)
    snrs = np.empty(n, dtype=np.float32)
    ecg_rms_thresh = 0.5 * np.median([np.std(ecg[s : s + win]) for s in rng.integers(0, ecg.shape[0] - win, 2000)])
    for i in range(n):
        for _ in range(50):
            start = int(rng.integers(0, ecg.shape[0] - win))
            e = ecg[start : start + win] - np.mean(ecg[start : start + win])
            if np.std(e) > ecg_rms_thresh:
                break
        p_emg = float(np.mean(clean[i] ** 2)) + 1e-12
        p_ecg = float(np.mean(e ** 2)) + 1e-12
        snr = float(rng.uniform(snr_lo, snr_hi))
        scale = np.sqrt(p_emg / (p_ecg * 10 ** (snr / 10.0)))
        noisy[i] = clean[i] + scale * e
        snrs[i] = snr
    return noisy, snrs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--semg_dir", default="external_data/walking_semg")
    p.add_argument("--ecg_npz", default="outputs/deepfilter_trackA_original_train_test_meta.npz")
    p.add_argument("--out", default="external_data/emg_ecg_artifact.npz")
    p.add_argument("--fs", type=float, default=2000.0)
    p.add_argument("--ecg_fs", type=float, default=360.0)
    p.add_argument("--win", type=int, default=512)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--max_windows_per_subject", type=int, default=500)
    p.add_argument("--min_rms_frac", type=float, default=0.5)
    p.add_argument("--n_test_subjects", type=int, default=7)
    p.add_argument("--snr_lo", type=float, default=-15.0)
    p.add_argument("--snr_hi", type=float, default=-2.0)
    p.add_argument("--seed", type=int, default=20260527)
    args = p.parse_args()

    rng = np.random.default_rng(int(args.seed))
    recs = sorted({f.stem for f in Path(args.semg_dir).glob("S*.hea")})
    test_recs = set(rng.choice(recs, size=int(args.n_test_subjects), replace=False).tolist())
    print(f"subjects={len(recs)} test={sorted(test_recs)}", flush=True)

    ecg = ecg_bank(args.ecg_npz, args.ecg_fs, args.fs)
    print(f"ecg bank length {ecg.shape[0]} ({ecg.shape[0]/args.fs:.0f}s @ {args.fs:.0f}Hz)", flush=True)

    splits = {"train": [], "test": []}
    for rec in recs:
        sig = load_subject_semg(str(Path(args.semg_dir) / rec))
        if sig.shape[0] == 0:
            continue
        wins = window_signal(sig, args.fs, args.win, args.stride, args.max_windows_per_subject, args.min_rms_frac, rng)
        split = "test" if rec in test_recs else "train"
        splits[split].append((rec, wins))
        print(f"  {rec}: {sig.shape[0]} semg ch -> {wins.shape[0]} windows [{split}]", flush=True)

    out = {"fs": args.fs, "win": args.win}
    for split in ("train", "test"):
        clean = np.concatenate([w for _, w in splits[split]], axis=0)
        subj = np.concatenate([[r] * w.shape[0] for r, w in splits[split]])
        noisy, snrs = contaminate(clean, ecg, args.snr_lo, args.snr_hi, rng)
        out[f"{split}_clean"] = clean
        out[f"{split}_noisy"] = noisy
        out[f"{split}_subject"] = subj.astype(object)
        out[f"{split}_snr"] = snrs
        print(f"{split}: clean {clean.shape} noisy {noisy.shape}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
