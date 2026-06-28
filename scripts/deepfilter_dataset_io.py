#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_NPZ = "outputs/deepfilter_trackA_original_train_test_meta.npz"
REQUIRED_KEYS = {
    "train_clean",
    "train_noisy",
    "test_clean",
    "test_noisy",
    "noise_versions",
    "train_record",
    "test_record",
}


@dataclass(frozen=True)
class RoleArrays:
    role: str
    noise_version: int
    clean: np.ndarray
    noisy: np.ndarray
    records: np.ndarray
    row_indices: np.ndarray
    metadata: Dict[str, np.ndarray]


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as f:
        while True:
            chunk = f.read(int(chunk_size))
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _jsonable_shape_dtype(arr: np.ndarray) -> Dict[str, object]:
    return {"shape": list(arr.shape), "dtype": str(arr.dtype)}


def open_exact_npz(npz_path: str | Path) -> np.lib.npyio.NpzFile:
    path = Path(npz_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Exact DeepFilter/DeScoD NPZ not found: {path}")
    data = np.load(path, allow_pickle=True)
    missing = sorted(REQUIRED_KEYS - set(data.files))
    if missing:
        raise ValueError(f"{path} is not the exact train/test metadata NPZ; missing keys {missing}")
    train_clean = data["train_clean"]
    train_noisy = data["train_noisy"]
    test_clean = data["test_clean"]
    test_noisy = data["test_noisy"]
    if train_clean.ndim != 2 or train_clean.shape[1] != 512:
        raise ValueError(f"train_clean must have shape (N, 512), got {train_clean.shape}")
    if test_clean.ndim != 2 or test_clean.shape[1] != 512:
        raise ValueError(f"test_clean must have shape (N, 512), got {test_clean.shape}")
    if train_noisy.shape[1:] != train_clean.shape:
        raise ValueError(f"train_noisy shape {train_noisy.shape} does not match train_clean {train_clean.shape}")
    if test_noisy.shape[1:] != test_clean.shape:
        raise ValueError(f"test_noisy shape {test_noisy.shape} does not match test_clean {test_clean.shape}")
    versions = [int(x) for x in data["noise_versions"].tolist()]
    if versions != [1, 2]:
        raise ValueError(f"Expected noise_versions [1, 2], got {versions}")
    if data["train_record"].shape[0] != train_clean.shape[0]:
        raise ValueError("train_record length does not match train rows")
    if data["test_record"].shape[0] != test_clean.shape[0]:
        raise ValueError("test_record length does not match test rows")
    return data


def evaluation_exact_npz(npz_path: str | Path, include_hash: bool = False) -> Dict[str, object]:
    path = Path(npz_path).expanduser().resolve()
    data = open_exact_npz(path)
    train_records = np.asarray(data["train_record"], dtype=object).astype(str)
    test_records = np.asarray(data["test_record"], dtype=object).astype(str)
    train_record_set = set(train_records.tolist())
    test_record_set = set(test_records.tolist())
    evaluation = {
        "npz": str(path),
        "schema": "deepfilter_trackA_exact_train_test_meta",
        "files": list(data.files),
        "arrays": {key: _jsonable_shape_dtype(np.asarray(data[key])) for key in data.files if hasattr(data[key], "shape")},
        "noise_versions": [int(x) for x in data["noise_versions"].tolist()],
        "train_rows": int(data["train_clean"].shape[0]),
        "test_rows": int(data["test_clean"].shape[0]),
        "length": int(data["train_clean"].shape[1]),
        "train_record_count": int(len(train_record_set)),
        "test_record_count": int(len(test_record_set)),
        "train_test_record_overlap": sorted(train_record_set & test_record_set),
        "model_selection_policy": "train_clean/train_noisy only; test_clean/test_noisy reserved for explicit locked evaluation",
        "test_rows_used_for_model_selection": False,
    }
    if "train_count_by_record_json" in data.files:
        evaluation["train_count_by_record"] = json.loads(str(data["train_count_by_record_json"].item()))
    if "test_count_by_record_json" in data.files:
        evaluation["test_count_by_record"] = json.loads(str(data["test_count_by_record_json"].item()))
    if include_hash:
        evaluation["sha256"] = file_sha256(path)
    return evaluation


def noise_index(data: np.lib.npyio.NpzFile, noise_version: int | str) -> int:
    versions = [int(x) for x in data["noise_versions"].tolist()]
    nv = int(noise_version)
    if nv not in versions:
        raise ValueError(f"Noise version {nv} not in NPZ versions {versions}")
    return versions.index(nv)


def _metadata_for_role(data: np.lib.npyio.NpzFile, role: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    prefix = f"{role}_"
    for key in data.files:
        if key.startswith(prefix) and key not in {f"{role}_clean", f"{role}_noisy", f"{role}_record"}:
            out[key[len(prefix) :]] = np.asarray(data[key])
    return out


def load_role_arrays(
    npz_path: str | Path,
    *,
    role: str,
    noise_version: int | str,
    indices: np.ndarray | Sequence[int] | None = None,
) -> RoleArrays:
    data = open_exact_npz(npz_path)
    role = str(role)
    if role not in {"train", "test"}:
        raise ValueError(f"Unsupported role {role!r}; expected train or test")
    nv_idx = noise_index(data, noise_version)
    clean = np.asarray(data[f"{role}_clean"], dtype=np.float32)
    noisy = np.asarray(data[f"{role}_noisy"], dtype=np.float32)[nv_idx]
    records = np.asarray(data[f"{role}_record"], dtype=object).astype(str)
    if indices is None:
        row_indices = np.arange(clean.shape[0], dtype=np.int64)
    else:
        row_indices = np.asarray(indices, dtype=np.int64)
    metadata = {key: np.asarray(value[row_indices]) if np.asarray(value).shape[:1] == clean.shape[:1] else np.asarray(value) for key, value in _metadata_for_role(data, role).items()}
    return RoleArrays(
        role=role,
        noise_version=int(noise_version),
        clean=clean[row_indices].astype(np.float32),
        noisy=noisy[row_indices].astype(np.float32),
        records=records[row_indices],
        row_indices=row_indices.astype(np.int64),
        metadata=metadata,
    )


def subset_indices(n: int, max_rows: int = 0, mode: str = "random", seed: int = 1234) -> np.ndarray:
    n = int(n)
    max_rows = int(max_rows)
    if max_rows <= 0 or max_rows >= n:
        return np.arange(n, dtype=np.int64)
    if str(mode) == "first":
        return np.arange(max_rows, dtype=np.int64)
    if str(mode) != "random":
        raise ValueError(f"Unsupported subset mode {mode!r}")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(np.arange(n, dtype=np.int64), size=max_rows, replace=False))


def load_record_list(path: str | Path, key: str = "") -> List[str]:
    payload = json.loads(Path(path).expanduser().read_text())
    if key:
        payload = payload[key]
    if isinstance(payload, dict):
        raise ValueError("Record list JSON key resolved to a mapping, not a list")
    return [str(x) for x in payload]


def record_heldout_split(
    records: np.ndarray,
    *,
    val_fraction: float = 0.20,
    seed: int = 1234,
    val_records: Iterable[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    records = np.asarray(records, dtype=object).astype(str)
    idx = np.arange(records.shape[0], dtype=np.int64)
    unique_records = np.asarray(sorted(set(records.tolist())), dtype=object)
    if unique_records.size < 2:
        raise ValueError("Record-held-out validation requires at least two train records")
    if val_records is None:
        rng = np.random.default_rng(int(seed))
        shuffled = rng.permutation(unique_records)
        n_val = max(1, int(round(float(val_fraction) * unique_records.size)))
        n_val = min(n_val, unique_records.size - 1)
        val_set = set(str(x) for x in shuffled[:n_val].tolist())
        source = "random_record_fraction"
    else:
        val_set = set(str(x) for x in val_records)
        source = "fixed_record_list"
        missing = sorted(val_set - set(unique_records.tolist()))
        if missing:
            raise ValueError(f"Validation records not present in training rows: {missing[:10]}")
        if len(val_set) >= unique_records.size:
            raise ValueError("Validation records cannot include every training record")
    val_mask = np.asarray([str(x) in val_set for x in records.tolist()], dtype=bool)
    train_idx = idx[~val_mask]
    val_idx = idx[val_mask]
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Record split produced an empty train or validation split")
    train_records = set(records[train_idx].tolist())
    actual_val_records = set(records[val_idx].tolist())
    if train_records & actual_val_records:
        raise AssertionError("Record split leaked validation records into training")
    meta = {
        "mode": "record",
        "source": source,
        "val_fraction": float(val_fraction),
        "seed": int(seed),
        "train_rows": int(train_idx.size),
        "val_rows": int(val_idx.size),
        "train_record_count": int(len(train_records)),
        "val_record_count": int(len(actual_val_records)),
        "train_records": sorted(train_records),
        "val_records": sorted(actual_val_records),
        "test_rows_used": False,
    }
    return train_idx, val_idx, meta


def beat_random_split(
    n: int,
    *,
    val_fraction: float = 0.20,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    n = int(n)
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(np.arange(n, dtype=np.int64))
    n_val = max(1, int(round(float(val_fraction) * n)))
    n_val = min(n_val, n - 1)
    val_idx = np.sort(idx[:n_val])
    train_idx = np.sort(idx[n_val:])
    meta = {
        "mode": "beat",
        "val_fraction": float(val_fraction),
        "seed": int(seed),
        "train_rows": int(train_idx.size),
        "val_rows": int(val_idx.size),
        "test_rows_used": False,
    }
    return train_idx, val_idx, meta


def train_val_indices(
    npz_path: str | Path,
    *,
    split_mode: str = "record",
    val_fraction: float = 0.20,
    seed: int = 1234,
    max_rows: int = 0,
    max_train_rows: int | None = None,
    subset_mode: str = "random",
    subset_seed: int = 1234,
    val_records: Iterable[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    data = open_exact_npz(npz_path)
    records_all = np.asarray(data["train_record"], dtype=object).astype(str)
    if max_train_rows is None:
        max_train_rows = int(max_rows)
    if str(split_mode) == "record":
        full_idx = np.arange(records_all.shape[0], dtype=np.int64)
        _full_train, full_val, split_meta = record_heldout_split(records_all, val_fraction=val_fraction, seed=seed, val_records=val_records)
        val_record_set = set(str(x) for x in split_meta["val_records"])
        train_pool_idx = full_idx[np.asarray([str(x) not in val_record_set for x in records_all.tolist()], dtype=bool)]
        local_train = subset_indices(train_pool_idx.shape[0], max_rows=int(max_train_rows or 0), mode=subset_mode, seed=subset_seed)
        train_idx = np.sort(train_pool_idx[local_train])
        val_idx = np.sort(full_val)
        split_meta.update(
            {
                "protocol": "full_records_first_then_train_subsample",
                "full_train_rows_before_validation": int(records_all.shape[0]),
                "train_pool_rows_after_validation_records_removed": int(train_pool_idx.shape[0]),
                "max_train_rows": int(max_train_rows or 0),
            }
        )
    elif str(split_mode) == "beat":
        base_idx = subset_indices(records_all.shape[0], max_rows=int(max_train_rows or 0), mode=subset_mode, seed=subset_seed)
        local_train, local_val, split_meta = beat_random_split(base_idx.size, val_fraction=val_fraction, seed=seed)
        train_idx = base_idx[local_train]
        val_idx = base_idx[local_val]
    else:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")
    train_records = set(records_all[train_idx].tolist())
    val_record_set_actual = set(records_all[val_idx].tolist())
    record_overlap = sorted(train_records & val_record_set_actual)
    index_overlap = sorted(set(train_idx.tolist()) & set(val_idx.tolist()))
    if record_overlap and str(split_mode) == "record":
        raise AssertionError(f"Train/validation record overlap: {record_overlap}")
    if index_overlap:
        raise AssertionError(f"Train/validation row-index overlap: {index_overlap[:10]}")
    split_meta.update(
        {
            "subset_max_rows": int(max_train_rows or 0),
            "subset_mode": str(subset_mode),
            "subset_seed": int(subset_seed),
            "base_rows": int(records_all.shape[0]),
            "npz": str(Path(npz_path).expanduser().resolve()),
            "role": "train",
            "train_rows": int(train_idx.size),
            "val_rows": int(val_idx.size),
            "train_record_count": int(len(train_records)),
            "val_record_count": int(len(val_record_set_actual)),
            "train_records": sorted(train_records),
            "val_records": sorted(val_record_set_actual),
            "train_val_record_overlap": record_overlap,
            "train_val_row_index_overlap_count": int(len(index_overlap)),
        }
    )
    return np.sort(train_idx), np.sort(val_idx), split_meta


def save_validation_records(path: str | Path, split_meta: Dict[str, object], *, key: str = "validation_records") -> str:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: [str(x) for x in split_meta.get("val_records", [])],
        "train_records": [str(x) for x in split_meta.get("train_records", [])],
        "split_meta": split_meta,
        "test_rows_used": False,
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return str(out.resolve())


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluation and split the exact DeepFilter/DeScoD Track A NPZ.")
    p.add_argument("--npz", default=DEFAULT_NPZ)
    p.add_argument("--noise_version", default="1", choices=["1", "2"])
    p.add_argument("--split_mode", default="record", choices=["record", "beat"])
    p.add_argument("--val_fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--subset_mode", default="random", choices=["random", "first"])
    p.add_argument("--subset_seed", type=int, default=1234)
    p.add_argument("--val_records_json", default="")
    p.add_argument("--val_records_key", default="")
    p.add_argument("--val_records_out", default="")
    p.add_argument("--include_hash", action="store_true")
    p.add_argument("--out_json", default="")
    args = p.parse_args()

    val_records = load_record_list(args.val_records_json, args.val_records_key) if args.val_records_json else None
    train_idx, val_idx, split_meta = train_val_indices(
        args.npz,
        split_mode=args.split_mode,
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
        max_rows=int(args.max_rows),
        max_train_rows=int(args.max_train_rows or args.max_rows),
        subset_mode=str(args.subset_mode),
        subset_seed=int(args.subset_seed),
        val_records=val_records,
    )
    if args.val_records_out:
        split_meta["validation_records_json"] = save_validation_records(args.val_records_out, split_meta)
    role = load_role_arrays(args.npz, role="train", noise_version=args.noise_version)
    evaluation = evaluation_exact_npz(args.npz, include_hash=bool(args.include_hash))
    result = {
        "evaluation": evaluation,
        "split": split_meta,
        "noise_version": int(args.noise_version),
        "train_shape": list(role.clean[train_idx].shape),
        "val_shape": list(role.clean[val_idx].shape),
        "train_indices_preview": train_idx[:10].astype(int).tolist(),
        "val_indices_preview": val_idx[:10].astype(int).tolist(),
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
