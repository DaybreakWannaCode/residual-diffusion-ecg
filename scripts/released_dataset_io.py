#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import datetime as _dt
import json
import os
from pathlib import Path
from typing import Dict, Tuple
import warnings

import numpy as np


EXACT_SCHEMA = "exact_train_test"
LEGACY_SCHEMA = "legacy_test_only"
FEATURE_BUILDER_NAME = "planC_v2_build_feature_tensor"
FEATURE_BUILDER_VERSION = 2
CACHE_SCHEMA_VERSION = 2


def records_hash(records: np.ndarray) -> str:
    rec = np.asarray(records, dtype=object).astype(str)
    h = hashlib.sha256()
    for item in rec.tolist():
        h.update(item.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def npz_fingerprint(path: str | Path) -> Dict[str, object]:
    p = Path(path).expanduser().resolve()
    st = p.stat()
    return {"source_npz": str(p), "source_npz_size": int(st.st_size), "source_npz_mtime": float(st.st_mtime)}


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as f:
        while True:
            chunk = f.read(int(chunk_size))
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def detect_schema(path: str | Path) -> str:
    data = np.load(path, allow_pickle=True)
    files = set(data.files)
    if {"train_clean", "train_noisy", "test_clean", "test_noisy", "noise_versions"}.issubset(files):
        return EXACT_SCHEMA
    if {"clean", "noisy", "noise_versions"}.issubset(files):
        return LEGACY_SCHEMA
    raise ValueError(f"{path!r} is not a recognized Track A NPZ schema")


def require_exact_train_test_schema(path: str | Path) -> None:
    schema = detect_schema(path)
    if schema != EXACT_SCHEMA:
        raise ValueError(f"{path!r} has schema {schema!r}; exact train/test schema is required")


def require_legacy_schema(path: str | Path) -> None:
    schema = detect_schema(path)
    if schema != LEGACY_SCHEMA:
        raise ValueError(f"{path!r} has schema {schema!r}; legacy clean/noisy schema is required")


def _noise_index(data: np.lib.npyio.NpzFile, noise_version: int | str) -> Tuple[int, list[int]]:
    versions = [int(x) for x in data["noise_versions"].tolist()]
    nv = int(noise_version)
    if nv not in versions:
        raise ValueError(f"Noise version {nv} not found in {versions}")
    return versions.index(nv), versions


def load_role_noise(path: str | Path, role: str, noise_version: int | str) -> Dict[str, np.ndarray | object]:
    require_exact_train_test_schema(path)
    role = str(role)
    if role not in {"train", "test"}:
        raise ValueError(f"Unsupported role {role!r}")
    data = np.load(path, allow_pickle=True)
    nv_idx, versions = _noise_index(data, noise_version)
    clean = np.asarray(data[f"{role}_clean"], dtype=np.float32)
    noisy = np.asarray(data[f"{role}_noisy"], dtype=np.float32)[nv_idx]
    records = np.asarray(data[f"{role}_record"], dtype=object) if f"{role}_record" in data.files else np.asarray(["unknown"] * clean.shape[0], dtype=object)
    out: Dict[str, np.ndarray | object] = {
        "schema": EXACT_SCHEMA,
        "role": role,
        "noise_version": int(noise_version),
        "noise_versions": versions,
        "clean": clean,
        "noisy": noisy.astype(np.float32),
        "records": records,
    }
    for key in ("rnd_amplitude", "resampled_len", "beat_index", "retained_index", "noise_start"):
        full_key = f"{role}_{key}"
        if full_key in data.files:
            out[key] = np.asarray(data[full_key])
    return out


def load_legacy_test_arrays(path: str | Path, noise_version: int | str) -> Dict[str, np.ndarray | object]:
    require_legacy_schema(path)
    data = np.load(path, allow_pickle=True)
    nv_idx, versions = _noise_index(data, noise_version)
    clean = np.asarray(data["clean"], dtype=np.float32)
    noisy = np.asarray(data["noisy"], dtype=np.float32)[nv_idx]
    return {
        "schema": LEGACY_SCHEMA,
        "role": "test",
        "noise_version": int(noise_version),
        "noise_versions": versions,
        "clean": clean,
        "noisy": noisy.astype(np.float32),
        "records": np.asarray(data["record"], dtype=object) if "record" in data.files else np.asarray(["unknown"] * clean.shape[0], dtype=object),
    }


def load_trackA_npz(path: str | Path) -> Dict[str, object]:
    schema = detect_schema(path)
    data = np.load(path, allow_pickle=True)
    return {"schema": schema, "files": list(data.files), **npz_fingerprint(path)}


def cache_metadata(
    *,
    npz_path: str | Path,
    role: str,
    noise_version: int | str,
    fs: float,
    row_count: int,
    records: np.ndarray,
    skip_source_hash: bool = False,
) -> Dict[str, object]:
    meta = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        **npz_fingerprint(npz_path),
        "role": str(role),
        "noise_version": int(noise_version),
        "fs": float(fs),
        "row_count": int(row_count),
        "records_hash": records_hash(records),
        "feature_builder_name": FEATURE_BUILDER_NAME,
        "feature_builder_version": FEATURE_BUILDER_VERSION,
        "cwd_at_build": os.getcwd(),
    }
    if not bool(skip_source_hash):
        meta["source_npz_sha256"] = file_sha256(npz_path)
    return meta


def parse_cache_meta(data: np.lib.npyio.NpzFile) -> Dict[str, object]:
    if "meta_json" not in data.files:
        raise ValueError("Feature cache is missing meta_json")
    raw = data["meta_json"]
    try:
        import json

        return json.loads(str(raw.item() if hasattr(raw, "item") else raw))
    except Exception as exc:
        raise ValueError("Feature cache meta_json is not valid JSON") from exc


def require_public_test_evaluation(
    *,
    role: str | None = None,
    split: str | None = None,
    ack: bool,
    evaluation_log: str,
) -> None:
    target = str(split if split is not None else role)
    if target != "test":
        return
    if not bool(ack):
        raise SystemExit("--ack_released_test_evaluation is required when evaluating released test data")
    if not str(evaluation_log):
        raise SystemExit("--evaluation_log is required when evaluating released test data")


def append_public_test_evaluation(evaluation_log: str, **entry: object) -> None:
    evaluation_path = Path(evaluation_log)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        **entry,
    }
    with evaluation_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def require_released_test_evaluation(
    *,
    role: str | None = None,
    split: str | None = None,
    ack: bool,
    evaluation_log: str,
) -> None:
    require_public_test_evaluation(role=role, split=split, ack=ack, evaluation_log=evaluation_log)


def append_released_test_evaluation(evaluation_log: str, **entry: object) -> None:
    append_public_test_evaluation(evaluation_log, **entry)


def validate_optional_source_hash(meta: Dict[str, object], npz_path: str | Path) -> bool:
    if "source_npz_sha256" not in meta:
        warnings.warn("Feature cache has no source_npz_sha256; falling back to size/mtime checks", RuntimeWarning)
        return True
    return str(meta.get("source_npz_sha256", "")) == file_sha256(npz_path)
