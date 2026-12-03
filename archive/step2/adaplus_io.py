"""Atomic, validated storage of caches and results (no silent reuse of stale or incomplete files)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile


def sha_file(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _atomic_write(path, data: bytes):
    path = str(path)
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)                       # atomic on POSIX file systems
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_json(path, obj):
    _atomic_write(path, json.dumps(obj, indent=1, default=str).encode())


def make_meta(data_file, code_sha: str, model: str, extra: dict) -> dict:
    return {"data_file": str(data_file), "data_sha": sha_file(data_file), "code_sha": code_sha, "model": model, **extra}


def save_cache(path, payload: dict, meta: dict):
    _atomic_write(path, pickle.dumps({"meta": meta, **payload, "_complete": True}))


def load_cache(path, data_file, code_sha: str, model: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        c = pickle.load(open(path, "rb"))
    except Exception as e:
        raise RuntimeError(f"incomplete or corrupt cache {path}: {type(e).__name__}") from e
    if not c.get("_complete"):
        raise RuntimeError(f"incomplete cache {path}")
    m = c["meta"]
    if m["data_sha"] != sha_file(data_file) or m["code_sha"] != code_sha or m["model"] != model:
        raise RuntimeError(f"stale cache {path}: its data file, code or model differ from the current run")
    return c
