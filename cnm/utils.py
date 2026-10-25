from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch


def get_logger(name: str = "cnm") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = get_logger()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(p: str | Path) -> Path:
    """mkdir -p that also survives a file or dangling symlink sitting where the directory should be
    (it is moved aside to <name>.bak-<time>) — results must never be lost at the final save."""
    p = Path(p)
    if p.is_dir():
        return p
    if p.exists() or p.is_symlink():  # a plain file, or a symlink whose target is missing (unmounted Drive)
        bak = p.with_name(f"{p.name}.bak-{int(time.time())}")
        log.warning(f"{p} exists but is not a directory; moving it to {bak}")
        os.replace(p, bak)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> Path:
    """Write JSON; if the target location is unwritable, fall back to the scratch directory instead
    of raising (a failed save must not discard hours of results)."""
    path = Path(path)
    try:
        ensure_dir(path.parent)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)
        return path
    except Exception as e:  # noqa: BLE001
        fallback = Path(os.environ.get("CNM_FALLBACK_DIR", "/tmp/cnm_results")) / path.name
        fallback.parent.mkdir(parents=True, exist_ok=True)
        with open(fallback, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)
        log.error(f"could not write {path} ({e}); saved to {fallback} instead")
        return fallback


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def stable_hash(s: str, salt: int = 0) -> int:
    """Deterministic 32-bit hash (Python's built-in hash() is salted per process)."""
    return zlib.crc32(f"{salt}|{s}".encode("utf-8")) & 0xFFFFFFFF


class Timer:
    def __init__(self, name: str = ""):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t0
        if self.name:
            log.info(f"{self.name}: {self.elapsed:.1f}s")


def download(url: str, dest: str | Path, retries: int = 3, timeout: int = 120) -> Path:
    """Download a URL to dest (skips if present). Raises on failure."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    ensure_dir(dest.parent)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (cnm)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total > (50 << 20) and done % (100 << 20) < (1 << 20):
                        log.info(f"  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning(f"download attempt {attempt + 1}/{retries} failed for {url}: {e}")
            time.sleep(2)
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"Could not download {url}: {last_err}")


def count_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))
