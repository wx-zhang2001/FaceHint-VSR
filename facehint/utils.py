"""Small shared helpers (I/O, seeding, distributed info)."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def digest(value: str, n: int | None = None) -> str:
    text = hashlib.sha256(value.encode()).hexdigest()
    return text if n is None else text[:n]


def save_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
        f.write("\n")
        temp = Path(f.name)
    os.replace(temp, path)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def dumps(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def dist_info() -> tuple[int, int, int]:
    """(rank, local_rank, world_size) from torchrun env vars."""
    return (int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0)),
            int(os.environ.get("WORLD_SIZE", 1)))


def git_state(root) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"commit": run("rev-parse", "--short", "HEAD") or "unknown",
            "branch": run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def to_uint8(x) -> np.ndarray:
    """[-1,1] tensor/array (C,H,W) or (H,W,C) -> uint8 HWC."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            x = x.detach().float().cpu()
            if x.ndim == 3 and x.shape[0] in (1, 3):
                x = x.permute(1, 2, 0)
            x = x.numpy()
    except ImportError:
        pass
    return np.clip((np.asarray(x) + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)


def round_to(value: float, multiple: int, minimum: int | None = None) -> int:
    out = int(round(value / multiple)) * multiple
    if minimum is not None:
        out = max(out, minimum)
    return out
