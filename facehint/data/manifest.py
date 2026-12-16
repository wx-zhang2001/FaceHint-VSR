"""Pairing CSV (id,identity,output_video,reference_images) and the prepared cache layout.

Split is by identity (sha256 % 100: <2 val, <4 test, else train), identical to
FaceRoPE-FlashVSR, so numbers stay comparable across the two code bases.

cache/
  meta.json                     preparation settings
  refs/<ref_key>.npz            aligned 512 reference + canonical map + ArcFace / 3DMM identity
  clips/<clip_key>.npz          17-frame window: target-face boxes / landmarks / canonical maps
  manifest_<split>.jsonl        one JSON line per usable window
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ..utils import digest


def partition(identity: str) -> str:
    code = int(digest(identity)[:8], 16) % 100
    return "val" if code < 2 else "test" if code < 4 else "train"


def resolve(root: Path, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else (root / path)


def read_pairs(data_root, csv_path, split=None, check_files=True) -> list[dict]:
    root = Path(data_root)
    rows, seen = [], set()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need = {"id", "identity", "output_video", "reference_images"}
        if not need.issubset(reader.fieldnames or ()):
            raise ValueError(f"CSV must contain columns {sorted(need)}")
        for line in reader:
            identity = (line["identity"] or "").strip()
            video = (line["output_video"] or "").strip()
            refs = [r.strip() for r in (line["reference_images"] or "").split(";") if r.strip()]
            if not identity or not video or not refs:
                continue
            if split is not None and partition(identity) != split:
                continue
            if video in seen:
                continue
            seen.add(video)
            video_path = resolve(root, video)
            ref_paths = [resolve(root, r) for r in refs]
            if check_files:
                ref_paths = [p for p in ref_paths if p.is_file()]
                if not video_path.is_file() or not ref_paths:
                    continue
            rows.append(dict(id=line["id"], identity=identity, video=video, video_path=str(video_path),
                             refs=[str(p) for p in ref_paths], split=partition(identity)))
    return rows


def ref_key(path) -> str:
    return digest(str(Path(path).resolve()), 20)


def clip_key(video: str, start: int) -> str:
    return f"{digest(video, 16)}_{start:06d}"


def read_manifest(cache_root, split) -> list[dict]:
    path = Path(cache_root) / f"manifest_{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run prepare_data.py first")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
