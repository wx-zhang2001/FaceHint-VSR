"""Test helpers: a tiny randomly initialized FlashVSR+ (real code paths, Turbo attention layout)
and a synthetic dataset / cache (moving cartoon faces with known landmarks, affine5 geometry).

Used by tests/test_core_cpu.py and `train.py --smoke-tiny` (CPU smoke run, no weights needed).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .flashvsr import FlashVSRPlus, import_flashvsr

TINY_TEXT_DIM = 32


def tiny_flashvsr(root, device="cpu", training=True, layers=6):
    import torch

    root, inference = import_flashvsr(root)
    from inference.loading import ComponentFactories, ModelPaths
    from models import BlockReplacementConfig, FlashVSRModelConfig, LQProjectionConfig, build_model
    from models.config import DiTConfig

    torch.manual_seed(0)

    def denoiser(config, _path):
        cfg = FlashVSRModelConfig(
            dit=DiTConfig(dim=128, num_heads=2, num_layers=layers, ffn_dim=256, text_dim=TINY_TEXT_DIM, freq_dim=64),
            attention=config.attention_config(),
            lq_projection=LQProjectionConfig(enabled=True, num_injection_layers=1, hidden_dim=64, hidden_dim_2=96,
                                             zero_init=False),
            replacement=BlockReplacementConfig(layers=config.replacement_layers))
        return build_model(cfg)

    replaced = tuple(i for i in range(1, layers) if i % 6)
    flash = FlashVSRPlus(root, device, training=training,
                         overrides={"dtype": "fp32", "replacement_layers": replaced,
                                    "decoder.tiny_channels": (32, 16, 16, 16), "attn_kernel": "sdpa"},
                         model_paths=ModelPaths(), factories=ComponentFactories(denoiser=denoiser))
    flash.bundle.context = torch.randn(8, TINY_TEXT_DIM)
    # random decoder weights are near-silent; give them some scale so gradients are visible
    for p in flash.tae.parameters():
        p.data.normal_(0, 0.05)
    return flash


# ---------------------------------------------------------------- synthetic data
def _face_kps(cx, cy, w, yaw=0.0):
    """5-point landmarks of a frontal-ish face centered at (cx, cy) with width w."""
    s = w / 100.0
    pts = np.array([[-18, -12], [18, -12], [0, 6], [-14, 24], [14, 24]], np.float32) * s
    pts[:, 0] += yaw * w * 0.08
    return pts + np.array([cx, cy], np.float32)


def _draw_face(img, cx, cy, w, color, yaw=0.0):
    import cv2

    kps = _face_kps(cx, cy, w, yaw)
    cv2.ellipse(img, (int(cx), int(cy)), (int(w * 0.42), int(w * 0.55)), 0, 0, 360, color, -1)
    for i, (x, y) in enumerate(kps):
        radius = max(1, int(w * (0.05 if i < 2 else 0.035)))
        cv2.circle(img, (int(x), int(y)), radius, (30, 30, 30), -1)
    rng = np.random.default_rng(int(cx * 7 + cy))
    for _ in range(int(w)):   # skin texture: the high-frequency detail FaceHint should recover
        x, y = rng.normal(cx, w * 0.25), rng.normal(cy, w * 0.3)
        cv2.circle(img, (int(x), int(y)), 1, tuple(int(c * 0.85) for c in color), -1)
    bbox = np.array([cx - w * 0.45, cy - w * 0.6, cx + w * 0.45, cy + w * 0.6], np.float32)
    return bbox, kps


def make_synthetic_dataset(root, n_identities=3, videos_per_identity=1, frames=24, size=(256, 384)):
    """Writes videos, reference photos and a pairing CSV. Returns (data_root, csv_path, truth)."""
    import cv2

    root = Path(root)
    (root / "videos").mkdir(parents=True, exist_ok=True)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    colors = [(200, 160, 130), (230, 190, 160), (150, 110, 90), (210, 175, 140)]
    rows, truth = [], {}
    h, w = size
    for i in range(n_identities):
        color = colors[i % len(colors)]
        ref = np.full((512, 512, 3), 90, np.uint8)
        ref_box, ref_kps = _draw_face(ref, 256, 256, 260, color)
        cv2.imwrite(str(root / "refs" / f"id{i}.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
        truth[f"refs/id{i}.png"] = [dict(bbox=ref_box, kps=ref_kps)]
        for v in range(videos_per_identity):
            name = f"videos/id{i}_v{v}.mp4"
            writer = cv2.VideoWriter(str(root / name), cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
            boxes = []
            for t in range(frames):
                img = np.full((h, w, 3), 60 + 10 * v, np.uint8)
                cv2.rectangle(img, (10, 10), (w // 3, h // 2), (40, 90, 140), -1)   # background structure
                cx, cy, fw = w * 0.45 + 2 * t, h * 0.5 + np.sin(t / 4) * 4, 80 + i * 10
                box, kps = _draw_face(img, cx, cy, fw, color, yaw=np.sin(t / 6))
                boxes.append(dict(bbox=box, kps=kps))
                writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            writer.release()
            truth[name] = boxes
            rows.append(dict(id=f"{i}_{v}", identity=f"person{i}", output_video=name,
                             reference_images=f"refs/id{i}.png"))
    csv_path = root / "pairs.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "identity", "output_video", "reference_images"])
        writer.writeheader()
        writer.writerows(rows)
    return root, csv_path, truth


def make_synthetic_cache(data_root, csv_path, truth, cache, split_all="train"):
    """prepare_data.py equivalent with known landmarks (no detector) and affine5 geometry."""
    from .data.manifest import clip_key, read_pairs, ref_key
    from .data.video_io import read_frames, read_image
    from .geometry.ddfa import CanonicalGeometry, crop_roi, face_roi
    from .pipeline import FRAME_MAP, REF_CROP, REF_MAP, REF_ROI_SCALE
    from prepare_data import encode_jpg, save_npz   # noqa: E402  (repo root on sys.path)

    cache = Path(cache)
    (cache / "refs").mkdir(parents=True, exist_ok=True)
    (cache / "clips").mkdir(parents=True, exist_ok=True)
    geo = CanonicalGeometry("affine5")
    lines = {"train": [], "val": [], "test": []}
    rows = read_pairs(data_root, csv_path)
    for row in rows:
        keys = []
        for ref_path in row["refs"]:
            rel = str(Path(ref_path).relative_to(data_root))
            face = truth[rel][0]
            rgb = read_image(ref_path)
            roi = face_roi(face["bbox"], REF_ROI_SCALE)
            crop, s = crop_roi(rgb, roi, REF_CROP)
            shift = lambda p: (np.asarray(p, np.float32).reshape(-1, 2) - roi[:2] + 0.5) * s - 0.5
            local = dict(bbox=shift(face["bbox"]).reshape(-1), kps=shift(face["kps"]))
            m = geo.face_map(crop, local, size=REF_MAP)
            key = ref_key(ref_path)
            save_npz(cache / "refs" / f"{key}.npz", crop_jpg=encode_jpg(crop), box=local["bbox"], kps=local["kps"],
                     roi=m["roi"], xyz=m["xyz"].astype(np.float16), mask=(m["mask"] * 255).astype(np.uint8),
                     emb=np.ones(512, np.float32) / np.sqrt(512), id_coeff=np.zeros(0, np.float32))
            keys.append(key)
        faces = truth[row["video"]]
        frames = read_frames(row["video_path"], 0, 17)
        n = len(frames)
        det = np.stack([f["bbox"] for f in faces[:n]]).astype(np.float32)
        kps = np.stack([f["kps"] for f in faces[:n]]).astype(np.float32)
        maps = [geo.face_map(frames[t], faces[t], size=FRAME_MAP) for t in range(n)]
        key = clip_key(row["video"], 0)
        save_npz(cache / "clips" / f"{key}.npz", det_box=det, kps=kps, roi=np.stack([m["roi"] for m in maps]),
                 xyz=np.stack([m["xyz"] for m in maps]).astype(np.float16),
                 mask=(np.stack([m["mask"] for m in maps]) * 255).astype(np.uint8), sim=np.ones(n, np.float32),
                 others=np.zeros((0, 5), np.float32))
        line = dict(clip=key, video=row["video"], start=0, identity=row["identity"], refs=keys, split=split_all,
                    size=list(frames[0].shape[:2]), face_w=float(np.median(det[:, 2] - det[:, 0])), valid=n, sim=1.0)
        for split in lines:
            lines[split].append(line)
    for split, items in lines.items():
        (cache / f"manifest_{split}.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    (cache / "meta.json").write_text(json.dumps(dict(geometry="affine5", synthetic=True)))
    return cache
