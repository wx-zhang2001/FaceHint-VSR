"""Training / evaluation samples (CPU only; runs inside DataLoader workers).

One sample = one 17-frame window (= one FlashVSR+ stream chunk: 4 latents, 13
decoded frames), cropped around the target face at a random scale, degraded with
the RealBasicVSR pipeline, plus the reference photo rescaled so that its face has
the same size as the video face (FlashVSR+ condition tokens are scale-specific).
"""
from __future__ import annotations

import io
import math

import numpy as np

from ..geometry.faces import FLIP_ORDER
from ..geometry.tokens import affine, face_pixel_mask, face_token_grid, geo_features, latent_support
from ..utils import dumps, round_to
from .degradation import RealBasicVSRDegradation
from .manifest import read_manifest
from .video_io import read_frames

try:
    from torch.utils.data import Dataset
except ImportError:  # allows CPU-only tooling without torch
    Dataset = object

NUM_FRAMES = 17
OUT_FRAMES = 13
MIN_FACE_TOKENS = 4


class SkipSample(Exception):
    pass


def load_ref(cache_root, key):
    from PIL import Image

    z = np.load(f"{cache_root}/refs/{key}.npz")
    crop = np.asarray(Image.open(io.BytesIO(z["crop_jpg"].tobytes())).convert("RGB"))
    return dict(crop=crop, box=z["box"].astype(np.float32), roi=z["roi"].astype(np.float32),
                xyz=z["xyz"].astype(np.float32), mask=z["mask"].astype(np.float32) / 255.0,
                emb=z["emb"].astype(np.float32))


def color_jitter(img, rng, strength=0.12):
    import cv2

    x = img.astype(np.float32) / 255
    x = x * (1 + rng.uniform(-strength, strength)) + rng.uniform(-strength, strength) * 0.5   # contrast / bright
    gray = x.mean(-1, keepdims=True)
    x = gray + (x - gray) * (1 + rng.uniform(-strength, strength))                           # saturation
    x = np.clip(x, 0, 1) ** math.exp(rng.uniform(-strength, strength))                       # gamma
    hsv = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-4, 5))) % 180                            # small hue shift
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def resize_to(img, size):
    import cv2

    h = img.shape[0]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if size < h else cv2.INTER_CUBIC)


def ref_tokens(ref, scale, flip, size):
    """Reference canonical map -> token grid of the rescaled reference (size x size)."""
    t = affine(scale, scale)
    if flip:
        t = affine(-1, 1, size, 0) @ t
    xyz, cov = face_token_grid({0: (ref["xyz"], ref["mask"], ref["roi"])}, [0], (size, size), t)
    if flip:
        xyz[..., 0] *= -1
    return xyz, cov, geo_features(xyz, cov)


class FaceHintClips(Dataset):
    def __init__(self, data_root, cache_root, split, *, train=True, crop_sizes=(512,), face_px=(48.0, 320.0),
                 neg_prob=0.15, ref_same_deg_prob=0.5, ref_scale_jitter=0.15, color_aug=0.5, geo_jitter=0.02,
                 support_mode="both", degradation_config=None, seed=0, max_items=None, with_negative=False,
                 ref_lq_preset="medium", max_ref_size=768, manifest_path=None):
        self.data_root, self.cache_root, self.split, self.train = str(data_root), str(cache_root), split, train
        self.items = read_manifest(cache_root, split, manifest_path=manifest_path)
        if max_items:
            self.items = self.items[:max_items]
        if not self.items:
            raise ValueError(f"empty manifest for split {split}")
        self.crop_sizes = tuple(int(s) for s in crop_sizes)
        if any(s % 128 for s in self.crop_sizes):
            raise ValueError("crop sizes must be multiples of 128 (FlashVSR+ attention windows)")
        self.face_px, self.neg_prob, self.ref_same_deg_prob = face_px, neg_prob, ref_same_deg_prob
        self.ref_scale_jitter, self.color_aug, self.geo_jitter = ref_scale_jitter, color_aug, geo_jitter
        self.support_mode, self.seed, self.with_negative = support_mode, seed, with_negative
        self.ref_lq_preset, self.max_ref_size = ref_lq_preset, max_ref_size
        self.deg = RealBasicVSRDegradation(degradation_config)
        self.by_identity: dict[str, list[str]] = {}
        for item in self.items:
            self.by_identity.setdefault(item["identity"], [])
            for key in item["refs"]:
                if key not in self.by_identity[item["identity"]]:
                    self.by_identity[item["identity"]].append(key)
        self.identities = sorted(self.by_identity)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        if self.train:
            rng = np.random.default_rng([self.seed, index, int(np.random.randint(0, 2**31 - 1))])
        else:
            rng = np.random.default_rng([self.seed, index])
        for _ in range(10):
            try:
                return self._build(index, rng)
            except SkipSample:
                index = int(rng.integers(len(self.items)))
        raise RuntimeError("too many unusable samples in a row; check the prepared cache")

    # ------------------------------------------------------------------
    def _other_identity_ref(self, identity, rng):
        if len(self.identities) < 2:
            raise SkipSample("need >= 2 identities for negatives")
        while True:
            other = self.identities[int(rng.integers(len(self.identities)))]
            if other != identity:
                refs = self.by_identity[other]
                return refs[int(rng.integers(len(refs)))]

    def _build(self, index, rng):
        import cv2

        item = self.items[index]
        clip = np.load(f"{self.cache_root}/clips/{item['clip']}.npz")
        n = NUM_FRAMES
        frames = read_frames(f"{self.data_root}/{item['video']}" if not item["video"].startswith("/") else item["video"],
                             int(item["start"]), n)
        if len(frames) < n:
            raise SkipSample("short video")
        h, w = frames[0].shape[:2]
        det = clip["det_box"].astype(np.float32)
        valid = np.isfinite(det[:, 0])
        if valid.sum() < n // 2:
            raise SkipSample("face missing in too many frames")
        face_w = float(np.median(det[valid, 2] - det[valid, 0]))

        # ---- face-centric crop at a random face scale
        size = int(rng.choice(self.crop_sizes)) if self.train else self.crop_sizes[0]
        if size > min(h, w):
            raise SkipSample("frame smaller than crop")
        lo, hi = self.face_px
        target = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        r = float(np.clip(target / face_w, size / min(h, w), 1.0))
        side = int(round(size / r))
        side = min(side, h, w)
        centers = (det[valid, :2] + det[valid, 2:4]) / 2
        cx, cy = centers.mean(0)
        room = max(0.0, (side - face_w * 1.3) / 2)
        cx += rng.uniform(-1, 1) * room * 0.8
        cy += rng.uniform(-1, 1) * room * 0.8
        x0 = int(np.clip(round(cx - side / 2), 0, w - side))
        y0 = int(np.clip(round(cy - side / 2), 0, h - side))
        k = size / side
        to_crop = affine(k, k, -x0 * k, -y0 * k)
        interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        gt = np.stack([cv2.resize(f[y0:y0 + side, x0:x0 + side], (size, size), interpolation=interp)
                       for f in frames])
        flip = bool(self.train and rng.uniform() < 0.5)
        if flip:
            gt = np.ascontiguousarray(gt[:, :, ::-1])
            to_crop = affine(-1, 1, size, 0) @ to_crop

        # ---- canonical geometry (optionally jittered to mimic estimation noise)
        rois = clip["roi"].astype(np.float32).copy()
        if self.train and self.geo_jitter > 0:
            sides = (rois[:, 2] - rois[:, 0])[:, None]
            shift = rng.normal(0, self.geo_jitter, 2) + rng.normal(0, self.geo_jitter / 3, (n, 2))
            scale = 1 + rng.normal(0, self.geo_jitter) + rng.normal(0, self.geo_jitter / 3, (n, 1))
            centers_r = (rois[:, :2] + rois[:, 2:]) / 2 + shift * sides
            half = sides * scale / 2
            rois = np.concatenate([centers_r - half, centers_r + half], 1)
        xyz_maps, mask_maps = clip["xyz"], clip["mask"]
        maps = {f: (xyz_maps[f].astype(np.float32), mask_maps[f].astype(np.float32) / 255.0, rois[f])
                for f in range(n) if valid[f]}
        grids = [face_token_grid(maps, latent_support(lat, n, self.support_mode), (size, size), to_crop)
                 for lat in range(4)]
        tok_xyz = np.stack([g[0] for g in grids])
        tok_cov = np.stack([g[1] for g in grids])
        if flip:
            tok_xyz[..., 0] *= -1
        if (tok_cov > 0.05).sum() < MIN_FACE_TOKENS * 4:
            raise SkipSample("face too small in crop")
        tok_geo = geo_features(tok_xyz, tok_cov)
        face_mask = np.stack([face_pixel_mask(maps[f], (size, size), to_crop) if f in maps
                              else np.zeros((size, size), np.float32) for f in range(OUT_FRAMES)])
        kps = np.full((OUT_FRAMES, 5, 2), np.nan, np.float32)
        kps_src = clip["kps"].astype(np.float32)
        for f in range(OUT_FRAMES):
            if valid[f] and np.isfinite(kps_src[f]).all():
                pts = np.column_stack([kps_src[f], np.ones(5)]) @ to_crop[:2].T
                kps[f] = pts[FLIP_ORDER] if flip else pts

        # ---- degradation (clip-consistent), bicubic back to HR as FlashVSR+ expects
        params = self.deg.sample(rng, n)
        lr, params = self.deg(gt, params)
        lq = self.deg.upsample(lr, (size, size))

        # ---- reference at the video face scale
        face_crop_px = face_w * k
        refs = item["refs"]
        key = refs[int(rng.integers(len(refs)))] if self.train else refs[0]
        neg = bool(self.train and rng.uniform() < self.neg_prob)
        if neg:
            key = self._other_identity_ref(item["identity"], rng)
        sample = dict(gt=gt, lq=lq, tok_xyz=tok_xyz, tok_cov=tok_cov, tok_geo=tok_geo,
                      face_mask=(face_mask * 255).astype(np.uint8), kps=kps, neg=neg,
                      meta=dumps(dict(clip=item["clip"], identity=item["identity"], ref=key, crop=size,
                                      scale=r, flip=flip, face_px=face_crop_px, degradation=params)))
        sample.update(self._reference(key, face_crop_px, params, rng, prefix="ref"))
        if self.with_negative:
            sample.update(self._reference(self._other_identity_ref(item["identity"], rng), face_crop_px,
                                          params, rng, prefix="wrong"))
        return sample

    def _reference(self, key, face_crop_px, clip_params, rng, prefix):
        ref = load_ref(self.cache_root, key)
        ref_face = float(ref["box"][2] - ref["box"][0])
        jitter = 1 + (rng.uniform(-1, 1) * self.ref_scale_jitter if self.train else 0.0)
        size = int(np.clip(round_to(512 * face_crop_px / ref_face * jitter, 16), 64, self.max_ref_size))
        scale = size / 512.0
        hq = resize_to(ref["crop"], size)
        flip = bool(self.train and rng.uniform() < 0.5)
        if flip:
            hq = np.ascontiguousarray(hq[:, ::-1])
        if self.train and rng.uniform() < self.color_aug:
            hq = color_jitter(hq, rng)
        if self.train:
            params = clip_params if rng.uniform() < self.ref_same_deg_prob else self.deg.sample(rng, 1)
        else:
            params = self.deg.preset(self.ref_lq_preset)
        lr, _ = self.deg(hq[None], params)
        lq = self.deg.upsample(lr, (size, size))[0]
        xyz, cov, geo = ref_tokens(ref, scale, flip, size)
        if (cov > 0.05).sum() < MIN_FACE_TOKENS:
            raise SkipSample("reference face too small")
        return {f"{prefix}_hq": hq, f"{prefix}_lq": lq, f"{prefix}_xyz": xyz, f"{prefix}_cov": cov,
                f"{prefix}_geo": geo}


def worker_init(worker_id):
    import random

    import torch

    seed = torch.initial_seed() % (2**32)
    np.random.seed((seed + worker_id) % (2**32))
    random.seed(seed + worker_id)


def collate(batch):
    """Stack video tensors (same crop size required), keep references as lists."""
    import torch

    sizes = {b["gt"].shape[1] for b in batch}
    if len(sizes) != 1:
        raise ValueError("a batch must share one crop size; use --batch-size 1 or a single --crop-sizes value")

    def video(key):   # [B,T,H,W,3] uint8 -> [B,3,T,H,W] float in [-1,1]
        x = torch.from_numpy(np.stack([b[key] for b in batch]))
        return x.permute(0, 4, 1, 2, 3).float().div(127.5).sub(1)

    out = dict(gt=video("gt"), lq=video("lq"),
               tok_xyz=torch.from_numpy(np.stack([b["tok_xyz"] for b in batch])),
               tok_cov=torch.from_numpy(np.stack([b["tok_cov"] for b in batch])),
               tok_geo=torch.from_numpy(np.stack([b["tok_geo"] for b in batch])),
               face_mask=torch.from_numpy(np.stack([b["face_mask"] for b in batch])).float().div(255),
               kps=torch.from_numpy(np.stack([b["kps"] for b in batch])),
               neg=torch.tensor([b["neg"] for b in batch]), meta=[b["meta"] for b in batch])
    for prefix in ("ref", "wrong"):
        if f"{prefix}_hq" not in batch[0]:
            continue
        out[prefix] = [dict(hq=torch.from_numpy(b[f"{prefix}_hq"]).permute(2, 0, 1).float().div(127.5).sub(1),
                            lq=torch.from_numpy(b[f"{prefix}_lq"]).permute(2, 0, 1).float().div(127.5).sub(1),
                            xyz=torch.from_numpy(b[f"{prefix}_xyz"]), cov=torch.from_numpy(b[f"{prefix}_cov"]),
                            geo=torch.from_numpy(b[f"{prefix}_geo"])) for b in batch]
    return out
