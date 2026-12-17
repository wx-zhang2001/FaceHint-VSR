"""Full-scene, multi-person streaming inference: FlashVSR+ Turbo + FaceHint.

Frames are read lazily by FlashVSR+'s TemporalVideoStream. While a frame is
pulled, faces are detected, tracked, routed to a reference identity (ArcFace
track voting) and their canonical maps are computed. When the runner projects a
4-latent chunk, the hook builds one FaceQuery per routed face track and lets the
adapter edit only those condition tokens. Without references / confident
matches the output is bit-identical to FlashVSR+.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch

from .adapter import AdapterConfig, FaceHintAdapter
from .data.dataset import ref_tokens, resize_to
from .data.degradation import RealBasicVSRDegradation
from .data.video_io import read_image
from .flashvsr import FlashVSRPlus
from .geometry.ddfa import CanonicalGeometry, crop_roi, face_roi
from .geometry.faces import FaceAnalyzer, FaceTracker
from .geometry.tokens import assign_owner, face_token_grid, geo_features, latent_support
from .packing import RefBank, apply_adapter, queries_from_grid
from .utils import round_to

REF_CROP = 512
REF_ROI_SCALE = 1.6
REF_MAP = 128
FRAME_MAP = 64


def load_adapter(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = AdapterConfig.from_dict(state["adapter_config"])
    model = FaceHintAdapter(cfg)
    model.load_state_dict(state["adapter"])
    return model.to(device).eval(), state


def prepare_reference_photo(rgb, analyzer, geometry):
    """Photo -> aligned 512 crop with face box, canonical map, ArcFace embedding, 3DMM identity."""
    # Some valid portraits receive low SCRFD scores (accurate boxes below 0.5). Retry only
    # reference photos with a permissive decode; strict video tracking is unchanged.
    faces = analyzer.detect(rgb, fallback_threshold=0.02)
    h, w = rgb.shape[:2]

    def clipped_area(face):
        x0, y0, x1, y1 = face["bbox"]
        return max(0.0, min(w, x1) - max(0.0, x0)) * max(0.0, min(h, y1) - max(0.0, y0))

    def valid_faces(candidates):
        return [f for f in candidates if np.isfinite(f["bbox"]).all() and np.isfinite(f["kps"]).all()
                and (f["bbox"][2:] > f["bbox"][:2]).all() and clipped_area(f) >= 32 * 32]

    faces = valid_faces(faces)
    # A very large foreground face can be missed while tiny background faces are found.
    # Zoom out by placing the unchanged image on a larger canvas. Detector outputs are
    # already in canvas pixels, which coincide with original-image pixels in this layout.
    min_main_area = 0.02 * h * w
    if not faces or max(map(clipped_area, faces)) < min_main_area:
        for factor in (2, 4):
            canvas = np.zeros((h * factor, w * factor, 3), dtype=np.uint8)
            canvas[:h, :w] = rgb
            faces.extend(valid_faces(analyzer.detect(canvas, fallback_threshold=0.02)))
            if faces and max(map(clipped_area, faces)) >= min_main_area:
                break
    if not faces:
        raise ValueError("no face found in reference photo")
    face = max(faces, key=clipped_area)
    emb = analyzer.embed(rgb, [face["kps"]])[0]
    roi = face_roi(face["bbox"], REF_ROI_SCALE)
    crop, s = crop_roi(rgb, roi, REF_CROP)
    shift = lambda p: (np.asarray(p, np.float32).reshape(-1, 2) - roi[:2] + 0.5) * s - 0.5
    local = dict(bbox=shift(face["bbox"]).reshape(-1), kps=shift(face["kps"]))
    item = geometry.face_map(crop, local, size=REF_MAP)
    return dict(crop=crop, box=local["bbox"].astype(np.float32), kps=local["kps"].astype(np.float32),
                roi=item["roi"], xyz=item["xyz"], mask=item["mask"], emb=emb.astype(np.float32),
                id_coeff=item["id_coeff"])


class Sink:
    def __init__(self, height, width, writer=None, keep=False):
        self.h, self.w, self.writer, self.keep = height, width, writer, keep
        self.count, self.frames = 0, []

    def append(self, chunk):
        for frame in chunk[0, :, :, :self.h, :self.w].unbind(1):
            rgb = frame.float().add(1).mul(127.5).round().clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            if self.writer is not None:
                self.writer(rgb)
            if self.keep:
                self.frames.append(rgb)
        self.count += chunk.shape[2]


class FaceHintVideoSR:
    def __init__(self, flash_root, weights_root, checkpoint=None, device="cuda", geometry=None, det_size=640,
                 decode_every=4, seed=1, id_threshold=0.3, id_margin=0.05, strength=1.0, ref_lq_preset="medium",
                 support_mode=None, min_face_px=24, max_faces=8, flash=None):
        """Without a checkpoint this is plain FlashVSR+ (no face models are loaded)."""
        self.device = torch.device(device)
        self.flash = flash or FlashVSRPlus(flash_root, device, training=False, seed=seed, decode_every=decode_every)
        self.deg = RealBasicVSRDegradation()
        self.adapter, self.ckpt = (None, None) if checkpoint is None else load_adapter(checkpoint, self.device)
        trained = (self.ckpt or {}).get("train_args", {})
        trained_geo = trained.get("geometry")
        if geometry and trained_geo and trained_geo != geometry:
            raise ValueError(f"adapter trained with --geometry {trained_geo}, got {geometry}")
        geometry = geometry or trained_geo or "ddfa"
        support_mode = support_mode or trained.get("support_mode") or "both"
        self.analyzer = self.geometry = None
        if self.adapter is not None:
            self.analyzer = FaceAnalyzer(weights_root, det_size, device)
            self.geometry = CanonicalGeometry(geometry, weights_root, device)
        self.id_threshold, self.id_margin, self.strength = id_threshold, id_margin, strength
        self.ref_lq_preset, self.support_mode = ref_lq_preset, support_mode
        self.min_face_px, self.max_faces = min_face_px, max_faces

    # ------------------------------------------------------------ references
    def load_identity(self, paths):
        if self.analyzer is None:
            raise ValueError("references need an adapter checkpoint")
        photos = [prepare_reference_photo(read_image(p), self.analyzer, self.geometry) for p in paths]
        emb = np.mean([p["emb"] for p in photos], 0)
        coeffs = [p["id_coeff"] for p in photos if p["id_coeff"] is not None]
        return dict(photos=photos, emb=emb / np.linalg.norm(emb), id_coeff=np.mean(coeffs, 0) if coeffs else None,
                    banks={}, paths=list(paths))

    @torch.inference_mode()
    def bank(self, identity, face_px) -> RefBank | None:
        banks = []
        for photo in identity["photos"]:
            ref_face = float(photo["box"][2] - photo["box"][0])
            size = int(np.clip(round_to(REF_CROP * face_px / ref_face, 16), 64, 768))
            key = (id(photo), size)
            if key not in identity["banks"]:
                hq = resize_to(photo["crop"], size)
                lr, _ = self.deg(hq[None], self.deg.preset(self.ref_lq_preset))
                lq = self.deg.upsample(lr, (size, size))[0]
                xyz, cov, geo = ref_tokens(photo, size / REF_CROP, False, size)
                to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(127.5).sub(1)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    hq_tok = self.flash.encode_still(to_t(hq)[None].to(self.device))[0]
                    lq_tok = self.flash.encode_still(to_t(lq)[None].to(self.device))[0]
                keep = torch.from_numpy(cov.reshape(-1) > 0.05).to(self.device)
                identity["banks"][key] = None if int(keep.sum()) < 4 else RefBank(
                    lq_tok[keep], hq_tok[keep], torch.from_numpy(xyz.reshape(-1, 3)).to(self.device)[keep],
                    torch.from_numpy(geo.reshape(-1, geo.shape[-1])).to(self.device)[keep],
                    float(np.sqrt(np.clip(cov, 0, 1).sum())))
            if identity["banks"][key] is not None:
                banks.append(identity["banks"][key])
        if not banks:
            return None
        if len(banks) == 1:
            return banks[0]
        return RefBank(torch.cat([b.k_lq for b in banks]), torch.cat([b.k_hq for b in banks]),
                       torch.cat([b.xyz for b in banks]), torch.cat([b.geo for b in banks]),
                       float(np.mean([b.face_tokens for b in banks])))

    # ------------------------------------------------------------------ run
    @torch.inference_mode()
    def run(self, frames, identities, scale=4, writer=None, keep_frames=False, baseline=False, log=None):
        """frames: iterable of LR RGB uint8 frames. identities: list from load_identity()."""
        from PIL import Image

        flash = self.flash
        it = iter(frames)
        first = next(it)
        h, w = first.shape[0] * scale, first.shape[1] * scale
        ph, pw = (-h) % 128, (-w) % 128
        hp, wp = h + ph, w + pw
        tracker = FaceTracker(np.stack([i["emb"] for i in identities]) if identities else np.zeros((0, 512)),
                              id_threshold=self.id_threshold, id_margin=self.id_margin)
        face_log: dict[int, list] = {}
        stats = defaultdict(float)
        active = bool(identities) and self.adapter is not None and not baseline and self.strength != 0
        seen = [0]

        def analyze(index, hr):
            faces = self.analyzer.detect(hr)
            faces = [f for f in faces if f["bbox"][2] - f["bbox"][0] >= self.min_face_px]
            faces = sorted(faces, key=lambda f: -(f["bbox"][2] - f["bbox"][0]))[: self.max_faces]
            embs = self.analyzer.embed(hr, [f["kps"] for f in faces]) if faces else None
            faces = tracker.update(index, faces, embs)
            entries = []
            for f in faces:
                ident = identities[f["identity"]] if f["identity"] >= 0 else None
                try:
                    m = self.geometry.face_map(hr, f, size=FRAME_MAP,
                                               identity=None if ident is None else ident["id_coeff"])
                except ValueError:
                    continue
                entries.append(dict(track=f["track"], width=float(f["bbox"][2] - f["bbox"][0]),
                                    item=(m["xyz"], m["mask"], m["roi"])))
            face_log[index] = entries
            stats["faces"] += len(entries)

        def chunks():
            for index, lr in enumerate(_chain(first, it)):
                hr = np.array(Image.fromarray(lr).resize((w, h), Image.BICUBIC))
                if active:
                    analyze(index, hr)
                seen[0] = index + 1
                if ph or pw:
                    hr = np.pad(hr, ((0, ph), (0, pw), (0, 0)), mode="edge")
                x = torch.from_numpy(np.ascontiguousarray(hr)).permute(2, 0, 1).float().div(127.5).sub(1)
                yield x[None, :, None]

        def hook(process_index, conditions):
            latents = [4 * process_index + k for k in range(4)]
            last = seen[0] - 1
            tracks = {}
            for slot, lat in enumerate(latents):
                for f in latent_support(lat, last + 1, self.support_mode):
                    for e in face_log.get(f, []):
                        tracks.setdefault(e["track"], defaultdict(dict))[slot][f] = e
            current = {t["id"]: t["identity"] for t in tracker.tracks}
            grids = []
            for track_id, by_slot in tracks.items():
                ident = current.get(track_id, -1)
                if ident < 0:
                    continue
                xyz = np.zeros((4, hp // 16, wp // 16, 3), np.float32)
                cov = np.zeros((4, hp // 16, wp // 16), np.float32)
                widths = []
                for slot, lat in enumerate(latents):
                    sup = latent_support(lat, last + 1, self.support_mode)
                    maps = {f: e["item"] for f, e in by_slot[slot].items()}
                    widths += [e["width"] for e in by_slot[slot].values()]
                    xyz[slot], cov[slot] = face_token_grid(maps, sup, (hp, wp))
                if widths:
                    grids.append((track_id, ident, xyz, cov, float(np.median(widths))))
            if not grids:
                return conditions
            owner = np.stack([assign_owner([g[3][s] for g in grids]) for s in range(4)])
            queries = []
            for j, (track_id, ident, xyz, cov, width) in enumerate(grids):
                bank = self.bank(identities[ident], width)
                if bank is None:
                    continue
                q = queries_from_grid(0, torch.from_numpy(xyz).to(self.device),
                                      torch.from_numpy(geo_features(xyz, cov)).to(self.device),
                                      torch.from_numpy(cov).to(self.device), bank,
                                      owner=torch.from_numpy(owner).to(self.device), owner_id=j)
                if q is not None:
                    queries.append(q)
            if not queries:
                return conditions
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                new, out = apply_adapter(self.adapter, conditions, queries, self.strength)
            stats["chunks_with_faces"] += 1
            stats["face_queries"] += len(queries)
            stats["gate_sum"] += float(out["gate"][out["batch"]["q_mask"]].mean())
            for f in [f for f in face_log if f < 4 * latents[0] - 8]:
                face_log.pop(f, None)
            return new

        from inference.preprocessing import TemporalVideoStream

        sink = Sink(h, w, writer, keep_frames)
        stream = TemporalVideoStream(chunks(), 4, 4)
        start = time.time()
        try:
            if active:
                with flash.chunk_hook(hook):
                    flash.runner.run(stream, None, segment_writer=sink)
            else:
                flash.runner.run(stream, None, segment_writer=sink)
            if sink.count != stream.source_frames:
                raise RuntimeError(f"output frames {sink.count} != input frames {stream.source_frames}")
        finally:
            stream.close()
        stats = dict(stats)
        stats.update(frames=sink.count, seconds=time.time() - start, size=[h, w], active=active)
        if stats.get("chunks_with_faces"):
            stats["gate_mean"] = stats.pop("gate_sum") / stats["chunks_with_faces"]
        return sink.frames if keep_frames else None, stats


def _chain(first, rest):
    yield first
    yield from rest
