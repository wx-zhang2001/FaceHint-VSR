"""Offline preparation (run once, sharded over GPUs). Training then never runs detectors,
3DMM fitting or FlashVSR+ inference inside the data path.

  torchrun --nproc_per_node 4 prepare_data.py --data-root /data/.../dataset \
      --csv /data/.../face_ref_pairs_100k.csv --cache /data/.../facehint_cache \
      --weights-root /data/.../pretrain/TIGER

Per reference photo : aligned 512 crop, face box / landmarks, 128x128 canonical map, ArcFace, 3DMM id.
Per 17-frame window : target-face box / landmarks / ROI / 64x64 canonical map per frame.
Canonical maps of video frames use the reference 3DMM identity (as in face-vsr) and are fitted on
a x4 down-up copy of the frame by default (--geo-source lr), i.e. under the same blur the model sees.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from facehint.data.manifest import clip_key, read_pairs, ref_key
from facehint.data.video_io import read_frames, read_image, video_info
from facehint.geometry.ddfa import CanonicalGeometry
from facehint.geometry.faces import FaceAnalyzer, iou
from facehint.pipeline import FRAME_MAP, prepare_reference_photo
from facehint.runlog import RunLogger
from facehint.utils import dist_info, save_json

FRAMES = 17


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--weights-root", required=True, help="TIGER pretrain root (DDFAV3/, insightface_models/)")
    p.add_argument("--geometry", default="ddfa", choices=["ddfa", "affine5"])
    p.add_argument("--geo-source", default="lr", choices=["lr", "hq"])
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--limit", type=int, default=0, help="max CSV rows per split (0 = all)")
    p.add_argument("--windows-per-video", type=int, default=2)
    p.add_argument("--min-face", type=float, default=32.0, help="min median face width (px) of a window")
    p.add_argument("--min-id-sim", type=float, default=0.2)
    p.add_argument("--min-valid", type=int, default=13, help="min frames with the target face per window")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--runlog-dir", default="runlogs")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def encode_jpg(rgb, quality=95):
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return np.frombuffer(buf.tobytes(), np.uint8)


def prepare_ref(path, cache, analyzer, geometry):
    key = ref_key(path)
    out = cache / "refs" / f"{key}.npz"
    if out.is_file():
        z = np.load(out)
        return key, z["emb"], (z["id_coeff"] if z["id_coeff"].size else None)
    info = prepare_reference_photo(read_image(path), analyzer, geometry)
    save_npz(out, crop_jpg=encode_jpg(info["crop"]), box=info["box"], kps=info["kps"], roi=info["roi"],
             xyz=info["xyz"].astype(np.float16), mask=(np.clip(info["mask"], 0, 1) * 255).astype(np.uint8),
             emb=info["emb"], id_coeff=info["id_coeff"] if info["id_coeff"] is not None else np.zeros(0, np.float32),
             source=np.array(str(path)))
    return key, info["emb"], info["id_coeff"]


def down_up(rgb, scale=4):
    import cv2

    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def prepare_window(row, start, frames, ref_emb, id_coeff, args, analyzer, geometry):
    n = len(frames)
    det = np.full((n, 4), np.nan, np.float32)
    kps = np.full((n, 5, 2), np.nan, np.float32)
    roi = np.zeros((n, 4), np.float32)
    xyz = np.zeros((n, FRAME_MAP, FRAME_MAP, 3), np.float16)
    mask = np.zeros((n, FRAME_MAP, FRAME_MAP), np.uint8)
    sims = np.full(n, np.nan, np.float32)
    others = []
    prev = None
    for f, rgb in enumerate(frames):
        faces = analyzer.detect(rgb)
        if not faces:
            continue
        embs = analyzer.embed(rgb, [x["kps"] for x in faces])
        score = embs @ ref_emb
        j = int(np.argmax(score))
        if score[j] < args.min_id_sim:
            continue
        if prev is not None and iou(prev, faces[j]["bbox"]) < 0.2:
            continue   # identity jump between neighboring frames
        prev = faces[j]["bbox"]
        for i, face in enumerate(faces):
            if i != j:
                others.append([f, *face["bbox"]])
        source = down_up(rgb) if args.geo_source == "lr" else rgb
        try:
            m = geometry.face_map(source, faces[j], size=FRAME_MAP, identity=id_coeff)
        except ValueError:
            continue
        det[f], kps[f], roi[f], sims[f] = faces[j]["bbox"], faces[j]["kps"], m["roi"], score[j]
        xyz[f] = m["xyz"].astype(np.float16)
        mask[f] = (np.clip(m["mask"], 0, 1) * 255).astype(np.uint8)
    valid = np.isfinite(det[:, 0])
    if valid.sum() < args.min_valid:
        return None, "too_few_face_frames"
    width = float(np.median(det[valid, 2] - det[valid, 0]))
    if width < args.min_face:
        return None, "face_too_small"
    arrays = dict(det_box=det, kps=kps, roi=roi, xyz=xyz, mask=mask, sim=sims,
                  others=np.array(others, np.float32).reshape(-1, 5))
    meta = dict(face_w=width, valid=int(valid.sum()), sim=float(np.nanmean(sims)))
    return (arrays, meta), "ok"


def read_jsonl_keys(paths):
    keys = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                keys.add(json.loads(line)["clip"])
    return keys


def merge_parts(cache, split, world):
    """All part files (any earlier world size too), one line per clip."""
    if not all((cache / f".done_{split}_{r}").is_file() for r in range(world)):
        return False
    by_clip = {}
    for part in sorted(cache.glob(f"manifest_{split}.part*.jsonl")):
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.strip():
                by_clip[json.loads(line)["clip"]] = line
    lines = [by_clip[k] for k in sorted(by_clip)]
    tmp = cache / f"manifest_{split}.jsonl.tmp"
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, cache / f"manifest_{split}.jsonl")
    return True


def main():
    args = parse()
    rank, local_rank, world = dist_info()
    cache = Path(args.cache)
    (cache / "refs").mkdir(parents=True, exist_ok=True)
    (cache / "clips").mkdir(parents=True, exist_ok=True)
    device = f"cuda:{local_rank}" if args.geometry == "ddfa" else "cpu"
    name = args.run_name or time.strftime("prepare-%Y%m%d-%H%M%S")
    log = RunLogger(Path(args.runlog_dir) / name, name, vars(args), enabled=rank == 0)
    settings = dict(geometry=args.geometry, geo_source=args.geo_source, frames=FRAMES, frame_map=FRAME_MAP,
                    csv=str(args.csv), min_face=args.min_face, min_id_sim=args.min_id_sim)
    meta_path = cache / "meta.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in settings} != settings:
            raise SystemExit(f"cache {cache} was prepared with different settings: {old}")
    elif rank == 0:
        save_json(meta_path, settings)
    for split in args.splits.split(","):
        (cache / f".done_{split}_{rank}").unlink(missing_ok=True)
        if rank == 0:   # rewritten once every rank has finished this run
            (cache / f"manifest_{split}.jsonl").unlink(missing_ok=True)
    try:
        analyzer = FaceAnalyzer(args.weights_root, args.det_size, device)
        geometry = CanonicalGeometry(args.geometry, args.weights_root, device)
        for split in args.splits.split(","):
            rows = read_pairs(args.data_root, args.csv, split)
            if args.limit:
                rows = rows[: args.limit]
            mine = rows[rank::world]
            log.set_status(phase=f"prepare-{split}", step=0, max_steps=len(mine))
            log.event(f"{split}: {len(rows)} rows, this rank {len(mine)}")
            part = cache / f"manifest_{split}.part{rank}.jsonl"
            rejected = cache / f"rejected_{split}.part{rank}.jsonl"
            # resume: skip windows accepted or rejected by any earlier run (exceptions are retried)
            done_keys = read_jsonl_keys(list(cache.glob(f"manifest_{split}.part*.jsonl"))
                                        + list(cache.glob(f"rejected_{split}.part*.jsonl")))
            if done_keys:
                log.event(f"{split}: 跳过已处理的 {len(done_keys)} 个窗口（断点续跑）")
            counts = dict(ok=0)
            t0 = time.time()
            for i, row in enumerate(mine):
                refs, bad_refs = [], []
                for ref_path in row["refs"]:
                    try:
                        refs.append(prepare_ref(ref_path, cache, analyzer, geometry))
                    except Exception as error:
                        bad_refs.append((ref_path, error))
                if bad_refs:
                    counts["ref_error"] = counts.get("ref_error", 0) + len(bad_refs)
                    counts["ref_partial" if refs else "ref_all_failed"] = counts.get(
                        "ref_partial" if refs else "ref_all_failed", 0) + 1
                    if counts["ref_error"] <= 20:
                        log.event(f"参考图失败 {[(p, str(e)) for p, e in bad_refs]}", "warn")
                # One reliable reference is sufficient; a single bad pose must not discard
                # the whole video when its other references are usable.
                if not refs:
                    continue
                keys = [r[0] for r in refs]
                emb = np.mean([r[1] for r in refs], 0)
                emb = emb / np.linalg.norm(emb)
                coeffs = [r[2] for r in refs if r[2] is not None and len(r[2])]
                id_coeff = np.mean(coeffs, 0) if coeffs else None
                try:
                    info = video_info(row["video_path"])
                except IOError as error:
                    counts["video_error"] = counts.get("video_error", 0) + 1
                    log.event(str(error), "warn")
                    continue
                total = info["frames"]
                if total < FRAMES:
                    counts["short"] = counts.get("short", 0) + 1
                    continue
                starts = sorted({int(round(s)) for s in np.linspace(0, total - FRAMES, args.windows_per_video)})
                for start in starts:
                    key = clip_key(row["video"], start)
                    if key in done_keys:
                        continue
                    try:
                        frames = read_frames(row["video_path"], start, FRAMES)
                        if len(frames) < FRAMES:
                            result, reason = None, "short"
                        else:
                            result, reason = prepare_window(row, start, frames, emb, id_coeff, args, analyzer,
                                                            geometry)
                    except Exception as error:
                        reason, result = "error", None
                        if counts.get("error", 0) < 20:
                            log.event(f"窗口失败 {row['video']}@{start}: {error}\n{traceback.format_exc()}", "warn")
                    counts[reason] = counts.get(reason, 0) + 1
                    if result is None:
                        if reason != "error":
                            with open(rejected, "a", encoding="utf-8") as f:
                                f.write(json.dumps(dict(clip=key, video=row["video"], start=start, reason=reason)) + "\n")
                        continue
                    arrays, meta = result
                    save_npz(cache / "clips" / f"{key}.npz", **arrays)
                    line = dict(clip=key, video=row["video"], start=start, identity=row["identity"], refs=keys,
                                split=split, size=[info["height"], info["width"]], **meta)
                    with open(part, "a", encoding="utf-8") as f:
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")
                if (i + 1) % 20 == 0 or i + 1 == len(mine):
                    rate = (i + 1) / max(time.time() - t0, 1e-6)
                    log.set_status(step=i + 1)
                    log.log(i + 1, "prepare", split=split, rows_per_s=rate, **counts)
            (cache / f".done_{split}_{rank}").write_text(json.dumps(counts))
            log.event(f"{split} rank{rank} 完成: {counts}")
            with open(cache / ".merge.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if merge_parts(cache, split, world):
                    log.event(f"manifest_{split}.jsonl 已合并")
        if rank == 0:
            for split in args.splits.split(","):
                deadline = time.time() + 6 * 3600
                while not (cache / f"manifest_{split}.jsonl").is_file() and time.time() < deadline:
                    time.sleep(10)
                path = cache / f"manifest_{split}.jsonl"
                count = sum(1 for _ in open(path, encoding="utf-8")) if path.is_file() else 0
                log.event(f"manifest_{split}.jsonl: {count} 个窗口")
                log.log(0, "prepare", split=split, windows=count)
        log.finish("finished")
    except BaseException as error:
        log.exception(error)
        raise


if __name__ == "__main__":
    main()
