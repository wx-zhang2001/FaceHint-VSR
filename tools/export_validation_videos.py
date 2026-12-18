#!/usr/bin/env python3
"""Export training-protocol validation windows as Ours/Base/four-way videos.

Run with torchrun for sharded multi-GPU export. Every window uses the same LQ,
noise, and frozen FlashVSR+ for every checkpoint, matching train.py validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw

from facehint.data.dataset import FaceHintClips, collate
from facehint.data.manifest import resolve
from facehint.data.video_io import VideoWriter, video_info
from facehint.evaluation import autocast, batch_queries
from facehint.flashvsr import FlashVSRPlus
from facehint.metrics import Evaluator
from facehint.packing import apply_adapter
from facehint.pipeline import load_adapter
from facehint.utils import dist_info, save_json, seed_everything, to_uint8


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_argument
    a("--checkpoints", nargs="+", type=Path, required=True)
    a("--data-root", type=Path, required=True)
    a("--cache", type=Path, required=True)
    a("--flash-root", type=Path, required=True)
    a("--weights-root", type=Path, required=True)
    a("--out", type=Path, required=True)
    a("--items", type=int, default=32)
    a("--crop-size", type=int, default=512)
    a("--face-px", default="48,320")
    a("--support-mode", default="both")
    a("--fps", type=float, default=0, help="override source fps; 0 reads each source video")
    a("--resume", action="store_true")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frames_uint8(video):
    return [to_uint8(video[:, t]) for t in range(video.shape[1])]


def write_video(path, frames, fps):
    writer = VideoWriter(path, fps, quality=9)
    try:
        for frame in frames:
            writer.write(np.ascontiguousarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def comparison_frame(frames, labels, header=56):
    h, w = frames[0].shape[:2]
    out = np.zeros((h + header, w * len(frames), 3), dtype=np.uint8)
    for j, (frame, label) in enumerate(zip(frames, labels)):
        x = j * w
        out[header:, x:x + w] = frame
        cv2.putText(out, label, (x + 14, 37), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def export_window(directory, step, lq, base, ours, gt, fps):
    directory.mkdir(parents=True, exist_ok=True)
    write_video(directory / "flashvsr_plus.mp4", base, fps)
    write_video(directory / "ours.mp4", ours, fps)
    comparison = directory / "comparison_LQ_Base_Ours_GT.mp4"
    writer = VideoWriter(comparison, fps, quality=9)
    labels = ["LQ", "FlashVSR+", f"FaceHint step {step}", "GT"]
    try:
        for t in range(len(base)):
            row = comparison_frame([lq[t], base[t], ours[t], gt[t]], labels)
            if t == len(base) // 2:
                middle = row.copy()
            writer.write(row)
    finally:
        writer.close()
    Image.fromarray(middle).save(directory / "comparison_middle.png")
    height, width = base[0].shape[:2]
    expected = [(directory / "flashvsr_plus.mp4", width, height),
                (directory / "ours.mp4", width, height),
                (comparison, width * 4, height + 56)]
    for path, width, height in expected:
        info = video_info(path)
        if info["frames"] != len(base) or (info["width"], info["height"]) != (width, height):
            raise RuntimeError(f"invalid export {path}: {info}")


def complete_window(directory, frames):
    files = ["flashvsr_plus.mp4", "ours.mp4", "comparison_LQ_Base_Ours_GT.mp4",
             "comparison_middle.png", "metrics.json"]
    return (directory / "metrics.json").is_file() and all((directory / f).is_file() for f in files) \
        and json.loads((directory / "metrics.json").read_text()).get("frames") == frames


def contact_sheet(rows, path):
    thumbs = []
    for row in rows:
        image = Image.open(row["comparison_image"]).convert("RGB")
        image.thumbnail((768, 214), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (768, 238), "black")
        tile.paste(image, (0, 24))
        ImageDraw.Draw(tile).text((8, 6), f"window {row['index']:02d} | {row['clip']} | ID {row['identity']}", fill="white")
        thumbs.append(tile)
    sheet = Image.new("RGB", (768 * 4, 238 * ((len(thumbs) + 3) // 4)), "black")
    for j, tile in enumerate(thumbs):
        sheet.paste(tile, ((j % 4) * 768, (j // 4) * 238))
    sheet.save(path, quality=94)


def mean_metrics(rows):
    keys = sorted({k for row in rows for k in row if k.startswith(("base/", "ours/"))} | {"gate"})
    return {k: float(np.nanmean([row.get(k, np.nan) for row in rows])) for k in keys}


def write_summary(step_rows, checkpoint, directory):
    rows = sorted(step_rows, key=lambda r: r["index"])
    fields = ["index", "clip", "identity", "video", "start", "seed", "fps", "gate"]
    fields += sorted({k for row in rows for k in row if k.startswith(("base/", "ours/"))})
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    mean = mean_metrics(rows)
    summary = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), step=rows[0]["step"],
                   items=len(rows), frames=rows[0]["frames"], metrics=mean,
                   delta={k: mean["ours/" + k] - mean["base/" + k]
                          for k in ("psnr", "face_psnr", "face_lpips", "id_gt", "hf_ratio", "t_err")})
    save_json(directory / "summary.json", summary)
    lines = [f"# Validation export — step {rows[0]['step']}", "",
             f"{len(rows)}-window training protocol; 13 frames per window; checkpoint: `{checkpoint}`", "",
             "| metric | FlashVSR+ | FaceHint | delta |", "|---|---:|---:|---:|"]
    for key in ("psnr", "face_psnr", "face_lpips", "id_gt", "hf_ratio", "t_err"):
        lines.append(f"| {key} | {mean['base/' + key]:.6f} | {mean['ours/' + key]:.6f} | "
                     f"{mean['ours/' + key] - mean['base/' + key]:+.6f} |")
    lines += ["", f"gate: {mean['gate']:.6f}; bg_delta: {mean['ours/bg_delta']:.6f}"]
    (directory / "summary.md").write_text("\n".join(lines) + "\n")
    contact_sheet(rows, directory / "contact_sheet.jpg")
    return summary


def main():
    args = parse()
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise FileExistsError(f"output is not empty; use --resume: {args.out}")
    rank, local_rank, world = dist_info()
    if world > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_everything(0)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        save_json(args.out / "export_config.json", dict(vars(args), comparison_order=["LQ", "FlashVSR+", "Ours", "GT"]))
    if world > 1:
        dist.barrier()

    models = []
    for path in args.checkpoints:
        model, state = load_adapter(path, device)
        step = int(state["step"])
        models.append(dict(step=step, model=model, checkpoint=path,
                           directory=args.out / f"step_{step:07d}"))
        print(f"[rank {rank}] loaded {path} at step {step}", flush=True)
        del state
    flash = FlashVSRPlus(args.flash_root, device, training=True)
    evaluator = Evaluator(args.weights_root, device)
    face_px = tuple(float(v) for v in args.face_px.split(","))
    dataset = FaceHintClips(args.data_root, args.cache, "val", train=False, crop_sizes=(args.crop_size,),
                            face_px=face_px, support_mode=args.support_mode, seed=0,
                            max_items=args.items, with_negative=False)
    rows = []
    for i in range(rank, len(dataset), world):
        item = dataset.items[i]
        directories = [m["directory"] / "windows" / f"window_{i:03d}" for m in models]
        done = [complete_window(d, 13) for d in directories]
        for m, d, ok in zip(models, directories, done):
            if ok:
                row = json.loads((d / "metrics.json").read_text())
                row.update(step=m["step"], comparison_image=str(d / "comparison_middle.png"))
                rows.append(row)
        if all(done):
            print(f"[rank {rank}] window {i:02d} already complete", flush=True)
            continue
        batch = collate([dataset[i]])
        source = resolve(args.data_root, item["video"])
        fps = args.fps or (video_info(source)["fps"] if source.is_file() else 24.0)
        lq = batch["lq"][:1].to(device)
        gt = batch["gt"][0, :, :13].to(device)
        mask = batch["face_mask"][0, :13].to(device)
        generator = torch.Generator(device=device).manual_seed(1000 + i)
        noise = torch.randn(1, 16, 4, lq.shape[-2] // 8, lq.shape[-1] // 8,
                            device=device, generator=generator, dtype=flash.dtype)
        with torch.no_grad(), autocast(device):
            conditions = flash.project(lq)
            base = flash.decode(flash.dit_chunk(noise, conditions, False), lq[:, :, :13], False)[0].float()
            queries = batch_queries(flash, batch, "ref", device)
            base_metrics = evaluator(base, gt, mask, batch["kps"][0])
            lq_frames = frames_uint8(batch["lq"][0, :, :13])
            gt_frames = frames_uint8(gt)
            base_frames = frames_uint8(base)
            for m, directory, ok in zip(models, directories, done):
                if ok:
                    continue
                new, info = apply_adapter(m["model"], conditions, queries)
                ours = flash.decode(flash.dit_chunk(noise, new, False), lq[:, :, :13], False)[0].float()
                gate = float(info["gate"][info["batch"]["q_mask"]].float().mean()) if info is not None else 0.0
                ours_metrics = evaluator(ours, gt, mask, batch["kps"][0], base=base)
                ours_frames = frames_uint8(ours)
                export_window(directory, m["step"], lq_frames, base_frames, ours_frames, gt_frames, fps)
                row = dict(step=m["step"], index=i, clip=item["clip"], identity=item["identity"],
                           video=item["video"], start=item["start"], seed=1000 + i, fps=fps,
                           frames=13, gate=gate, comparison_image=str(directory / "comparison_middle.png"))
                row.update({"base/" + k: v for k, v in base_metrics.items()})
                row.update({"ours/" + k: v for k, v in ours_metrics.items()})
                save_json(directory / "metrics.json", row)
                rows.append(row)
                print(f"[rank {rank}] window {i:02d} step {m['step']} gate={gate:.5f}", flush=True)
            del conditions, base, queries, ours
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, rows)
        rows = [row for part in parts for row in part]
        dist.barrier()
    summaries = []
    if rank == 0:
        for m in models:
            selected = [row for row in rows if row["step"] == m["step"]]
            if len(selected) != len(dataset):
                raise RuntimeError(f"step {m['step']} has {len(selected)} rows, expected {len(dataset)}")
            summaries.append(write_summary(selected, m["checkpoint"], m["directory"]))
        save_json(args.out / "summary.json", dict(items=len(dataset), frames=13, checkpoints=summaries,
                                                  comparison_order=["LQ", "FlashVSR+", "Ours", "GT"]))
        print(json.dumps({"out": str(args.out), "summaries": [
            {"step": s["step"], "items": s["items"], "delta": s["delta"]} for s in summaries
        ]}, ensure_ascii=False, indent=2), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

