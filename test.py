"""Test FaceHint on held-out identities (the `test` split of prepare_data.py).

--mode crop (default; same protocol as validation)
    For every test window and every face size in --face-px, one LQ crop and one
    noise draw go through FlashVSR+ three times:
      base  FlashVSR+ alone
      ours  FaceHint + the correct reference
      wrong FaceHint + another identity's reference (should stay ~= base)
    Results are grouped by the face width inside the crop.

--mode full
    Whole frames of test videos through the streaming pipeline (FaceHintVideoSR:
    detection, tracking, identity routing, multi-person) with the real inference
    kernels. LQ is synthesized from the 768p GT with a fixed RealBasicVSR preset.
    base = no reference; wrong = only another identity's reference (routing should
    reject it, so the output should equal base).

Outputs: <out>/<run>/per_clip.csv, summary.json, summary.md, strips/*.jpg and the
"test" tables + images in runlogs/<run>/RUNLOG.md.

  torchrun --nproc_per_node 4 test.py --checkpoint ckpt/e2e/last.pt \
      --data-root /data/.../dataset --cache /data/.../facehint_cache \
      --flash-root /data/.../FlashVSR_Plus --weights-root /data/.../pretrain/TIGER
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from facehint.data.dataset import FaceHintClips, collate
from facehint.evaluation import crop_outputs, strip
from facehint.flashvsr import FlashVSRPlus
from facehint.metrics import Evaluator, face_psnr
from facehint.pipeline import load_adapter
from facehint.report import bucket_of, markdown, summarize, write_csv
from facehint.runlog import RunLogger
from facehint.utils import dist_info, save_json, seed_everything

CONDITIONS = ("base", "ours", "wrong")
LABELS = {"base": "FlashVSR+", "ours": "FaceHint", "wrong": "错误参考"}
NOTE = ("win_face_psnr/ours = ours 优于 base 的片段比例；specificity_id = 正确参考与错误参考的身份分差；"
        "wrong_drift_face_psnr = 错误参考相对基线的 PSNR-F 偏移（越小越安全）；"
        "bg_delta = 人脸外区域相对基线的平均变化（0..255，应接近 0）。")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--checkpoint", required=True)
    a("--data-root", required=True)
    a("--cache", required=True, help="prepare_data.py output (crop mode)")
    a("--csv", default=None, help="pairing CSV (full mode); default <data-root>/face_ref_pairs_100k.csv")
    a("--flash-root", required=True)
    a("--weights-root", default=None, help="TIGER pretrain dir (ArcFace / SCRFD / DDFA); needed for id_gt and full mode")
    a("--mode", choices=["crop", "full", "both"], default="crop")
    a("--split", default="test")
    a("--items", type=int, default=0, help="max windows / videos (0 = all)")
    a("--crop-size", type=int, default=512)
    a("--face-px", default="48,96,192", help="target face widths in the crop (crop mode)")
    a("--full-frames", type=int, default=49)
    a("--full-preset", default="medium", help="RealBasicVSR preset for full-mode LQ")
    a("--geometry", default=None, help="default: the checkpoint's training geometry")
    a("--strength", type=float, default=1.0)
    a("--seed", type=int, default=0)
    a("--strips", type=int, default=8, help="sample images to save")
    a("--out", default="results")
    a("--run-name", default=None)
    a("--runlog-dir", default="runlogs")
    a("--no-lpips", action="store_true")
    a("--smoke-tiny", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


class Tester:
    def __init__(self, args):
        self.args = args
        self.rank, self.local_rank, self.world = dist_info()
        if self.world > 1:
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        seed_everything(args.seed)
        ckpt_name = Path(args.checkpoint).parent.name
        self.name = args.run_name or time.strftime(f"test-{ckpt_name}-%Y%m%d-%H%M%S")
        self.out = Path(args.out) / self.name
        if self.rank == 0:
            (self.out / "strips").mkdir(parents=True, exist_ok=True)
        self.log = RunLogger(Path(args.runlog_dir) / self.name, self.name, vars(args), enabled=self.rank == 0,
                             extra_env=dict(world_size=self.world))
        self.adapter, self.ckpt = load_adapter(args.checkpoint, self.device)
        self.train_args = self.ckpt.get("train_args", {})
        self.step = int(self.ckpt.get("step", 0))
        self.log.event(f"checkpoint {args.checkpoint} (step {self.step}), 适配器 {self.adapter.num_parameters() / 1e6:.2f}M")
        self.evaluator = Evaluator(args.weights_root, self.device, use_lpips=not args.no_lpips)
        for note in self.evaluator.notes:
            self.log.event(note, "warn")

    def gather(self, rows):
        if self.world == 1:
            return rows
        parts = [None] * self.world
        dist.all_gather_object(parts, rows)
        return [r for part in parts for r in part]

    # ---------------------------------------------------------------- crop
    def flash_for_crops(self):
        if self.args.smoke_tiny:
            from facehint.testing import tiny_flashvsr

            return tiny_flashvsr(self.args.flash_root, self.device)
        # same (sdpa) kernels as training-time validation, so numbers are comparable with RUNLOG val tables
        return FlashVSRPlus(self.args.flash_root, self.device, training=True)

    def run_crops(self):
        args = self.args
        flash = self.flash_for_crops()
        support = self.train_args.get("support_mode", "both")
        rows, strips, skipped = [], [], 0
        sizes = [float(s) for s in args.face_px.split(",") if s.strip()]
        jobs = []
        for size in sizes:
            ds = FaceHintClips(args.data_root, args.cache, args.split, train=False, crop_sizes=(args.crop_size,),
                               face_px=(size, size), with_negative=True, support_mode=support, seed=args.seed,
                               max_items=args.items or None)
            jobs += [(ds, size, i) for i in range(len(ds))]
        self.log.set_status(phase="test-crop", step=0, max_steps=len(jobs))
        for k in range(self.rank, len(jobs), self.world):
            ds, size, i = jobs[k]
            sample = ds[i]
            meta = json.loads(sample["meta"])
            if meta["clip"] != ds.items[i]["clip"]:   # the window was unusable at this face size
                skipped += 1
                continue
            batch = collate([sample])
            outs, gates = crop_outputs(flash, self.adapter, batch, args.seed * 1_000_003 + k, self.device,
                                       strength=args.strength)
            gt13, mask = batch["gt"][0, :, :13].to(self.device), batch["face_mask"][0, :13].to(self.device)
            row = dict(clip=meta["clip"], identity=meta["identity"], target_px=size,
                       face_px=round(float(meta["face_px"]), 1), bucket=bucket_of(meta["face_px"]))
            row.update({f"{c}/gate": g for c, g in gates.items()})
            for name, y in outs.items():
                metrics = self.evaluator(y, gt13, mask, batch["kps"][0], base=None if name == "base" else outs["base"])
                row.update({f"{name}/{m}": v for m, v in metrics.items()})
            rows.append(row)
            if len(strips) < args.strips and self.rank == 0:
                img, caption = strip(batch["lq"][0, :, :13], outs, gt13, mask, batch["ref"][0]["hq"])
                strips.append((f"crop_{len(strips)}_{int(size)}px", img, caption))
            if self.rank == 0:
                self.log.set_status(step=k + 1)
        del flash
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        rows = self.gather(rows)
        skipped = sum(self.gather([skipped]))
        if self.rank == 0:
            self.report("crop", rows, strips, f"片段级测试（{args.split}，crop {args.crop_size}）")
            if skipped:
                self.log.event(f"{skipped} 个 (窗口, 人脸尺寸) 组合不可用而跳过（人脸在裁剪中过小/画面不足）", "warn")
        return rows

    # ---------------------------------------------------------------- full
    def run_full(self):
        from facehint.data.degradation import RealBasicVSRDegradation
        from facehint.data.manifest import read_pairs
        from facehint.data.video_io import read_frames
        from facehint.pipeline import FaceHintVideoSR

        args = self.args
        csv_path = args.csv or str(Path(args.data_root) / "face_ref_pairs_100k.csv")
        pairs = read_pairs(args.data_root, csv_path, split=args.split)
        if args.items:
            pairs = pairs[: args.items]
        identities = sorted({p["identity"] for p in pairs})
        if len(identities) < 2:
            raise ValueError("full mode needs >= 2 test identities (for the wrong-reference condition)")
        geometry = args.geometry or self.train_args.get("geometry", "ddfa")
        flash = None
        if args.smoke_tiny:
            from facehint.testing import tiny_flashvsr

            flash = tiny_flashvsr(args.flash_root, self.device, training=False)
        pipe = FaceHintVideoSR(args.flash_root, args.weights_root, args.checkpoint, device=self.device,
                               geometry=geometry, strength=args.strength, flash=flash)
        deg = RealBasicVSRDegradation()
        refs_of = {}
        for p in pairs:
            refs_of.setdefault(p["identity"], p["refs"])
        rows, strips = [], []
        self.log.set_status(phase="test-full", step=0, max_steps=len(pairs))
        for k in range(self.rank, len(pairs), self.world):
            pair = pairs[k]
            gt = read_frames(pair["video_path"], 0, args.full_frames)
            h, w = (gt[0].shape[0] // 4) * 4, (gt[0].shape[1] // 4) * 4
            gt = np.stack([f[:h, :w] for f in gt])
            lr, _ = deg(gt, deg.preset(args.full_preset))
            other = identities[(identities.index(pair["identity"]) + 1 + k) % len(identities)]
            if other == pair["identity"]:
                other = identities[(identities.index(pair["identity"]) + 1) % len(identities)]
            try:
                ours_id = pipe.load_identity(pair["refs"])
                wrong_id = pipe.load_identity(refs_of[other])
            except ValueError as error:
                self.log.event(f"{pair['id']}: 参考图不可用 ({error})", "warn")
                continue
            outs, stats = {}, {}
            for name, ids, baseline in (("base", [], True), ("ours", [ours_id], False), ("wrong", [wrong_id], False)):
                frames, st = pipe.run(list(lr), ids, keep_frames=True, baseline=baseline)
                outs[name], stats[name] = np.stack(frames), st
            row = dict(clip=pair["id"], identity=pair["identity"], wrong_identity=other, frames=len(gt),
                       size=f"{w}x{h}", seconds_ours=round(stats["ours"]["seconds"], 2),
                       seconds_base=round(stats["base"]["seconds"], 2),
                       ours_chunks_with_faces=stats["ours"].get("chunks_with_faces", 0),
                       wrong_chunks_with_faces=stats["wrong"].get("chunks_with_faces", 0),
                       wrong_identical=bool(np.array_equal(outs["wrong"], outs["base"])))
            mask, kps, face_w = self.gt_faces(pipe, gt)
            row.update(face_px=round(face_w, 1), bucket=bucket_of(face_w))
            to_t = lambda v: torch.from_numpy(v).permute(3, 0, 1, 2).float().div(127.5).sub(1)
            gt_t, base_t = to_t(gt), to_t(outs["base"])
            for name in CONDITIONS:
                y = to_t(outs[name])
                metrics = self.evaluator(y, gt_t, mask, kps, base=None if name == "base" else base_t)
                if y.shape[1] > 13 and mask[13:].sum() > 0:
                    # frames after the first stream chunk attend to a KV cache; training only simulates chunk 0
                    metrics["face_psnr_later"] = face_psnr(y[:, 13:], gt_t[:, 13:], mask[13:])
                row.update({f"{name}/{m}": v for m, v in metrics.items()})
                if stats[name].get("gate_mean") is not None:
                    row[f"{name}/gate"] = stats[name]["gate_mean"]
            rows.append(row)
            if len(strips) < args.strips and self.rank == 0 and mask.sum() > 0:
                lq_up = np.stack([np.asarray(_resize(f, (w, h))) for f in lr])
                ref = np.asarray(ours_id["photos"][0]["crop"])
                img, caption = strip(to_t(lq_up), {c: to_t(outs[c]) for c in CONDITIONS}, gt_t, mask,
                                     torch.from_numpy(ref).permute(2, 0, 1).float().div(127.5).sub(1))
                strips.append((f"full_{len(strips)}", img, caption))
            if self.rank == 0:
                self.log.set_status(step=k + 1)
        rows = self.gather(rows)
        if self.rank == 0:
            self.report("full", rows, strips, f"整帧流式测试（{args.split}，{args.full_frames} 帧，LQ 预设 {args.full_preset}）")
            if rows:
                same = np.mean([r["wrong_identical"] for r in rows])
                self.log.event(f"错误参考时输出与基线逐位相同的视频比例：{same:.0%}（身份路由拒绝了错误参考）")
        return rows

    @staticmethod
    def gt_faces(pipe, gt):
        """Face mask (ellipse in each detected box), 5-point landmarks of the largest face, median width."""
        import cv2

        t, h, w = gt.shape[:3]
        mask = np.zeros((t, h, w), np.float32)
        kps = np.full((t, 5, 2), np.nan, np.float32)
        widths = []
        for i, frame in enumerate(gt):
            faces = pipe.analyzer.detect(frame)
            for f in faces:
                x0, y0, x1, y1 = f["bbox"]
                cv2.ellipse(mask[i], (int((x0 + x1) / 2), int((y0 + y1) / 2)),
                            (max(1, int((x1 - x0) / 2)), max(1, int((y1 - y0) / 2))), 0, 0, 360, 1.0, -1)
            if faces:
                big = max(faces, key=lambda f: f["bbox"][2] - f["bbox"][0])
                kps[i] = big["kps"]
                widths.append(big["bbox"][2] - big["bbox"][0])
        return torch.from_numpy(mask), torch.from_numpy(kps), float(np.median(widths)) if widths else 0.0

    # -------------------------------------------------------------- report
    def report(self, mode, rows, strips, title):
        if not rows:
            self.log.event(f"{mode}: 没有可评估的样本", "error")
            return
        write_csv(self.out / f"per_clip_{mode}.csv", rows)
        summary = summarize(rows, CONDITIONS)
        save_json(self.out / f"summary_{mode}.json", dict(checkpoint=self.args.checkpoint, step=self.step,
                                                         mode=mode, summary=summary))
        (self.out / f"summary_{mode}.md").write_text(markdown(summary, title, CONDITIONS, LABELS, NOTE),
                                                     encoding="utf-8")
        for gname, s in summary.items():
            self.log.log(self.step, "test", bucket=f"{mode}:{gname}", **{k: v for k, v in s.items()})
        for name, img, caption in strips:
            save_image(self.out / "strips" / f"{name}.jpg", img)
            self.log.image(f"test_{name}", img, caption, self.step)
        s = summary["all"]
        self.log.event(f"{mode}: n={s['n']} PSNR-F base {s.get('base/face_psnr', float('nan')):.3f} -> ours "
                       f"{s.get('ours/face_psnr', float('nan')):.3f}; 结果 {self.out}")

    def run(self):
        try:
            if self.args.mode in ("crop", "both"):
                self.run_crops()
            if self.args.mode in ("full", "both"):
                self.run_full()
            self.log.finish("finished", note=f"结果在 {self.out}")
        except BaseException as error:
            self.log.exception(error)
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def _resize(rgb, size):
    from PIL import Image

    return Image.fromarray(rgb).resize(size, Image.BICUBIC)


def save_image(path, array):
    from PIL import Image

    Image.fromarray(array).save(path, quality=90)


def main(argv=None):
    Tester(parse(argv)).run()


if __name__ == "__main__":
    main()
