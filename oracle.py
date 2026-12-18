"""Oracle study: where can extra face information enter frozen FlashVSR+ and still be used?

No adapter is involved. Ground truth plays the role of a perfect hint, injected at
different places of the same frozen model (same LQ crop, same noise):

  base            FlashVSR+ (LQ everywhere)
  cond_face       block-0 condition tokens of the face := C(GT)       <- FaceHint's write site
  cond_face_deep  block 0 unchanged, C(GT)-C(LQ) added at the face tokens of block --deep-block
  cond_face_multi C(GT)-C(LQ) added at the face tokens of three deep blocks
  cond_all        all block-0 condition tokens := C(GT)
  pix_face        GT face pasted into the LQ video (projection and decoder both see it)
  dec_face        GT face pasted only into the TCDecoder's LQ input (DiT unchanged)
                  = the best a decoder-end adapter could do

Reading the result:
  cond_face >> dec_face  -> detail must enter before / inside the DiT, not at the decoder end (Q1)
  cond_face ~= pix_face  -> the condition space carries what pixels carry; writing there loses nothing
  cond_face bg_delta     -> how local FlashVSR+ keeps a face-only change (full-scene harmony)

  torchrun --nproc_per_node 4 oracle.py --data-root ... --cache ... --flash-root ... --weights-root ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from facehint.data.dataset import FaceHintClips, collate
from facehint.evaluation import autocast, strip
from facehint.flashvsr import FlashVSRPlus
from facehint.metrics import Evaluator, dilate
from facehint.report import bucket_of, markdown, summarize, write_csv
from facehint.runlog import RunLogger
from facehint.utils import dist_info, save_json, seed_everything

CONDITIONS = ("base", "cond_face", "cond_face_deep", "cond_face_multi", "cond_all", "pix_face", "dec_face")
NOTE = ("cond_face 明显好于 dec_face：信息必须在 DiT 之前/之中进入（插在解码器末端无法生成细节）；"
        "cond_face 接近 pix_face：条件 token 空间足以承载人脸细节；"
        "cond_face 的 bg_delta：只改人脸 token 时 FlashVSR+ 对背景的影响。")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--data-root", required=True)
    a("--cache", required=True)
    a("--flash-root", required=True)
    a("--weights-root", default=None)
    a("--split", default="val")
    a("--items", type=int, default=64)
    a("--crop-size", type=int, default=512)
    a("--face-px", default="48,96,192")
    a("--deep-block", type=int, default=10)
    a("--seed", type=int, default=0)
    a("--strips", type=int, default=6)
    a("--out", default="results")
    a("--run-name", default=None)
    a("--runlog-dir", default="runlogs")
    a("--no-lpips", action="store_true")
    a("--smoke-tiny", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def paste_mask(face_mask, frames):
    """[13,H,W] output-frame face mask -> feathered [frames,H,W] mask for the LQ input frames."""
    m = dilate(face_mask, 4)
    m = torch.cat([m, m[-1:].expand(frames - m.shape[0], -1, -1)]) if frames > m.shape[0] else m[:frames]
    return F.avg_pool2d(m[:, None], 9, stride=1, padding=4)[:, 0].clamp(0, 1)


@torch.no_grad()
def oracle_outputs(flash, batch, seed, device, deep_block):
    lq, gt = batch["lq"][:1].to(device), batch["gt"][:1].to(device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(1, 16, 4, lq.shape[-2] // 8, lq.shape[-1] // 8, device=device, generator=gen,
                        dtype=flash.dtype)
    m = paste_mask(batch["face_mask"][0].to(device), lq.shape[2])[None, None]
    lq_paste = lq * (1 - m) + gt * m
    face = (batch["tok_cov"][0].to(device) > 0.05).flatten()
    outs = {}
    with autocast(device):
        c_lq, c_gt = flash.project(lq)[0], flash.project(gt)[0]

        def run(conds, dec_lq=lq):
            return flash.decode(flash.dit_chunk(noise, conds, False), dec_lq[:, :, :13], False)[0].float()

        outs["base"] = run([c_lq])
        c = c_lq.clone()
        c[:, face] = c_gt[:, face]
        outs["cond_face"] = run([c])
        deep = min(max(1, deep_block), flash.num_blocks - 1)
        extra = torch.zeros_like(c_lq)
        extra[:, face] = (c_gt - c_lq)[:, face]
        outs["cond_face_deep"] = run([c_lq] + [torch.zeros_like(c_lq)] * (deep - 1) + [extra])
        blocks = sorted({deep, min(2 * deep, flash.num_blocks - 1), flash.num_blocks - 1})
        multi = [c_lq] + [torch.zeros_like(c_lq)] * (flash.num_blocks - 1)
        for block in blocks:
            multi[block] = extra.clone()
        outs["cond_face_multi"] = run(multi)
        outs["cond_all"] = run([c_gt])
        outs["pix_face"] = run([flash.project(lq_paste)[0]], lq_paste)
        outs["dec_face"] = run([c_lq], lq_paste)
    return outs


def main(argv=None):
    args = parse(argv)
    rank, local_rank, world = dist_info()
    if world > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_everything(args.seed)
    name = args.run_name or time.strftime("oracle-%Y%m%d-%H%M%S")
    out = Path(args.out) / name
    log = RunLogger(Path(args.runlog_dir) / name, name, vars(args), enabled=rank == 0, extra_env=dict(world_size=world))
    try:
        if args.smoke_tiny:
            from facehint.testing import tiny_flashvsr

            flash = tiny_flashvsr(args.flash_root, device)
        else:
            flash = FlashVSRPlus(args.flash_root, device, training=True)
        evaluator = Evaluator(args.weights_root, device, use_lpips=not args.no_lpips)
        for note in evaluator.notes:
            log.event(note, "warn")
        jobs = []
        for size in [float(s) for s in args.face_px.split(",") if s.strip()]:
            ds = FaceHintClips(args.data_root, args.cache, args.split, train=False, crop_sizes=(args.crop_size,),
                               face_px=(size, size), seed=args.seed, max_items=args.items or None)
            jobs += [(ds, size, i) for i in range(len(ds))]
        log.set_status(phase="oracle", step=0, max_steps=len(jobs))
        rows, strips = [], []
        for k in range(rank, len(jobs), world):
            ds, size, i = jobs[k]
            sample = ds[i]
            meta = json.loads(sample["meta"])
            if meta["clip"] != ds.items[i]["clip"]:
                continue
            batch = collate([sample])
            outs = oracle_outputs(flash, batch, args.seed * 1_000_003 + k, device, args.deep_block)
            gt13, mask = batch["gt"][0, :, :13].to(device), batch["face_mask"][0, :13].to(device)
            row = dict(clip=meta["clip"], identity=meta["identity"], target_px=size,
                       face_px=round(float(meta["face_px"]), 1), bucket=bucket_of(meta["face_px"]))
            for cname, y in outs.items():
                metrics = evaluator(y, gt13, mask, batch["kps"][0], base=None if cname == "base" else outs["base"])
                row.update({f"{cname}/{m}": v for m, v in metrics.items()})
            rows.append(row)
            if rank == 0 and len(strips) < args.strips:
                picks = {c: outs[c] for c in ("base", "cond_face", "cond_face_deep", "cond_face_multi", "dec_face")}
                img, caption = strip(batch["lq"][0, :, :13], picks, gt13, mask, batch["gt"][0, :, 6])
                strips.append((f"oracle_{len(strips)}_{int(size)}px", img, caption.replace(" | 参考", " | GT(中间帧)")))
            if rank == 0:
                log.set_status(step=k + 1)
        if world > 1:
            parts = [None] * world
            dist.all_gather_object(parts, rows)
            rows = [r for part in parts for r in part]
        if rank == 0:
            if not rows:
                raise RuntimeError("no usable windows")
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "per_clip_oracle.csv", rows)
            summary = summarize(rows, CONDITIONS)
            save_json(out / "summary_oracle.json", dict(summary=summary, args=vars(args)))
            (out / "summary_oracle.md").write_text(
                markdown(summary, f"Oracle 注入位置研究（{args.split}，crop {args.crop_size}）", CONDITIONS, note=NOTE),
                encoding="utf-8")
            for gname, s in summary.items():
                log.log(0, "oracle", bucket=gname, **s)
            from PIL import Image

            (out / "strips").mkdir(exist_ok=True)
            for sname, img, caption in strips:
                Image.fromarray(img).save(out / "strips" / f"{sname}.jpg", quality=90)
                log.image(sname, img, caption)
            s = summary["all"]
            log.event("oracle PSNR-F: " + ", ".join(f"{c} {s.get(c + '/face_psnr', float('nan')):.2f}"
                                                    for c in CONDITIONS) + f"; 结果 {out}")
        log.finish("finished", note=f"结果在 {out}")
    except BaseException as error:
        log.exception(error)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
