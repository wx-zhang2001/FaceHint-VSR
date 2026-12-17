"""FaceHint-VSR inference: a low-resolution video (full scene, any number of people) -> x4 video.

  python infer.py --input lr.mp4 --output out.mp4 \
      --ref alice_1.jpg,alice_2.jpg --ref bob.jpg \
      --checkpoint ckpt/e2e/last.pt --flash-root /data/.../FlashVSR_Plus --weights-root /data/.../pretrain/TIGER

Each --ref is one identity (comma-separated photos of the same person). Faces are tracked
and routed to the best-matching identity by ArcFace track voting; unmatched faces and the rest
of the scene go through plain FlashVSR+ (bit-identical when nothing is matched).

--baseline        FlashVSR+ only (no checkpoint / face models needed)
--compare         also run the baseline and write <output>_compare.mp4 (FlashVSR+ | FaceHint)
--synthetic-lq P  treat --input as a high-quality video (e.g. the 768p dataset clips) and
                  degrade it first with RealBasicVSR preset P (light / medium / heavy)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from facehint.data.video_io import VideoWriter, iter_frames, video_info


def export_references(output_dir, references):
    """Copy every reference used by Ours into the experiment output directory."""
    records = []
    for item in references:
        source = Path(item).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"reference image not found: {source}")
        saved = Path(output_dir) / "references" / source.parent.name / source.name
        saved.parent.mkdir(parents=True, exist_ok=True)
        if source != saved.resolve():
            shutil.copy2(source, saved)
        records.append({"source": str(source), "saved": str(saved.resolve())})
    return records


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--input", required=True, help="video file")
    a("--output", required=True, help="output .mp4")
    a("--ref", action="append", default=[], help="photos of one identity, comma-separated (repeatable)")
    a("--checkpoint", default=None)
    a("--flash-root", required=True)
    a("--weights-root", default=None)
    a("--geometry", default=None, help="default: the checkpoint's training geometry")
    a("--baseline", action="store_true")
    a("--compare", action="store_true")
    a("--synthetic-lq", default=None, metavar="PRESET")
    a("--scale", type=int, default=4)
    a("--start", type=int, default=0)
    a("--max-frames", type=int, default=0)
    a("--strength", type=float, default=1.0, help="adapter residual scale (0 = FlashVSR+)")
    a("--id-thr", type=float, default=0.3, help="min ArcFace similarity to route a track to a reference")
    a("--id-margin", type=float, default=0.05, help="min gap between best and second-best identity")
    a("--decode-every", type=int, default=4)
    a("--seed", type=int, default=1)
    a("--device", default="cuda")
    a("--fps", type=float, default=0, help="output fps (default: input fps)")
    a("--png-dir", default=None, help="also save every output frame as PNG")
    a("--stats", default=None, help="stats JSON (default: <output>.json)")
    a("--smoke-tiny", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def lr_frames(args):
    """Low-resolution RGB frames (lazily for real LR input; degraded in one clip for --synthetic-lq)."""
    def clip():
        for i, frame in enumerate(iter_frames(args.input)):
            if i < args.start:
                continue
            if args.max_frames and i >= args.start + args.max_frames:
                break
            yield frame

    if not args.synthetic_lq:
        return clip()
    from facehint.data.degradation import RealBasicVSRDegradation

    hq = list(clip())
    if not hq:
        raise ValueError("no frames read")
    h, w = (hq[0].shape[0] // args.scale) * args.scale, (hq[0].shape[1] // args.scale) * args.scale
    deg = RealBasicVSRDegradation()
    lr, _ = deg(np.stack([f[:h, :w] for f in hq]), deg.preset(args.synthetic_lq))
    return iter(list(lr))


def main(argv=None):
    args = parse(argv)
    if not args.baseline and (args.checkpoint is None or not args.ref):
        raise SystemExit("need --checkpoint and at least one --ref (or use --baseline)")
    from facehint.pipeline import FaceHintVideoSR

    flash = None
    if args.smoke_tiny:
        from facehint.testing import tiny_flashvsr

        flash = tiny_flashvsr(args.flash_root, args.device, training=False)
    pipe = FaceHintVideoSR(args.flash_root, args.weights_root, None if args.baseline else args.checkpoint,
                           device=args.device, geometry=args.geometry, decode_every=args.decode_every,
                           seed=args.seed, id_threshold=args.id_thr, id_margin=args.id_margin,
                           strength=args.strength, flash=flash)
    identities = [] if args.baseline else [pipe.load_identity([p for p in r.split(",") if p.strip()])
                                           for r in args.ref]
    fps = args.fps or video_info(args.input)["fps"]
    output = Path(args.output)
    reference_exports = export_references(output.parent, [p for identity in identities for p in identity["paths"]])
    png_dir = Path(args.png_dir) if args.png_dir else None
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)

    base_frames = None
    stats = {}
    if args.compare and not args.baseline:
        base_frames, stats["baseline"] = pipe.run(lr_frames(args), [], scale=args.scale, keep_frames=True,
                                                  baseline=True)

    writer = VideoWriter(output, fps)
    compare = VideoWriter(output.with_name(output.stem + "_compare.mp4"), fps) if base_frames is not None else None
    count = [0]

    def write(rgb):
        writer.write(rgb)
        if compare is not None:
            compare.write(np.concatenate([base_frames[count[0]], rgb], 1))
        if png_dir:
            from PIL import Image

            Image.fromarray(rgb).save(png_dir / f"{count[0]:06d}.png")
        count[0] += 1

    start = time.time()
    try:
        _, stats["run"] = pipe.run(lr_frames(args), identities, scale=args.scale, writer=write,
                                   baseline=args.baseline)
    finally:
        writer.close()
        if compare is not None:
            compare.close()
    stats.update(input=args.input, output=str(output), checkpoint=None if args.baseline else args.checkpoint,
                 identities=[i["paths"] for i in identities], references=reference_exports, fps=fps,
                 wall_seconds=round(time.time() - start, 2), synthetic_lq=args.synthetic_lq, strength=args.strength)
    stats_path = Path(args.stats) if args.stats else output.with_suffix(".json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    run = stats["run"]
    print(f"写出 {output}（{run['frames']} 帧，{run['size'][1]}x{run['size'][0]}，{run['seconds']:.1f}s）；"
          f"人脸块 {run.get('chunks_with_faces', 0)}，平均门控 {run.get('gate_mean', float('nan')):.3f}；统计 {stats_path}")


if __name__ == "__main__":
    main()
