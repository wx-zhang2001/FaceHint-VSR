"""Server environment check. Results go to stdout and runlogs/<run>/RUNLOG.md (pushable to GitHub).

  python tools/check_env.py --flash-root $FLASH_ROOT --weights-root /data/jingrui.song/ZWX/pretrain/TIGER \
      --data-root /data/jingrui.song/ZWX/dataset --csv /data/jingrui.song/ZWX/dataset/face_ref_pairs_100k.csv --load

--load additionally runs the real FlashVSR+ on GPU 0 and measures
  (a) differentiable replica (training path) vs official stream code, same kernels
  (b) training kernels (sdpa) vs inference kernels (official runner) on a real clip
so that training and inference provably see the same model.
"""
from __future__ import annotations

import argparse
import importlib
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facehint.runlog import RunLogger   # noqa: E402

PACKAGES = [("torch", True), ("numpy", True), ("cv2", True), ("scipy", True), ("PIL", True), ("einops", True),
            ("safetensors", True), ("onnxruntime", True), ("onnx", False), ("onnx2torch", False), ("lpips", False),
            ("av", False), ("imageio", True), ("imageio_ffmpeg", True), ("nvdiffrast.torch", False), ("tqdm", False)]


class Checker:
    def __init__(self, log):
        self.log, self.failed, self.warned = log, [], []

    def ok(self, msg):
        print(f"  [OK]   {msg}", flush=True)
        self.log.event(f"OK {msg}")

    def warn(self, msg):
        print(f"  [WARN] {msg}", flush=True)
        self.warned.append(msg)
        self.log.event(msg, "warn", echo=False)

    def fail(self, msg):
        print(f"  [FAIL] {msg}", flush=True)
        self.failed.append(msg)
        self.log.event(msg, "error", echo=False)

    def section(self, title):
        print(f"\n== {title}", flush=True)


def check_packages(c):
    c.section("Python 包")
    c.ok(f"python {sys.version.split()[0]}")
    for name, required in PACKAGES:
        try:
            mod = importlib.import_module(name)
            c.ok(f"{name} {getattr(mod, '__version__', '')}")
        except Exception as error:
            (c.fail if required else c.warn)(f"{name} 不可用: {error}"
                                             + ("" if required else "（可选；缺失时对应损失/指标会自动关闭）"))
    try:
        import numpy as np

        if int(np.__version__.split(".")[0]) < 2:
            c.fail(f"numpy {np.__version__} < 2（FlashVSR+ 需要 numpy>=2；本仓库不依赖 insightface 包）")
    except ImportError:
        pass
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            c.ok(f"onnxruntime providers {providers}")
        else:
            c.warn(f"onnxruntime 没有 CUDAExecutionProvider（{providers}）：数据准备/推理时人脸检测会走 CPU，较慢。"
                   "安装 onnxruntime-gpu")
    except ImportError:
        pass


def check_gpus(c):
    c.section("GPU")
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        c.fail("torch.cuda 不可用")
        return
    c.ok(f"torch {torch.__version__} CUDA {torch.version.cuda}, {torch.cuda.device_count()} 张卡")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        c.ok(f"cuda:{i} {p.name} {p.total_memory / 2**30:.0f} GB, bf16={torch.cuda.is_bf16_supported()}")


def check_flash(c, root):
    c.section("FlashVSR+")
    from facehint.flashvsr import FLASHVSR_REVISION, import_flashvsr

    try:
        root, inference = import_flashvsr(root)
    except Exception as error:
        c.fail(f"无法导入 FlashVSR_Plus ({root}): {error}")
        return False
    c.ok(f"FlashVSR_Plus 位于 {root}")
    try:
        proc = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        rev = proc.stdout.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        rev = ""
    if not rev:
        c.warn(f"无法读取 FlashVSR_Plus 的 git revision（非 git 目录？）；本仓库验证版本 {FLASHVSR_REVISION[:10]}，"
               "以 --load 的一致性检查为准")
    elif rev != FLASHVSR_REVISION:
        c.warn(f"FlashVSR_Plus revision {rev[:10]} ≠ 本仓库验证过的 {FLASHVSR_REVISION[:10]}；"
               "若 --load 的一致性检查通过即可继续")
    else:
        c.ok(f"revision {rev[:10]}（与验证版本一致）")
    paths = inference.model_paths_for_mode(root, "turbo")
    good = True
    for field in ("dit", "lq_projection", "context", "tiny_decoder"):
        p = Path(getattr(paths, field))
        if p.is_file():
            c.ok(f"{field}: {p} ({p.stat().st_size / 2**20:.0f} MB)")
        else:
            c.fail(f"缺少 FlashVSR+ 权重 {field}: {p}")
            good = False
    return good


def check_weights(c, root):
    c.section("人脸权重 (TIGER pretrain)")
    root = Path(root)
    files = {"insightface_models/models/buffalo_l/det_10g.onnx": True,
             "insightface_models/models/buffalo_l/w600k_r50.onnx": True,
             "DDFAV3/net_recon.pth": False, "DDFAV3/similarity_Lm3D_all.mat": False, "DDFAV3/face_model.npy": False}
    for rel, required in files.items():
        p = root / rel
        if p.is_file():
            c.ok(f"{rel} ({p.stat().st_size / 2**20:.1f} MB)")
        else:
            (c.fail if required else c.warn)(f"缺少 {p}" + ("" if required else "（缺失时只能用 --geometry affine5）"))


def check_data(c, data_root, csv_path, rows=20):
    c.section("数据")
    from facehint.data.manifest import read_pairs
    from facehint.data.video_io import video_info

    if not Path(csv_path).is_file():
        c.fail(f"CSV 不存在 {csv_path}")
        return None
    pairs = read_pairs(data_root, csv_path)
    c.ok(f"CSV {len(pairs)} 行, 身份 {len({p['identity'] for p in pairs})} 个；"
         f"split: " + ", ".join(f"{s}={sum(p['split'] == s for p in pairs)}" for s in ("train", "val", "test")))
    missing, sizes = 0, {}
    for p in pairs[:rows]:
        if not Path(p["video_path"]).is_file() or not all(Path(r).is_file() for r in p["refs"]):
            missing += 1
            continue
        info = video_info(p["video_path"])
        sizes[f"{info['width']}x{info['height']}@{info['fps']:.0f}fps"] = sizes.get(
            f"{info['width']}x{info['height']}@{info['fps']:.0f}fps", 0) + 1
    (c.warn if missing else c.ok)(f"抽查前 {rows} 行：缺文件 {missing} 行；视频规格 {sizes}")
    return next((p for p in pairs if Path(p["video_path"]).is_file()), None)


def psnr(a, b):
    mse = float(((a.float() - b.float()) / 2).square().mean())
    return 10 * math.log10(1 / max(mse, 1e-12))


def check_load(c, flash_root, sample, size=512):
    """Real-weights consistency checks on cuda:0."""
    import numpy as np
    import torch

    from facehint.data.degradation import RealBasicVSRDegradation
    from facehint.data.video_io import read_frames
    from facehint.flashvsr import FlashVSRPlus

    c.section("FlashVSR+ 实载一致性（cuda:0）")
    dev = torch.device("cuda:0")
    if sample is not None:
        frames = read_frames(sample["video_path"], 0, 17)
        h, w = frames[0].shape[:2]
        y0, x0 = max(0, (h - size) // 2), max(0, (w - size) // 2)
        gt = np.stack([f[y0:y0 + size, x0:x0 + size] for f in frames])
    else:
        gt = (np.random.default_rng(0).random((17, size, size, 3)) * 255).astype(np.uint8)
    deg = RealBasicVSRDegradation()
    lr, _ = deg(gt, deg.preset("medium"))
    lq = torch.from_numpy(deg.upsample(lr, (size, size))).permute(3, 0, 1, 2)[None].float().div(127.5).sub(1)

    t0 = time.time()
    train = FlashVSRPlus(flash_root, dev, training=True)
    c.ok(f"训练配置加载 {time.time() - t0:.0f}s；attn={train.config.attn_kernel}, dtype={train.dtype}, "
         f"DiT {train.num_blocks} 块 dim {train.cond_dim}")
    from inference.preprocessing import TemporalVideoStream
    from inference.streaming.state import StreamState

    with torch.no_grad():
        conds = train.project(lq.to(dev))
        g = torch.Generator(device=dev).manual_seed(0)
        noise = torch.randn(1, 16, 4, size // 8, size // 8, device=dev, generator=g, dtype=train.dtype)
        torch.cuda.synchronize()
        t0 = time.time()
        z = train.dit_chunk(noise, conds, use_checkpoint=False)
        torch.cuda.synchronize()
        t_dit = time.time() - t0
        state = StreamState(attention_topk=train.topk(size, size), attention_cache_blocks=int(train.config.sparse_kv_ratio),
                            attention_block_size=train.config.block_size)
        ctx = train.bundle.context
        ctx = (ctx[None] if ctx.ndim == 2 else ctx).to(dev, train.dtype)
        pred = train.dit.forward_stream(noise, train.timestep.expand(1), ctx, layer_conditions=conds, state=state)
        z_ref = train.scheduler.step(pred, train.timestep, noise)
        d = float((z - z_ref).abs().max())
        (c.ok if d < 5e-2 else c.fail)(f"(a) 可微复刻 vs 官方 forward_stream：latent 最大差 {d:.2e}（DiT 块 {t_dit:.2f}s）")
        y_train = train.decode(z, lq[:, :, :13].to(dev), use_checkpoint=False)

    # training-time memory/speed of one differentiable step at this crop
    torch.cuda.reset_peak_memory_stats(dev)
    delta = torch.zeros_like(conds[0], requires_grad=True)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zz = train.dit_chunk(noise, [conds[0] + delta], use_checkpoint=True)
        yy = train.decode(zz, lq[:, :, :13].to(dev), use_checkpoint=True)
    yy.float().square().mean().backward()
    torch.cuda.synchronize()
    c.ok(f"可微前后向（crop {size}，checkpointing）：{time.time() - t0:.2f}s，峰值显存 "
         f"{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB；梯度范数 {float(delta.grad.norm()):.3e}")
    del train, zz, yy, delta
    torch.cuda.empty_cache()

    infer = FlashVSRPlus(flash_root, dev, training=False)
    c.ok(f"推理配置 attn={infer.config.attn_kernel}")
    captured = {}
    original_noise = infer.runner._stream_noise_chunk

    def fixed_noise(*args, **kwargs):
        captured.setdefault("n", 0)
        captured["n"] += 1
        return noise.clone() if captured["n"] == 1 else original_noise(*args, **kwargs)

    infer.runner._stream_noise_chunk = fixed_noise
    chunks = []

    class Collect:
        def append(self, chunk):
            chunks.append(chunk.float().cpu())

    clip = [lq[:, :, i:i + 1] for i in range(17)]
    t0 = time.time()
    with torch.inference_mode():
        infer.runner.run(TemporalVideoStream(iter(clip), 4, 4), None, segment_writer=Collect())
    torch.cuda.synchronize()
    del infer.runner._stream_noise_chunk
    y_inf = torch.cat(chunks, 2)[0, :, :13]
    p = psnr(y_inf, y_train[0].float().cpu())
    (c.ok if p > 35 else c.warn if p > 28 else c.fail)(
        f"(b) 训练核(sdpa) vs 推理核(官方 runner) 前 13 帧 PSNR {p:.1f} dB（17 帧推理 {time.time() - t0:.1f}s）"
        + ("" if p > 35 else "：训练/推理数值不一致，建议推理时也加 hardware_profile=generic 再比较"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flash-root", required=True)
    p.add_argument("--weights-root", required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--csv", default=None)
    p.add_argument("--load", action="store_true")
    p.add_argument("--runlog-dir", default=str(ROOT / "runlogs"))
    p.add_argument("--run-name", default=None)
    args = p.parse_args()
    name = args.run_name or time.strftime("env-%Y%m%d-%H%M%S")
    log = RunLogger(Path(args.runlog_dir) / name, name, vars(args), gpu_interval=0)
    c = Checker(log)
    log.set_status(phase="check")
    try:
        check_packages(c)
        check_gpus(c)
        flash_ok = check_flash(c, args.flash_root)
        check_weights(c, args.weights_root)
        sample = None
        if args.data_root and args.csv:
            sample = check_data(c, args.data_root, args.csv)
        if args.load and flash_ok:
            check_load(c, args.flash_root, sample)
    except Exception as error:
        c.fail(f"检查过程异常: {type(error).__name__}: {error}")
        log.exception(error)
        raise
    summary = f"{len(c.failed)} 项失败, {len(c.warned)} 项警告"
    print(f"\n{summary}；详情见 {Path(args.runlog_dir) / name / 'RUNLOG.md'}")
    log.finish("failed" if c.failed else "finished", note=summary + ("：" + "; ".join(c.failed[:3]) if c.failed else ""))
    sys.exit(1 if c.failed else 0)


if __name__ == "__main__":
    main()
