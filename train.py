"""Train the FaceHint adapter (FlashVSR+ stays frozen).

Stage 1 (--stage cond, DiT-free, fast): regress the condition-space residual
    C(GT) - C(LQ) on face tokens (wrong references -> 0). Warm start only.
Stage 2 (--stage e2e): differentiable first stream chunk of FlashVSR+
    (LQ projection -> adapter -> 30 DiT blocks -> one-step scheduler -> TCDecoder)
    with face L1 / LPIPS / ArcFace / high-frequency losses, a latent keep loss outside
    faces and a wrong-reference loss (output must stay the FlashVSR+ baseline).

  torchrun --nproc_per_node 4 train.py --stage e2e --data-root ... --cache ... \
      --flash-root .../FlashVSR_Plus --weights-root .../pretrain/TIGER --init runs/cond/last.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from facehint.adapter import AdapterConfig, FaceHintAdapter
from facehint.data.dataset import FaceHintClips, collate, worker_init
from facehint.data.manifest import snapshot_manifest
from facehint.flashvsr import FLASHVSR_REVISION, FlashVSRPlus
from facehint.losses import IdentityLoss, LPIPSLoss, charbonnier, face_boxes, frames, hf_loss, hf_energy_loss
from facehint.metrics import Evaluator
from facehint.evaluation import autocast, batch_queries, crop_outputs, strip
from facehint.packing import apply_adapter, placeholder_query
from facehint.runlog import RunLogger
from facehint.utils import dist_info, seed_everything


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--data-root", required=True)
    a("--cache", required=True)
    a("--flash-root", required=True)
    a("--weights-root", default=None, help="TIGER pretrain root (ArcFace for --w-id and metrics)")
    a("--out", default="checkpoints")
    a("--run-name", default=None)
    a("--runlog-dir", default="runlogs")
    a("--stage", choices=["cond", "e2e"], default="e2e")
    a("--init", default=None, help="adapter checkpoint to start from (e.g. stage-1 result)")
    a("--resume", default=None, help="checkpoint path or 'auto' (last.pt of this run)")
    a("--max-steps", type=int, default=20000)
    a("--max-hours", type=float, default=0)
    a("--lr", type=float, default=1e-4)
    a("--min-lr", type=float, default=1e-6)
    a("--warmup", type=int, default=500)
    a("--weight-decay", type=float, default=0.01)
    a("--clip-grad", type=float, default=1.0)
    a("--batch-size", type=int, default=1)
    a("--grad-accum", type=int, default=2)
    a("--workers", type=int, default=8)
    a("--live-data", action="store_true", help="train from atomic snapshots while prepare_data.py is still running")
    a("--data-refresh-every", type=int, default=100, help="optimizer steps between live train-manifest refreshes")
    a("--min-live-train", type=int, default=1024, help="minimum completed train windows required for --live-data")
    a("--seed", type=int, default=2026)
    a("--crop-sizes", default="384,512")
    a("--face-px", default="48,320", help="range of face widths (HR px) sampled for training crops")
    a("--neg-prob", type=float, default=0.15)
    a("--ref-same-deg-prob", type=float, default=0.5)
    a("--geo-jitter", type=float, default=0.02)
    a("--support-mode", default="both", choices=["both", "output", "input"])
    a("--geometry", default=None, choices=["ddfa", "affine5"], help="default: the cache's geometry (prepare_data.py)")
    # adapter
    a("--dim", type=int, default=512)
    a("--heads", type=int, default=8)
    a("--layers", type=int, default=2)
    a("--extra-blocks", default="", help="comma list of extra DiT blocks receiving a residual, e.g. 6,12")
    a("--no-rope", action="store_true")
    a("--no-geo-bias", action="store_true")
    a("--no-self-attn", action="store_true")
    a("--no-gate", action="store_true")
    a("--key-source", default="lq", choices=["lq", "hq"])
    a("--value-mode", default="residual", choices=["residual", "hq", "delta"])
    # losses
    a("--w-cond", type=float, default=1.0)
    a("--w-l1", type=float, default=1.0)
    a("--w-lpips", type=float, default=0.5)
    a("--w-id", type=float, default=0.2)
    a("--w-hf", type=float, default=0.5)
    a("--w-hf-energy", type=float, default=0.0, help="weight for symmetric log Laplacian-energy ratio loss")
    a("--w-keep", type=float, default=1.0)
    a("--w-neg", type=float, default=1.0)
    a("--decode-margin", type=int, default=8, help="latent pixels decoded around the face (0 = full crop)")
    # bookkeeping
    a("--log-every", type=int, default=20)
    a("--val-every", type=int, default=1000)
    a("--val-items", type=int, default=32)
    a("--save-every", type=int, default=1000)
    a("--keep-ckpts", type=int, default=3)
    a("--smoke-tiny", action="store_true", help=argparse.SUPPRESS)   # tiny random FlashVSR+ (CPU smoke test)
    return p.parse_args(argv)


def adapter_config(args) -> AdapterConfig:
    return AdapterConfig(dim=args.dim, heads=args.heads, layers=args.layers,
                         extra_blocks=tuple(int(b) for b in args.extra_blocks.split(",") if b.strip()),
                         use_rope=not args.no_rope, use_geo_bias=not args.no_geo_bias,
                         use_self_attn=not args.no_self_attn, use_gate=not args.no_gate,
                         key_source=args.key_source, value_mode=args.value_mode)


class Trainer:
    def __init__(self, args):
        self.args = args
        self.rank, self.local_rank, self.world = dist_info()
        if self.world > 1:
            dist.init_process_group("nccl")
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        seed_everything(args.seed + self.rank)
        self.name = args.run_name or time.strftime(f"{args.stage}-%Y%m%d-%H%M%S")
        self.ckpt_dir = Path(args.out) / self.name
        self.log = RunLogger(Path(args.runlog_dir) / self.name, self.name, vars(args), enabled=self.rank == 0,
                             extra_env=dict(world_size=self.world, flashvsr_revision=FLASHVSR_REVISION))
        self.stop_reason = None
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGUSR1, self._on_signal)

    def _on_signal(self, signum, frame):
        self.stop_reason = f"signal {signum}"

    # --------------------------------------------------------------- setup
    def setup(self):
        args, log = self.args, self.log
        log.set_status(phase="setup")
        meta_path = Path(args.cache) / "meta.json"
        cache_geo = json.loads(meta_path.read_text()).get("geometry") if meta_path.is_file() else None
        if args.geometry and cache_geo and args.geometry != cache_geo:
            raise ValueError(f"--geometry {args.geometry} but the cache was prepared with {cache_geo}")
        args.geometry = args.geometry or cache_geo or "ddfa"
        if args.smoke_tiny:
            from facehint.testing import tiny_flashvsr

            self.flash = tiny_flashvsr(args.flash_root, self.device)
            log.event("--smoke-tiny: 使用随机初始化的小 FlashVSR+（仅用于流程冒烟测试）", "warn")
        else:
            self.flash = FlashVSRPlus(args.flash_root, self.device, training=True)
        log.event(f"FlashVSR+ 已加载: DiT {self.flash.num_blocks} 块, dim {self.flash.cond_dim}, "
                  f"attn={self.flash.config.attn_kernel}")
        cfg = adapter_config(args)
        cfg.cond_dim = self.flash.cond_dim
        self.model = FaceHintAdapter(cfg).to(self.device)
        if args.init:
            state = torch.load(args.init, map_location="cpu", weights_only=False)
            missing, unexpected = self.model.load_state_dict(state["adapter"], strict=False)
            log.event(f"从 {args.init} 初始化 (missing={len(missing)}, unexpected={len(unexpected)})")
        log.event(f"适配器参数量 {self.model.num_parameters() / 1e6:.2f}M; 配置 {cfg.to_dict()}")
        decay = [p for n, p in self.model.named_parameters() if p.ndim >= 2]
        no_decay = [p for n, p in self.model.named_parameters() if p.ndim < 2]
        self.opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.weight_decay),
                                      dict(params=no_decay, weight_decay=0.0)], lr=args.lr, betas=(0.9, 0.99))
        self.step = 0
        resume = args.resume
        if resume == "auto":
            resume = self.ckpt_dir / "last.pt"
            resume = resume if resume.is_file() else None
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state["adapter"])
            self.opt.load_state_dict(state["optimizer"])
            self.step = int(state["step"])
            log.event(f"从 {resume} 恢复")
            log.rewind(self.step)
        self.ddp = (torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.local_rank])
                    if self.world > 1 else self.model)
        crops = tuple(int(s) for s in args.crop_sizes.split(","))
        if args.batch_size > 1 and len(crops) > 1:
            crops = crops[-1:]
            log.event(f"batch>1 需要单一裁剪尺寸, 使用 {crops[0]}", "warn")
        face_px = tuple(float(v) for v in args.face_px.split(","))
        self.train_dataset_kwargs = dict(
            crop_sizes=crops, face_px=face_px,
            neg_prob=args.neg_prob if args.stage == "e2e" or args.w_neg else 0,
            ref_same_deg_prob=args.ref_same_deg_prob, geo_jitter=args.geo_jitter,
            support_mode=args.support_mode, seed=args.seed)
        self.train_manifest = None
        val_manifest = None
        if args.live_data:
            self.train_manifest, train_count = self._live_manifest("train")
            val_manifest, val_count = self._live_manifest("val")
            if train_count < args.min_live_train:
                raise ValueError(f"live train snapshot has {train_count} windows; need {args.min_live_train}")
            if val_count < args.val_items:
                raise ValueError(f"live val snapshot has {val_count} windows; need {args.val_items}")
            log.event(f"实时数据启动快照: train={train_count}, val={val_count}")
        self.train_set = FaceHintClips(args.data_root, args.cache, "train", train=True,
                                       manifest_path=self.train_manifest, **self.train_dataset_kwargs)
        self.val_set = FaceHintClips(args.data_root, args.cache, "val", train=False, crop_sizes=(crops[-1],),
                                     face_px=face_px, support_mode=args.support_mode, seed=0,
                                     max_items=args.val_items, with_negative=True, manifest_path=val_manifest)
        self._make_loader()
        self.lpips = self.idloss = None
        if args.stage == "e2e" and args.w_lpips > 0:
            try:
                self.lpips = LPIPSLoss().to(self.device)
            except Exception as error:
                log.event(f"LPIPS 不可用, --w-lpips 置 0: {error}", "warn")
        if args.stage == "e2e" and args.w_id > 0:
            try:
                self.idloss = IdentityLoss(args.weights_root).to(self.device)
            except Exception as error:
                log.event(f"ArcFace 损失不可用, --w-id 置 0: {error}", "warn")
        self.evaluator = Evaluator(args.weights_root, self.device)
        for note in self.evaluator.notes:
            log.event(note, "warn")
        log.event(f"训练窗口 {len(self.train_set)}, 验证窗口 {len(self.val_set)}, world {self.world}")

    def _live_manifest(self, split):
        """Return one identical immutable snapshot on every DDP rank."""
        result = [None]
        if self.rank == 0:
            try:
                path, count = snapshot_manifest(self.args.cache, split)
                result[0] = dict(path=str(path), count=count)
            except Exception as error:
                result[0] = dict(error=f"{type(error).__name__}: {error}")
        if self.world > 1:
            dist.broadcast_object_list(result, src=0)
        if result[0].get("error"):
            raise RuntimeError(f"live {split} snapshot failed: {result[0]['error']}")
        return Path(result[0]["path"]), int(result[0]["count"])

    def _make_loader(self):
        args = self.args
        self.sampler = (torch.utils.data.DistributedSampler(self.train_set, self.world, self.rank, shuffle=True,
                                                           seed=args.seed) if self.world > 1 else None)
        self.loader = torch.utils.data.DataLoader(
            self.train_set, batch_size=args.batch_size, sampler=self.sampler, shuffle=self.sampler is None,
            num_workers=args.workers, collate_fn=collate, worker_init_fn=worker_init,
            pin_memory=self.device.type == "cuda", drop_last=True,
            persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None)

    def _refresh_live_data(self):
        path, count = self._live_manifest("train")
        if path == self.train_manifest:
            return None
        self.train_manifest = path
        self.train_set = FaceHintClips(self.args.data_root, self.args.cache, "train", train=True,
                                       manifest_path=path, **self.train_dataset_kwargs)
        return count

    # ------------------------------------------------------------ pieces
    def lr_at(self, step):
        a = self.args
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        t = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))

    def autocast(self):
        return autocast(self.device)

    @staticmethod
    def region(tok_cov, margin):
        """Latent-space box around the face (union over the 4 latents) for cropped decoding."""
        b, t, ht, wt = tok_cov.shape
        if margin <= 0:
            return 0, ht * 2, 0, wt * 2
        m = (tok_cov > 0.02).any(1).any(0)
        ys, xs = torch.nonzero(m, as_tuple=True)
        y0, y1 = max(0, int(ys.min()) * 2 - margin), min(ht * 2, (int(ys.max()) + 1) * 2 + margin)
        x0, x1 = max(0, int(xs.min()) * 2 - margin), min(wt * 2, (int(xs.max()) + 1) * 2 + margin)
        return y0, y1, x0, x1

    @staticmethod
    def outside_mask(tok_cov):
        """[B,1,1,h,w] latent mask of tokens away from the face (dilated by one token)."""
        m = (tok_cov > 0.02).any(1).float()[:, None]
        m = F.max_pool2d(m, 3, stride=1, padding=1)
        return (1 - F.interpolate(m, scale_factor=2, mode="nearest"))[:, :, None]

    def forward(self, batch, train=True):
        args, dev = self.args, self.device
        lq, gt = batch["lq"].to(dev, non_blocking=True), batch["gt"].to(dev, non_blocking=True)
        neg = batch["neg"].to(dev)
        stats = {}
        with torch.no_grad(), self.autocast():
            conds = self.flash.project(lq)
        queries = batch_queries(self.flash, batch, "ref", dev)
        with self.autocast():
            new, out = apply_adapter(self.ddp, conds, queries)
        if out is None:   # keep DDP ranks in lockstep instead of raising on one rank
            with self.autocast():
                _, out = apply_adapter(self.ddp, conds, [placeholder_query(conds[0])])
            touched = out["delta"].float().sum() + sum(e.float().sum() for e in out["extras"])
            return 0.0 * (touched + sum(p.sum() for p in self.model.parameters())), {"empty_batch": 1.0}
        mask_q = out["batch"]["q_mask"]
        inst_neg = torch.tensor([bool(neg[q.sample]) for q in queries], device=dev)
        gate = out["gate"].float()
        gate_d = gate.detach()
        if (~inst_neg).any():
            stats["gate_pos"] = float(gate_d[~inst_neg][mask_q[~inst_neg]].mean())
        if inst_neg.any():
            stats["gate_neg"] = float(gate_d[inst_neg][mask_q[inst_neg]].mean())
        q_rms = out["batch"]["q_tok"].float().pow(2).mean(-1).sqrt()
        d_rms = out["delta"].detach().float().pow(2).mean(-1).sqrt()
        stats["delta_ratio"] = float((d_rms[mask_q] / q_rms[mask_q].clamp_min(1e-6)).mean())
        losses = {}
        if args.stage == "cond":
            with torch.no_grad(), self.autocast():
                target_full = self.flash.project(gt)[0]
            target = torch.zeros_like(out["delta"], dtype=torch.float32)
            for j, q in enumerate(queries):
                n = q.token_index.numel()
                idx = q.token_index.to(dev)
                if not bool(neg[q.sample]):
                    target[j, :n] = (target_full[q.sample, idx] - conds[0][q.sample, idx]).float()
            scale = target[~inst_neg].pow(2).mean().clamp_min(1e-6) if (~inst_neg).any() else 1.0
            w = out["batch"]["q_geo"][..., 0].clamp(0, 1) * mask_q
            err = (out["delta"].float() - target).pow(2).mean(-1)
            losses["cond"] = args.w_cond * (err * w).sum() / w.sum().clamp_min(1) / scale
        else:
            noise = torch.randn(lq.shape[0], 16, 4, lq.shape[-2] // 8, lq.shape[-1] // 8, device=dev,
                                dtype=self.flash.dtype)
            with self.autocast():
                z = self.flash.dit_chunk(noise, new, use_checkpoint=True)
            with torch.no_grad(), self.autocast():
                z0 = self.flash.dit_chunk(noise, conds, use_checkpoint=False)
            diff = (z.float() - z0.float()).square()
            outside = self.outside_mask(batch["tok_cov"].to(dev))
            losses["keep"] = args.w_keep * (diff * outside).sum() / (outside.sum() * 16 * 4).clamp_min(1)
            if neg.any():
                losses["neg"] = args.w_neg * (diff[neg].mean() + gate[inst_neg][mask_q[inst_neg]].mean())
            pos = ~neg
            if pos.any():
                y0, y1, x0, x1 = self.region(batch["tok_cov"][pos.cpu()], args.decode_margin)
                with self.autocast():
                    y = self.flash.decode(z[pos][..., y0:y1, x0:x1], lq[pos][:, :, :13, 8 * y0:8 * y1, 8 * x0:8 * x1],
                                          use_checkpoint=True)
                g = gt[pos][:, :, :13, 8 * y0:8 * y1, 8 * x0:8 * x1]
                m = batch["face_mask"][pos.cpu()][:, :13, 8 * y0:8 * y1, 8 * x0:8 * x1].to(dev)
                yf, gf = frames(y.float()), frames(g)
                mf = m.reshape(-1, 1, *m.shape[-2:])
                losses["l1"] = args.w_l1 * charbonnier(yf, gf, mf)
                losses["hf"] = args.w_hf * hf_loss(yf, gf, mf)
                if args.w_hf_energy > 0:
                    losses["hf_energy"] = args.w_hf_energy * hf_energy_loss(yf, gf, mf)
                pick = torch.arange(0, yf.shape[0], 4, device=dev)
                if self.lpips is not None:
                    boxes = face_boxes(mf[pick])
                    losses["lpips"] = args.w_lpips * self.lpips(yf[pick], gf[pick], boxes)
                if self.idloss is not None:
                    kps = batch["kps"][pos.cpu()].reshape(-1, 5, 2).clone()
                    kps[..., 0] -= 8 * x0
                    kps[..., 1] -= 8 * y0
                    losses["id"] = args.w_id * self.idloss(yf, gf, kps)
        loss = sum(losses.values())
        loss = loss + 0.0 * sum(p.sum() for p in self.model.parameters())   # every rank touches all params
        stats.update({k: float(v.detach()) for k, v in losses.items()})
        return loss, stats

    # ------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self):
        args, dev, flash = self.args, self.device, self.flash
        self.model.eval()
        rows, images = [], []
        for i in range(self.rank, len(self.val_set), self.world):
            batch = collate([self.val_set[i]])
            outs, gates = crop_outputs(flash, self.model, batch, 1000 + i, dev)
            gt13, mask = batch["gt"][0, :, :13].to(dev), batch["face_mask"][0, :13].to(dev)
            row = {f"{k}/gate": v for k, v in gates.items()}
            for name, y in outs.items():
                metrics = self.evaluator(y, gt13, mask, batch["kps"][0], base=None if name == "base" else outs["base"])
                row.update({f"{name}/{k}": v for k, v in metrics.items()})
            rows.append(row)
            if self.rank == 0 and len(images) < 3:
                images.append(strip(batch["lq"][0, :, :13], outs, gt13, mask, batch["ref"][0]["hq"]))
        if self.world > 1:
            gathered = [None] * self.world
            dist.all_gather_object(gathered, rows)
            rows = [r for part in gathered for r in part]
        self.model.train()
        if self.rank == 0 and rows:
            keys = sorted({k for r in rows for k in r})
            mean = {k: nanmean([r.get(k, np.nan) for r in rows]) for k in keys}
            self.log.log(self.step, "val", items=len(rows), **mean)
            for j, (img, caption) in enumerate(images):
                self.log.image(f"val_{j}", img, caption, self.step)
            return mean
        return None

    # ------------------------------------------------------------ checkpoints
    def save(self, tag=None):
        if self.rank != 0:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        state = dict(adapter=self.model.state_dict(), adapter_config=self.model.cfg.to_dict(),
                     optimizer=self.opt.state_dict(), step=self.step, train_args=vars(self.args),
                     flashvsr_revision=FLASHVSR_REVISION)
        path = self.ckpt_dir / f"step_{self.step:07d}.pt"
        torch.save(state, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
        last = self.ckpt_dir / "last.pt"
        torch.save(state, last.with_suffix(".tmp"))
        os.replace(last.with_suffix(".tmp"), last)
        old = sorted(self.ckpt_dir.glob("step_*.pt"))[:-self.args.keep_ckpts]
        for p in old:
            p.unlink(missing_ok=True)
        self.log.event(f"已保存 {path.name}{' (' + tag + ')' if tag else ''}")

    # ------------------------------------------------------------ loop
    def train(self):
        args, log = self.args, self.log
        self.setup()
        log.set_status(phase="train", max_steps=args.max_steps, step=self.step)
        self.model.train()
        epoch = self.step // max(1, len(self.loader))
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)
        it = iter(self.loader)
        start = time.time()
        acc = {}
        n_acc = 0
        while self.step < args.max_steps:
            t0 = time.time()
            wait = 0.0
            for g in self.opt.param_groups:
                g["lr"] = self.lr_at(self.step)
            step_stats = {}
            for micro in range(args.grad_accum):
                tw = time.time()
                try:
                    batch = next(it)
                except StopIteration:
                    epoch += 1
                    if self.sampler is not None:
                        self.sampler.set_epoch(epoch)
                    it = iter(self.loader)
                    batch = next(it)
                wait += time.time() - tw
                sync = micro == args.grad_accum - 1 or self.world == 1
                ctx = self.ddp.no_sync() if not sync else _null()
                with ctx:
                    loss, stats = self.forward(batch)
                    (loss / args.grad_accum).backward()
                for k, v in stats.items():
                    step_stats.setdefault(k, []).append(v)
                step_stats.setdefault("loss", []).append(float(loss.detach()))
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.clip_grad)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            dt = time.time() - t0
            row = {k: float(np.mean(v)) for k, v in step_stats.items()}
            row.update(grad_norm=float(grad_norm), lr=self.opt.param_groups[0]["lr"], step_s=dt,
                       data_wait=wait / max(dt, 1e-6), train_windows=len(self.train_set))
            if self.device.type == "cuda":
                row["mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            for k, v in row.items():
                acc.setdefault(k, []).append(v)
            n_acc += 1
            if not math.isfinite(row["loss"]):
                log.event(f"step {self.step}: loss 非有限值 {row['loss']}", "error")
            if self.step % args.log_every == 0 or self.step == 1:
                means = {k: nanmean(v) for k, v in acc.items()}
                means = self.reduce(means)
                means["samples_per_s"] = self.world * args.batch_size * args.grad_accum / max(means["step_s"], 1e-6)
                log.log(self.step, "train", **means)
                if self.rank == 0:
                    print(f"step {self.step} " + " ".join(f"{k}={v:.4g}" for k, v in means.items()), flush=True)
                acc, n_acc = {}, 0
            if self.step % args.val_every == 0 or self.step == args.max_steps:
                log.set_status(phase="val")
                self.validate()
                log.set_status(phase="train")
            if self.step % args.save_every == 0:
                self.save()
            if (args.live_data and args.data_refresh_every > 0 and self.step < args.max_steps
                    and self.step % args.data_refresh_every == 0):
                count = self._refresh_live_data()
                if count is not None:
                    del it
                    old_loader = self.loader
                    old_iterator = getattr(old_loader, "_iterator", None)
                    if old_iterator is not None:
                        old_iterator._shutdown_workers()
                        old_loader._iterator = None
                    self._make_loader()
                    epoch += 1
                    if self.sampler is not None:
                        self.sampler.set_epoch(epoch)
                    it = iter(self.loader)
                    log.event(f"实时训练数据已刷新: step={self.step}, train={count}, manifest={self.train_manifest.name}")
            hours = (time.time() - start) / 3600
            stop = self.stop_reason or (f"max-hours {args.max_hours}" if args.max_hours and hours > args.max_hours
                                        else None)
            if self.world > 1:
                requests = [None] * self.world
                dist.all_gather_object(requests, stop)
                remote = next((reason for reason in requests if reason), None)
                stop = stop or (f"另一进程请求停止: {remote}" if remote else None)
            if stop:
                log.event(f"提前停止: {stop}", "warn")
                self.save("stop")
                log.finish("interrupted", note=f"在 step {self.step} 停止: {stop}；可用 --resume auto 继续")
                return
        self.save("final")
        log.finish("finished", note=f"完成 {self.step} 步")

    def reduce(self, means):
        if self.world == 1:
            return means
        keys = sorted(means)
        gathered = [None] * self.world
        dist.all_gather_object(gathered, means)
        return {k: nanmean([g.get(k, np.nan) for g in gathered]) for k in
                sorted({k for g in gathered for k in g})}


def nanmean(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[~np.isnan(values)]
    return float(finite.mean()) if finite.size else float("nan")


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def main():
    args = parse()
    trainer = Trainer(args)
    try:
        trainer.train()
    except BaseException as error:
        trainer.log.exception(error)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
