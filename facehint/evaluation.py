"""Crop-level evaluation shared by train.py (validation) and test.py.

All conditions of one clip use the same LQ, the same noise and the same frozen
FlashVSR+, so differences come only from the adapter / the reference:
  base   FlashVSR+ alone
  ours   FaceHint with the correct reference
  wrong  FaceHint with another identity's reference (should stay close to base)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .packing import apply_adapter, make_bank, queries_from_grid
from .utils import to_uint8

LABELS = {"base": "FlashVSR+", "ours": "FaceHint", "wrong": "错误参考"}


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")


def batch_queries(flash, batch, prefix="ref", device="cuda"):
    """One FaceQuery per sample from the collated token grids and that sample's reference."""
    out = []
    for b, ref in enumerate(batch[prefix]):
        with torch.no_grad(), autocast(device):
            bank = make_bank(flash.encode_still, ref["hq"].to(device), ref["lq"].to(device), ref["xyz"].to(device),
                             ref["geo"].to(device), ref["cov"].to(device))
        if bank is None:
            continue
        q = queries_from_grid(b, batch["tok_xyz"][b].to(device), batch["tok_geo"][b].to(device),
                              batch["tok_cov"][b].to(device), bank)
        if q is not None:
            out.append(q)
    return out


@torch.no_grad()
def crop_outputs(flash, model, batch, seed, device, names=("base", "ours", "wrong"), strength=1.0):
    """-> ({name: video [3,13,H,W] in [-1,1]}, {name: mean gate}) for the first sample of the batch."""
    lq = batch["lq"][:1].to(device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(1, 16, 4, lq.shape[-2] // 8, lq.shape[-1] // 8, device=device, generator=gen,
                        dtype=flash.dtype)
    lq13 = lq[:, :, :13]
    outs, gates = {}, {}
    with autocast(device):
        conds = flash.project(lq)
        for name in names:
            if name == "base":
                new = conds
            else:
                prefix = "ref" if name == "ours" else name
                queries = batch_queries(flash, batch, prefix, device) if prefix in batch else []
                new, info = apply_adapter(model, conds, queries, strength)
                if info is not None:
                    gates[name] = float(info["gate"][info["batch"]["q_mask"]].float().mean())
            outs[name] = flash.decode(flash.dit_chunk(noise, new, False), lq13, False)[0].float()
    return outs, gates


def strip(lq, outs, gt, mask, ref, size=256):
    """LQ | each output | GT | reference, cropped around the face at the middle output frame."""
    t = lq.shape[1] // 2
    ys, xs = torch.nonzero(mask[t] > 0.5, as_tuple=True)
    if ys.numel() == 0:
        ys, xs = torch.tensor([0, lq.shape[-2] - 1]), torch.tensor([0, lq.shape[-1] - 1])
    cy, cx = (ys.min() + ys.max()).item() / 2, (xs.min() + xs.max()).item() / 2
    s = max(int((ys.max() - ys.min()).item() * 1.6), 64)
    y0, x0 = int(max(0, cy - s / 2)), int(max(0, cx - s / 2))

    def tile(v):
        crop = v[:, t, y0:y0 + s, x0:x0 + s].float().cpu()[None]
        return to_uint8(F.interpolate(crop, size=(size, size), mode="bicubic", align_corners=False)[0])

    ref_tile = to_uint8(F.interpolate(ref.float().cpu()[None], size=(size, size), mode="bicubic",
                                      align_corners=False)[0])
    tiles = [tile(lq)] + [tile(v) for v in outs.values()] + [tile(gt), ref_tile]
    caption = " | ".join(["LQ"] + [LABELS.get(k, k) for k in outs] + ["GT", "参考"])
    return np.concatenate(tiles, 1), caption
