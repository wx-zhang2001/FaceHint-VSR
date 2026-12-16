"""Evaluation metrics. Videos are [3,T,H,W] tensors in [-1,1]; masks [T,H,W] in [0,1].

psnr                   : whole frame
face_psnr / face_lpips : fidelity inside the face (soft mask / face box)
id_gt                  : ArcFace cosine(output face, GT face)
hf_ratio               : Laplacian energy (output / GT) inside the face. < 1 = airbrushed.
bg_delta               : mean |output - baseline| outside the dilated face mask (0..255).
                         FaceHint should change nothing outside faces (full-scene harmony).
t_err                  : temporal error of frame differences inside the face (0..255).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .losses import IdentityLoss, arcface_theta, face_boxes, crop_resize, laplacian_bands


def _f(x):   # [3,T,H,W] -> [T,3,H,W] float
    return x.float().transpose(0, 1)


def psnr(y, gt):
    mse = ((_f(y) - _f(gt)) / 2).square().mean()
    return float(10 * math.log10(1.0 / max(mse.item(), 1e-10)))


def face_psnr(y, gt, mask):
    y, gt, m = _f(y), _f(gt), mask.float()[:, None]
    mse = (((y - gt) / 2).square() * m).sum() / (m.sum() * 3).clamp_min(1)
    return float(10 * math.log10(1.0 / max(mse.item(), 1e-10)))


def hf_ratio(y, gt, mask):
    m = mask.float()[:, None]
    by, bg = laplacian_bands(_f(y), 1)[0], laplacian_bands(_f(gt), 1)[0]
    ey, eg = (by.square() * m).sum(), (bg.square() * m).sum()
    return float(ey / eg.clamp_min(1e-8))


def dilate(mask, pixels=16):
    k = 2 * pixels + 1
    return F.max_pool2d(mask.float()[:, None], k, stride=1, padding=pixels)[:, 0]


def bg_delta(y, base, mask):
    outside = 1 - dilate(mask)
    d = (_f(y) - _f(base)).abs().mean(1) * 127.5
    return float((d * outside).sum() / outside.sum().clamp_min(1))


def temporal_error(y, gt, mask):
    y, gt = _f(y), _f(gt)
    if y.shape[0] < 2:
        return 0.0
    dy, dg = y[1:] - y[:-1], gt[1:] - gt[:-1]
    m = (mask[1:] * mask[:-1]).float()[:, None]
    return float(((dy - dg).abs() * m).sum() / (m.sum() * 3).clamp_min(1) * 127.5)


class Evaluator:
    def __init__(self, weights_root=None, device="cuda", use_lpips=True, use_id=True):
        self.device = device
        self.lpips = self.idnet = None
        self.notes = []
        if use_lpips:
            try:
                import lpips

                self.lpips = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).to(device)
            except Exception as error:   # optional dependency
                self.notes.append(f"LPIPS disabled: {error}")
        if use_id and weights_root:
            try:
                self.idnet = IdentityLoss(weights_root).to(device)
            except Exception as error:
                self.notes.append(f"ArcFace metric disabled: {error}")

    @torch.no_grad()
    def identity(self, y, gt, kps):
        if self.idnet is None:
            return float("nan")
        valid = [i for i in range(kps.shape[0]) if torch.isfinite(kps[i]).all()]
        if not valid:
            return float("nan")
        y, gt = _f(y).to(self.device), _f(gt).to(self.device)
        thetas = torch.stack([torch.from_numpy(arcface_theta(kps[i].cpu().numpy(), y.shape[-2:])) for i in valid])
        a, b = self.idnet.embed(y[valid], thetas), self.idnet.embed(gt[valid], thetas)
        return float((a * b).sum(-1).mean())

    @torch.no_grad()
    def face_lpips(self, y, gt, mask):
        if self.lpips is None:
            return float("nan")
        y, gt = _f(y).to(self.device), _f(gt).to(self.device)
        boxes = face_boxes(mask.float()[:, None].to(self.device))
        a, b = crop_resize(y, boxes, 224), crop_resize(gt, boxes, 224)
        return float("nan") if a is None else float(self.lpips(a, b).mean())

    def __call__(self, y, gt, mask, kps=None, base=None) -> dict:
        out = dict(psnr=psnr(y, gt), face_psnr=face_psnr(y, gt, mask), hf_ratio=hf_ratio(y, gt, mask),
                   t_err=temporal_error(y, gt, mask), face_lpips=self.face_lpips(y, gt, mask))
        if kps is not None:
            out["id_gt"] = self.identity(y, gt, kps)
        if base is not None:
            out["bg_delta"] = bg_delta(y, base, mask)
        return out
