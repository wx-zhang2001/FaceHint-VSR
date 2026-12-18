"""Losses for FaceHint training. All images are [B,3,T,H,W] in [-1,1]."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .geometry.faces import ARCFACE_TEMPLATE, similarity


def frames(x):
    """[B,3,T,H,W] -> [B*T,3,H,W]."""
    b, c, t, h, w = x.shape
    return x.transpose(1, 2).reshape(b * t, c, h, w)


def charbonnier(x, y, mask=None, eps=1e-3):
    d = torch.sqrt((x.float() - y.float()).square() + eps * eps)
    if mask is None:
        return d.mean()
    mask = mask.float().expand_as(d)
    return (d * mask).sum() / mask.sum().clamp_min(1.0)


_GAUSS = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def blur(x):
    k = _GAUSS.to(x.device, x.dtype)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), k.view(1, 1, 1, 5).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"), k.view(1, 1, 5, 1).repeat(c, 1, 1, 1), groups=c)


def laplacian_bands(x, levels=2):
    """High-frequency bands (x - blur(x)) at full and half resolution."""
    bands = []
    for _ in range(levels):
        low = blur(x)
        bands.append(x - low)
        x = F.avg_pool2d(low, 2)
    return bands


def hf_loss(y, gt, mask):
    """Band-wise Charbonnier on Laplacian bands inside the face (fights the airbrushed look)."""
    loss = 0.0
    m = mask
    for by, bg in zip(laplacian_bands(y), laplacian_bands(gt)):
        loss = loss + charbonnier(by, bg, m)
        m = F.avg_pool2d(m, 2)
    return loss


def hf_energy_loss(y, gt, mask, eps=1e-8):
    """Symmetric log-energy error of the full-resolution Laplacian band.

    Unlike band-wise pixel regression, this directly penalizes both excessively
    smooth and excessively sharp outputs. Inputs are frame-major [N,3,H,W].
    """
    y_band = laplacian_bands(y.float(), 1)[0]
    gt_band = laplacian_bands(gt.float(), 1)[0]
    m = mask.float()
    norm = (m.sum(dim=(1, 2, 3)) * y_band.shape[1]).clamp_min(1.0)
    y_energy = (y_band.square() * m).sum(dim=(1, 2, 3)) / norm
    gt_energy = (gt_band.square() * m).sum(dim=(1, 2, 3)) / norm
    log_ratio = y_energy.clamp_min(eps).log() - gt_energy.clamp_min(eps).log()
    return F.smooth_l1_loss(log_ratio, torch.zeros_like(log_ratio))


def face_boxes(mask, margin=0.15, min_size=16):
    """[N,1,H,W] soft mask -> list of integer boxes (x0,y0,x1,y1) or None."""
    out = []
    for m in mask[:, 0]:
        ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
        if ys.numel() < 16:
            out.append(None)
            continue
        y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
        s = max(y1 - y0, x1 - x0) * (1 + 2 * margin)
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        h, w = m.shape
        box = [int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(w, cx + s / 2)), int(min(h, cy + s / 2))]
        out.append(box if min(box[2] - box[0], box[3] - box[1]) >= min_size else None)
    return out


def crop_resize(x, boxes, size):
    crops = [F.interpolate(x[i:i + 1, :, b[1]:b[3], b[0]:b[2]], size=(size, size), mode="bilinear",
                           align_corners=False) for i, b in enumerate(boxes) if b is not None]
    return torch.cat(crops) if crops else None


class LPIPSLoss(torch.nn.Module):
    def __init__(self, net="vgg"):
        super().__init__()
        import lpips

        self.model = lpips.LPIPS(net=net, verbose=False).eval().requires_grad_(False)

    def forward(self, y, gt, boxes, size=224):
        a, b = crop_resize(y.float(), boxes, size), crop_resize(gt.float(), boxes, size)
        if a is None:
            return y.sum() * 0
        return self.model(a, b).mean()


def load_arcface_torch(weights_root):
    """w600k_r50 ONNX -> torch (onnx2torch). Returns (model, embedded_norm).

    embedded_norm=True means the graph normalizes raw 0..255 RGB itself; otherwise it
    expects (x - 127.5) / 127.5, i.e. our [-1, 1] images as they are.
    """
    import onnx
    from onnx2torch import convert

    path = Path(weights_root) / "insightface_models/models/buffalo_l/w600k_r50.onnx"
    graph = onnx.load(str(path))
    ops = {node.op_type for node in list(graph.graph.node)[:8]}
    embedded = "Sub" in ops and bool(ops & {"Mul", "Div"})
    return convert(graph).eval().requires_grad_(False), embedded


def arcface_theta(kps, size_hw):
    """Affine theta (for F.affine_grid) mapping the 112 ArcFace crop to normalized image coordinates."""
    h, w = size_hw
    m = np.vstack([similarity(kps, ARCFACE_TEMPLATE), [0, 0, 1]]).astype(np.float64)   # image px -> 112 px
    inv = np.linalg.inv(m)
    out_to_px = np.array([[56.0, 0, 55.5], [0, 56.0, 55.5], [0, 0, 1]])                 # normalized -> 112 px
    px_to_in = np.array([[2.0 / w, 0, 1.0 / w - 1], [0, 2.0 / h, 1.0 / h - 1], [0, 0, 1]])
    return (px_to_in @ inv @ out_to_px)[:2].astype(np.float32)


class IdentityLoss(torch.nn.Module):
    def __init__(self, weights_root):
        super().__init__()
        self.net, self.embedded_norm = load_arcface_torch(weights_root)

    def embed(self, images, thetas):
        grid = F.affine_grid(thetas.to(images.device), (images.shape[0], 3, 112, 112), align_corners=False)
        crops = F.grid_sample(images.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if self.embedded_norm:
            crops = (crops + 1) * 127.5
        return F.normalize(self.net(crops).float(), dim=-1)

    def forward(self, y, gt, kps, max_frames=4):
        """y, gt: [N,3,H,W]; kps: [N,5,2] (NaN = invalid) -> 1 - cos(y, gt) on valid frames."""
        valid = [i for i in range(kps.shape[0]) if torch.isfinite(kps[i]).all()]
        if not valid:
            return y.sum() * 0
        pick = valid[:: max(1, len(valid) // max_frames)][:max_frames]
        thetas = torch.from_numpy(np.stack([arcface_theta(kps[i].cpu().numpy(), y.shape[-2:]) for i in pick]))
        e_y = self.embed(y[pick], thetas)
        with torch.no_grad():
            e_g = self.embed(gt[pick], thetas)
        return (1 - (e_y * e_g).sum(-1)).mean()
