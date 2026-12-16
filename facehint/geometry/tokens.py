"""Face maps (ROI coordinates) -> FlashVSR+ token-grid geometry.

FlashVSR+ condition tokens live on a grid of 16x16 HR pixels (PixelUnshuffle 16 /
DiT patch 2 over the 8x latent). Face maps are splatted on a sub-token canvas
(4x4 canvas pixels per token), pooled per token and averaged over the frames that
a latent token covers. Coordinates are continuous image coordinates: pixel k
covers [k, k+1). All functions are NumPy (used in DataLoader workers and inference).
"""
from __future__ import annotations

import numpy as np

TOKEN = 16      # HR pixels per condition token
SUB = 4         # canvas pixels per token side


def latent_support(latent: int, num_frames: int, mode: str = "both") -> list[int]:
    """Frames whose faces a condition token of latent `latent` represents.

    output: frames decoded from the latent ({0} or 4L-3..4L);
    input : LQ frames read by the causal LQ projection for that latent (4L+1..4L+4);
    both  : union (default). Indices are clipped to the available frames.
    """
    out = [0] if latent == 0 else list(range(4 * latent - 3, 4 * latent + 1))
    inp = list(range(4 * latent + 1, 4 * latent + 5))
    frames = {"output": out, "input": inp, "both": out + inp}[mode]
    return sorted({min(max(f, 0), num_frames - 1) for f in frames})


def affine(scale_x=1.0, scale_y=1.0, tx=0.0, ty=0.0):
    return np.array([[scale_x, 0, tx], [0, scale_y, ty], [0, 0, 1]], dtype=np.float64)


def roi_to_image(roi, size):
    """Map continuous ROI-map coordinates (0..size) to continuous image coordinates."""
    x0, y0, x1, y1 = [float(v) for v in roi]
    return affine((x1 - x0) / size, (y1 - y0) / size, x0, y0)


def splat(canvas_num, canvas_den, xyz, mask, roi, image_to_canvas, weight=1.0):
    """Accumulate one face map into a canvas. image_to_canvas: 3x3 on continuous coordinates."""
    import cv2

    m = xyz.shape[0]
    full = image_to_canvas @ roi_to_image(roi, m)
    # index -> continuous (+0.5), transform, continuous -> index (-0.5)
    to_index = affine(1, 1, -0.5, -0.5) @ full @ affine(1, 1, 0.5, 0.5)
    h, w = canvas_den.shape
    mat = to_index[:2].astype(np.float32)
    mask = mask.astype(np.float32) * weight
    canvas_num += cv2.warpAffine(np.ascontiguousarray(xyz * mask[..., None]), mat, (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    canvas_den += cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def pool_tokens(num, den, frames):
    """Canvas sums -> token xyz [Ht, Wt, 3] and coverage [Ht, Wt] in [0, 1]."""
    h, w = den.shape
    ht, wt = h // SUB, w // SUB
    num_t = num[:ht * SUB, :wt * SUB].reshape(ht, SUB, wt, SUB, 3).sum((1, 3))
    den_t = den[:ht * SUB, :wt * SUB].reshape(ht, SUB, wt, SUB).sum((1, 3))
    xyz = num_t / np.maximum(den_t[..., None], 1e-6)
    cov = np.clip(den_t / (SUB * SUB * max(frames, 1)), 0, 1)
    xyz[cov <= 1e-4] = 0
    return xyz.astype(np.float32), cov.astype(np.float32)


def face_token_grid(maps_by_frame, frames, out_hw, image_to_out=None):
    """Average one face over `frames`.

    maps_by_frame: {frame: (xyz [M,M,3], mask [M,M], roi [4])}; out_hw: (H, W) of the HR
    output (multiples of 16). image_to_out: 3x3 continuous transform source image -> output
    (crop / scale); identity if None. Returns xyz [H/16, W/16, 3], cov [H/16, W/16].
    """
    h, w = out_hw
    canvas = (h // TOKEN * SUB, w // TOKEN * SUB)
    num = np.zeros((*canvas, 3), np.float32)
    den = np.zeros(canvas, np.float32)
    to_canvas = affine(SUB / TOKEN, SUB / TOKEN) @ (image_to_out if image_to_out is not None else np.eye(3))
    for f in frames:
        item = maps_by_frame.get(f)
        if item is not None:
            splat(num, den, item[0], item[1], item[2], to_canvas)
    return pool_tokens(num, den, len(frames))


def geo_features(xyz, cov, threshold=0.3, gain=8.0):
    """[H, W, 10]: coverage, d(xyz)/dx, d(xyz)/dy (scaled), unit surface normal.

    The Jacobian magnitude is ~2/face_width_in_tokens, so it encodes scale; its
    direction encodes head pose. Works for [H, W] or [T, H, W] grids.
    """
    valid = cov > threshold

    def diff(axis):
        fwd = np.roll(xyz, -1, axis=axis) - xyz
        bwd = xyz - np.roll(xyz, 1, axis=axis)
        vf = valid & np.roll(valid, -1, axis=axis)
        vb = valid & np.roll(valid, 1, axis=axis)
        n = xyz.shape[axis]
        edge = [slice(None)] * valid.ndim
        edge[axis] = n - 1
        vf[tuple(edge)] = False
        edge[axis] = 0
        vb[tuple(edge)] = False
        both = (vf & vb)[..., None]
        out = np.where(both, (fwd + bwd) / 2, np.where(vf[..., None], fwd, np.where(vb[..., None], bwd, 0)))
        return out

    ax = xyz.ndim - 2   # width axis
    ay = xyz.ndim - 3   # height axis
    dx, dy = diff(ax) * gain, diff(ay) * gain
    normal = np.cross(dx, dy)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    return np.concatenate([cov[..., None], dx, dy, normal], -1).astype(np.float32)


def assign_owner(covs: list[np.ndarray], threshold=0.05):
    """Each token belongs to at most one face (highest coverage). Returns owner grid (-1 = none)."""
    if not covs:
        return None
    stack = np.stack(covs)
    owner = stack.argmax(0)
    owner[stack.max(0) <= threshold] = -1
    return owner


def face_pixel_mask(item, out_hw, image_to_out=None):
    """Rasterize one face map's mask at output resolution (for losses / metrics)."""
    import cv2

    xyz, mask, roi = item
    m = mask.shape[0]
    full = (image_to_out if image_to_out is not None else np.eye(3)) @ roi_to_image(roi, m)
    to_index = affine(1, 1, -0.5, -0.5) @ full @ affine(1, 1, 0.5, 0.5)
    h, w = out_hw
    return cv2.warpAffine(mask.astype(np.float32), to_index[:2].astype(np.float32), (w, h),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
