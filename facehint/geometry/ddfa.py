"""3D canonical face coordinate maps (the FACE_RoPE positions).

kind='ddfa'   : 3DDFA-V3 ResNet50 coefficients (identity / expression / pose) and an
                nvdiffrast rasterization of the 3DMM whose vertices are colored with the
                normalized canonical mean-face XYZ (as in face-vsr / TIGER). For a video
                frame, the reference identity coefficients can be reused so that the same
                person has one consistent surface. Adapted from FaceRoPE-FlashVSR
                (reconstruction.py / alignment.py), which reads only the needed heads
                of the 3DDFA-V3 checkpoint (no numpy<2 dependency).
kind='affine5': a 2D landmark template fallback (ablation / CPU tests). Not compatible
                with 'ddfa' maps: use the same kind for references and videos.

Assets for 'ddfa': <weights_root>/DDFAV3/{net_recon.pth, similarity_Lm3D_all.mat, face_model.npy}.
A face map is stored in ROI coordinates: roi = [x0, y0, x1, y1] (square, image pixels),
xyz [M, M, 3] and mask [M, M] sampled at ROI pixel centers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .faces import ARCFACE_TEMPLATE, similarity


def face_roi(bbox, scale=1.5):
    bbox = np.asarray(bbox, dtype=np.float32)
    center = (bbox[:2] + bbox[2:4]) / 2
    side = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1])) * scale
    return np.array([center[0] - side / 2, center[1] - side / 2, center[0] + side / 2, center[1] + side / 2],
                    dtype=np.float32)


def crop_roi(rgb, roi, size, interpolation=None):
    """Resample a (possibly out-of-frame) square ROI to size x size; zeros outside the image."""
    import cv2

    x0, y0, x1, y1 = [float(v) for v in roi]
    s = size / (x1 - x0)
    matrix = np.array([[s, 0, -x0 * s + 0.5 * s - 0.5], [0, s, -y0 * s + 0.5 * s - 0.5]], dtype=np.float32)
    flags = interpolation if interpolation is not None else (cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if flags == cv2.INTER_AREA:
        flags = cv2.INTER_LINEAR
    return cv2.warpAffine(rgb, matrix, (size, size), flags=flags, borderMode=cv2.BORDER_CONSTANT), s


def _ddfa_alignment(template, landmarks, height):
    """Weak-perspective fit to the 3DDFA 5-point template; 224 crop centered on the face."""
    xyz = np.column_stack([template, np.ones(5)])
    uv = np.array(landmarks, dtype=np.float64, copy=True)
    uv[:, 1] = height - 1 - uv[:, 1]
    camera, _, rank, _ = np.linalg.lstsq(xyz, uv, rcond=None)
    pixels = np.linalg.norm(camera[:3], axis=0).mean()
    if rank < 3 or not np.isfinite(pixels) or pixels < 1e-4:
        raise ValueError("Invalid facial projection")
    resize = 102.0 / pixels
    cx, cy = camera[3]
    return np.array([[resize, 0.0, 111.5 - resize * cx],
                     [0.0, resize, 111.5 - resize * (height - 1 - cy)]], dtype=np.float32)


class _DDFA:
    def __init__(self, weights_root, device):
        import torch
        from scipy.io import loadmat
        from torch import nn
        from torchvision.models import resnet50
        import nvdiffrast.torch as dr

        self.torch, self.dr = torch, dr
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("DDFA geometry needs CUDA (nvdiffrast); use --geo affine5 on CPU")
        self.ctx = dr.RasterizeCudaContext(device=self.device)
        folder = Path(weights_root) / "DDFAV3"
        state = torch.load(folder / "net_recon.pth", map_location="cpu", weights_only=True)["net_recon"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        trunk = resnet50(weights=None)
        trunk.fc = nn.Identity()
        trunk.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("backbone.")}, strict=True)
        readout = nn.Linear(2048, 150)
        with torch.no_grad():
            for name, param in readout.named_parameters():
                rows = [state[f"final_layers.{i}.{name}"] for i in (0, 1, 3, 5, 6)]  # id, exp, angle, xy, z
                param.copy_(torch.cat(rows).reshape_as(param))
        self.net = nn.Sequential(trunk, readout).eval().requires_grad_(False).to(self.device)
        lm = loadmat(folder / "similarity_Lm3D_all.mat")["lm"]
        self.template = np.stack([(lm[36] + lm[39]) / 2, (lm[42] + lm[45]) / 2, lm[30], lm[48], lm[54]])
        mesh = np.load(folder / "face_model.npy", allow_pickle=True).item()  # trusted asset

        def gpu(name, dtype=torch.float32):
            return torch.as_tensor(mesh[name], dtype=dtype, device=self.device).contiguous()

        self.mean = gpu("u").flatten()
        self.basis_id, self.basis_exp = gpu("id"), gpu("exp")
        self.tri = gpu("tri", torch.int32)
        xyz = self.mean.reshape(-1, 3)
        lo, hi = xyz.amin(0), xyz.amax(0)
        self.colors = ((2 * xyz - hi - lo) / (hi - lo).max())[None].contiguous()

    def _rotation(self, angles):
        torch = self.torch
        eye = torch.eye(3, device=angles.device)
        out = eye.clone()
        for index, theta in enumerate(angles):
            cross = torch.linalg.cross(eye[index].expand(3, 3), eye).T
            out = (eye + theta.sin() * cross + (1 - theta.cos()) * (cross @ cross)) @ out
        return out

    def project(self, rgb, kps, identity=None):
        """rgb [h,w,3] uint8 ROI image, kps [5,2] in ROI pixels -> (id_coeff, xyz [h,w,3], mask [h,w])."""
        import cv2

        torch = self.torch
        h, w = rgb.shape[:2]
        transform = _ddfa_alignment(self.template, kps, h)
        crop = cv2.warpAffine(rgb, transform, (224, 224), flags=cv2.INTER_CUBIC)
        with torch.no_grad():
            tensor = torch.as_tensor(crop, device=self.device).permute(2, 0, 1)[None].float() / 255
            fitted, expression, angles, shift = self.net(tensor)[0].split([80, 64, 3, 3])
            ident = fitted if identity is None else torch.as_tensor(identity, device=self.device, dtype=torch.float32)
            shape = self.mean + self.basis_id @ ident + self.basis_exp @ expression
            camera = shape.reshape(-1, 3) @ self._rotation(angles).T + shift
            x, y, z = camera.unbind(1)
            depth = 10.0 - z
            clip = torch.stack([x * (1015 / 112), -y * (1015 / 112), 2 * depth - 15, depth], 1)
            rast, _ = self.dr.rasterize(self.ctx, clip[None].contiguous(), self.tri, (224, 224))
            xyz, _ = self.dr.interpolate(self.colors, rast, self.tri)
            mask = (rast[..., 3:] > 0).float()
            rgba = torch.cat([xyz * mask, mask], -1)[0].cpu().numpy()
        field = cv2.warpAffine(rgba, transform, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return ident.cpu().numpy(), field[..., :3], field[..., 3]


def _affine5_map(kps_roi, size):
    """Template geometry: canonical (x right, y up, z out) from a 5-point similarity, ellipsoid depth."""
    matrix = similarity(kps_roi, ARCFACE_TEMPLATE)
    grid = np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), -1).reshape(-1, 2)
    uv = grid @ matrix[:, :2].T + matrix[:, 2]
    x = (uv[:, 0] - 56.0) / 46.0
    y = -(uv[:, 1] - 64.0) / 46.0
    r2 = x * x + (y / 1.3) ** 2
    mask = np.clip((1.0 - r2) / 0.08, 0, 1)
    z = 0.8 * np.sqrt(np.clip(1 - r2, 0, 1)) - 0.2
    xyz = np.stack([x, y, z], -1) * mask[:, None]
    return xyz.reshape(size, size, 3).astype(np.float32), mask.reshape(size, size).astype(np.float32)


class CanonicalGeometry:
    def __init__(self, kind="ddfa", weights_root=None, device="cuda", fit_size=256):
        if kind not in ("ddfa", "affine5"):
            raise ValueError("geometry kind must be ddfa or affine5")
        self.kind, self.fit_size = kind, fit_size
        self.ddfa = _DDFA(weights_root, device) if kind == "ddfa" else None

    def face_map(self, rgb, face, size=64, identity=None, roi_scale=1.5):
        """rgb: full image; face: dict(bbox, kps) in image pixels -> dict(roi, xyz, mask, id_coeff)."""
        import cv2

        roi = face_roi(face["bbox"], roi_scale)
        side = roi[2] - roi[0]
        if self.kind == "affine5":
            kps = (np.asarray(face["kps"]) - roi[:2]) * (size / side)
            xyz, mask = _affine5_map(kps, size)
            return dict(roi=roi, xyz=xyz, mask=mask, id_coeff=None)
        patch, scale = crop_roi(rgb, roi, self.fit_size)
        kps = (np.asarray(face["kps"]) - roi[:2] + 0.5) * scale - 0.5
        ident, xyz, mask = self.ddfa.project(patch, kps, identity)
        num = cv2.resize(xyz * mask[..., None], (size, size), interpolation=cv2.INTER_AREA)
        den = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
        xyz = num / np.maximum(den[..., None], 1e-6)
        return dict(roi=roi, xyz=(xyz * (den[..., None] > 1e-3)).astype(np.float32),
                    mask=den.astype(np.float32), id_coeff=ident.astype(np.float32))
