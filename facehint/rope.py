"""FACE_RoPE: rotary position embedding indexed by 3D canonical face coordinates.

Same formulation as the verified FACE_RoPE of the face-vsr project: rotary
pairs are split across the three canonical axes (x, y, z of the normalized
3DMM mean face), with a learnable per-axis coordinate scale. Because the
rotation angle depends only on the canonical surface point, a query and a key
that land on the same point of the face (e.g. the left eye corner) are aligned
regardless of head pose, image position or scale:
<R(p) q, R(p') k> depends on p - p' only.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class FaceRoPE(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0, coordinate_scale: float = 16.0,
                 learnable: bool = True):
        super().__init__()
        if head_dim % 2 or head_dim < 6:
            raise ValueError("FaceRoPE requires an even head dimension >= 6")
        pairs = head_dim // 2
        counts = [pairs // 3 + int(i < pairs % 3) for i in range(3)]
        axes = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(counts)])
        freqs = torch.cat([theta ** (-torch.arange(n).float() / n) for n in counts])
        self.register_buffer("axes", axes, persistent=False)
        self.register_buffer("freqs", freqs, persistent=False)
        init = torch.full((3,), math.log(coordinate_scale))
        if learnable:
            self.log_scale = nn.Parameter(init)
        else:
            self.register_buffer("log_scale", init)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """x: [B, H, N, D]; coords: [B, N, 3] canonical coordinates (about [-1, 1])."""
        phase = coords.float()[..., self.axes] * self.log_scale.float().exp()[self.axes]
        phase = phase * self.freqs.float()
        cos, sin = phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)
        real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
        return out.flatten(-2).to(x.dtype)
