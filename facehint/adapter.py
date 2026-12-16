"""FaceHint adapter: writes reference hints into FlashVSR+'s LQ-condition tokens.

Inputs per face instance (all in FlashVSR+'s 1536-d condition space):
  queries   q_tok  [Nq, C]  LQ-condition tokens of the video that cover the face
            q_xyz  [Nq, 3]  canonical 3D face coordinate of each token (FACE_RoPE)
            q_geo  [Nq, G]  coverage + local surface Jacobian (pose / scale cue)
            q_t    [Nq]     latent frame slot inside the 4-latent chunk
  reference r_lq   [Nr, C]  C(ref degraded):    key, comparable with q_tok
            r_hq   [Nr, C]  C(ref sharp):       value
            (value also sees r_hq - r_lq: "what the condition would gain if sharp")
            r_xyz, r_geo     canonical coordinates / surface features of the ref
Output: a residual for each query token (zero-initialized), gated per token.
The adapter never produces pixels: FlashVSR+ still generates the face.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

import torch
import torch.nn.functional as F
from torch import nn

from .rope import FaceRoPE

GEO_DIM = 10
SCALE_DIM = 2
GATE_STATS = 4


@dataclass
class AdapterConfig:
    cond_dim: int = 1536
    dim: int = 512
    heads: int = 8
    layers: int = 2
    ffn_mult: int = 4
    time_slots: int = 4
    init_sigma: float = 0.15
    rope_scale: float = 16.0
    use_rope: bool = True
    use_geo_bias: bool = True
    use_self_attn: bool = True
    use_gate: bool = True
    key_source: str = "lq"          # lq | hq
    value_mode: str = "residual"    # residual ([HQ, HQ-LQ]) | hq | delta (HQ-LQ only)
    extra_blocks: tuple = field(default_factory=tuple)  # DiT blocks (>0) receiving an extra residual

    def __post_init__(self):
        self.extra_blocks = tuple(sorted(int(b) for b in self.extra_blocks))
        if any(b <= 0 for b in self.extra_blocks):
            raise ValueError("extra_blocks must be > 0 (block 0 is always written)")
        if self.key_source not in ("lq", "hq"):
            raise ValueError("key_source must be lq or hq")
        if self.value_mode not in ("residual", "hq", "delta"):
            raise ValueError("value_mode must be residual, hq or delta")
        if self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["extra_blocks"] = list(self.extra_blocks)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AdapterConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def _mlp(i, o, hidden=None):
    hidden = hidden or o
    return nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, o))


def _heads(x, h):
    b, n, d = x.shape
    return x.view(b, n, h, d // h).transpose(1, 2)


def _merge(x):
    b, h, n, d = x.shape
    return x.transpose(1, 2).reshape(b, n, h * d)


class HintBlock(nn.Module):
    """Geometry-aligned cross-attention to the reference, then face-internal self-attention."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        d, self.h = cfg.dim, cfg.heads
        self.cfg = cfg
        self.norm_q, self.norm_k, self.norm_v = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d) for _ in range(4))
        self.rope = FaceRoPE(d // self.h, coordinate_scale=cfg.rope_scale)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(cfg.init_sigma)))
        if cfg.use_self_attn:
            self.norm_s = nn.LayerNorm(d)
            self.s_qkv = nn.Linear(d, 3 * d)
            self.s_o = nn.Linear(d, d)
            self.s_rope = FaceRoPE(d // self.h, coordinate_scale=cfg.rope_scale)
        self.norm_f = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * cfg.ffn_mult), nn.GELU(), nn.Linear(d * cfg.ffn_mult, d))

    def forward(self, h, k_feat, v_feat, q_xyz, r_xyz, q_mask, r_mask, d2):
        q = _heads(self.wq(self.norm_q(h)), self.h)
        k = _heads(self.wk(self.norm_k(k_feat)), self.h)
        v = _heads(self.wv(self.norm_v(v_feat)), self.h)
        if self.cfg.use_rope:
            q, k = self.rope(q, q_xyz), self.rope(k, r_xyz)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        if self.cfg.use_geo_bias:
            sigma = self.log_sigma.float().exp()
            scores = scores - (d2 / (2 * sigma * sigma)).unsqueeze(1)
        scores = scores.masked_fill(~r_mask[:, None, None, :], float("-inf"))
        probs = scores.softmax(-1)
        h = h + self.wo(_merge((probs.to(v.dtype) @ v)))
        if self.cfg.use_self_attn:
            q2, k2, v2 = _heads(self.s_qkv(self.norm_s(h)), self.h).chunk(3, dim=-1)
            if self.cfg.use_rope:
                q2, k2 = self.s_rope(q2, q_xyz), self.s_rope(k2, q_xyz)
            out = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=q_mask[:, None, None, :])
            h = h + self.s_o(_merge(out))
        h = h + self.ffn(self.norm_f(h))
        return h, probs


class FaceHintAdapter(nn.Module):
    def __init__(self, cfg: AdapterConfig | None = None):
        super().__init__()
        cfg = cfg or AdapterConfig()
        self.cfg = cfg
        c, d = cfg.cond_dim, cfg.dim
        self.cond_norm = nn.LayerNorm(c, elementwise_affine=False)
        self.q_in = nn.Linear(c, d)
        self.k_in = nn.Linear(c, d)
        self.v_in = nn.Linear(2 * c if cfg.value_mode == "residual" else c, d)
        self.q_geo = _mlp(GEO_DIM, d)
        self.r_geo = _mlp(GEO_DIM, d)
        self.t_embed = nn.Embedding(cfg.time_slots, d)
        self.s_embed = _mlp(SCALE_DIM, d)
        self.blocks = nn.ModuleList(HintBlock(cfg) for _ in range(cfg.layers))
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, c)
        self.extra = nn.ModuleList(nn.Linear(d, c) for _ in cfg.extra_blocks)
        for layer in [self.out, *self.extra]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.gate = nn.Sequential(nn.Linear(d + GATE_STATS, d // 4), nn.SiLU(), nn.Linear(d // 4, 1))
        nn.init.constant_(self.gate[-1].bias, 2.0)

    def forward(self, batch: dict) -> dict:
        """batch: padded instance tensors from packing.pack_instances (see there for keys)."""
        cfg = self.cfg
        q_tok, q_mask = batch["q_tok"], batch["q_mask"]
        r_lq, r_hq, r_mask = batch["r_lq"], batch["r_hq"], batch["r_mask"]
        q_xyz, r_xyz = batch["q_xyz"].float(), batch["r_xyz"].float()
        dtype = self.q_in.weight.dtype

        # Per-instance scalar scale keeps the magnitude of (HQ - LQ) informative.
        ref_rms = (r_lq.float().pow(2).mean(-1) * r_mask).sum(-1) / r_mask.sum(-1).clamp_min(1)
        ref_rms = ref_rms.sqrt().clamp_min(1e-3)[:, None, None]
        h = (self.q_in(self.cond_norm(q_tok.float()).to(dtype)) + self.q_geo(batch["q_geo"].to(dtype))
             + self.t_embed(batch["q_t"]) + self.s_embed(batch["scale"].to(dtype))[:, None])
        key_src = r_lq if cfg.key_source == "lq" else r_hq
        k_feat = self.k_in(self.cond_norm(key_src.float()).to(dtype)) + self.r_geo(batch["r_geo"].to(dtype))
        delta_ref = ((r_hq.float() - r_lq.float()) / ref_rms).to(dtype)
        if cfg.value_mode == "residual":
            v_raw = torch.cat([self.cond_norm(r_hq.float()).to(dtype), delta_ref], -1)
        elif cfg.value_mode == "hq":
            v_raw = self.cond_norm(r_hq.float()).to(dtype)
        else:
            v_raw = delta_ref
        v_feat = self.v_in(v_raw) + self.r_geo(batch["r_geo"].to(dtype))

        d2 = torch.cdist(q_xyz, r_xyz).square()                      # [I, Nq, Nr]
        probs = None
        for block in self.blocks:
            h, probs = block(h, k_feat, v_feat, q_xyz, r_xyz, q_mask, r_mask, d2)

        # Reliability statistics for the gate (last block, averaged over heads).
        n_valid = r_mask.sum(-1).clamp_min(2).float()[:, None]
        p = probs.float().clamp_min(1e-12)
        entropy = -(p * p.log()).sum(-1).mean(1) / n_valid.log()    # [I, Nq], 0..1
        peak = probs.float().amax(-1).mean(1)
        nearest = d2.masked_fill(~r_mask[:, None, :], float("inf")).amin(-1)
        support = torch.exp(-nearest / (2 * 0.1 ** 2))                # does the ref show this face part?
        cov = batch["q_geo"][..., 0].float()
        stats = torch.stack([entropy, peak, support, cov], -1).to(dtype)

        feat = self.out_norm(h)
        if cfg.use_gate:
            gate = torch.sigmoid(self.gate(torch.cat([feat, stats], -1)).float())
        else:
            gate = torch.ones_like(cov[..., None])
        fade = ((cov - 0.05) / 0.45).clamp(0, 1)[..., None]           # soft face boundary
        weight = (gate * fade * q_mask[..., None].float()).to(dtype)
        delta = self.out(feat) * weight
        extras = [head(feat) * weight for head in self.extra]
        return {"delta": delta, "extras": extras, "gate": gate.squeeze(-1), "support": support,
                "entropy": entropy}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
