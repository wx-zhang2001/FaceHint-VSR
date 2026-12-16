"""Face instances <-> padded adapter batches <-> FlashVSR+ layer conditions."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .adapter import GEO_DIM, FaceHintAdapter


@dataclass
class RefBank:
    """One reference photo encoded by FlashVSR+'s frozen LQ projection (face tokens only)."""
    k_lq: torch.Tensor   # [Nr, C]
    k_hq: torch.Tensor   # [Nr, C]
    xyz: torch.Tensor    # [Nr, 3]
    geo: torch.Tensor    # [Nr, G]
    face_tokens: float   # sqrt(face token area), for the scale feature

    def to(self, device):
        return RefBank(self.k_lq.to(device), self.k_hq.to(device), self.xyz.to(device),
                       self.geo.to(device), self.face_tokens)


@dataclass
class FaceQuery:
    """All condition tokens of one face (one identity) inside one stream chunk."""
    sample: int                 # batch index of the chunk
    token_index: torch.Tensor   # [Nq] long, index into the flattened [T*Ht*Wt] chunk tokens
    t: torch.Tensor             # [Nq] long, latent slot inside the chunk
    xyz: torch.Tensor           # [Nq, 3]
    geo: torch.Tensor           # [Nq, G]
    face_tokens: float
    bank: RefBank


def queries_from_grid(sample, xyz, geo, cov, bank, threshold=0.05, t_offset=0, owner=None, owner_id=None):
    """Grid geometry [T, Ht, Wt, ...] (torch) -> FaceQuery (tokens with coverage > threshold).

    owner/owner_id optionally restrict tokens to the face that owns them (multi-person).
    """
    t_count, ht, wt = cov.shape
    keep = cov > threshold
    if owner is not None:
        keep &= owner == owner_id
    index = keep.flatten().nonzero().squeeze(1)
    if index.numel() == 0:
        return None
    t = torch.div(index, ht * wt, rounding_mode="floor") + t_offset
    area = cov.clamp(0, 1).sum(dim=(1, 2)).amax()
    return FaceQuery(sample, index + t_offset * ht * wt, t,
                     xyz.reshape(-1, 3)[index], geo.reshape(-1, geo.shape[-1])[index],
                     float(area.sqrt()), bank)


def placeholder_query(cond: torch.Tensor) -> FaceQuery:
    """A one-token query with a zero bank. DDP needs every rank to run the wrapped forward each step."""
    device, c = cond.device, cond.shape[-1]
    bank = RefBank(cond.new_zeros(4, c), cond.new_zeros(4, c), torch.zeros(4, 3, device=device),
                   torch.zeros(4, GEO_DIM, device=device), 2.0)
    return FaceQuery(0, torch.zeros(1, dtype=torch.long, device=device), torch.zeros(1, dtype=torch.long, device=device),
                     torch.zeros(1, 3, device=device), torch.zeros(1, GEO_DIM, device=device), 1.0, bank)


def make_bank(encode_still, ref_hq, ref_lq, xyz, geo, cov, threshold=0.05) -> RefBank | None:
    """encode_still: image [1,3,R,R] in [-1,1] -> tokens [1, Rt*Rt, C] (FlashVSR+ LQ projection)."""
    tokens_hq = encode_still(ref_hq[None])[0]
    tokens_lq = encode_still(ref_lq[None])[0]
    keep = cov.flatten() > threshold
    if int(keep.sum()) < 4:
        return None
    return RefBank(tokens_lq[keep], tokens_hq[keep], xyz.reshape(-1, 3)[keep],
                   geo.reshape(-1, geo.shape[-1])[keep], float(cov.clamp(0, 1).sum().sqrt()))


def _scale_feature(query: FaceQuery, device):
    return torch.tensor([torch.log2(torch.tensor(max(query.face_tokens, 0.5) / 8.0)).item(),
                         torch.log2(torch.tensor(max(query.bank.face_tokens, 0.5) / 8.0)).item()],
                        device=device)


def pack_instances(queries: list[FaceQuery], cond: torch.Tensor) -> dict:
    """Gather query tokens from cond [B, N, C] and pad instances to a batch."""
    device = cond.device
    n_q = max(q.token_index.numel() for q in queries)
    n_r = max(q.bank.k_lq.shape[0] for q in queries)
    i, c, g = len(queries), cond.shape[-1], queries[0].geo.shape[-1]
    out = {
        "q_tok": cond.new_zeros(i, n_q, c), "q_xyz": torch.zeros(i, n_q, 3, device=device),
        "q_geo": torch.zeros(i, n_q, g, device=device), "q_t": torch.zeros(i, n_q, dtype=torch.long, device=device),
        "q_mask": torch.zeros(i, n_q, dtype=torch.bool, device=device),
        "r_lq": cond.new_zeros(i, n_r, c), "r_hq": cond.new_zeros(i, n_r, c),
        "r_xyz": torch.zeros(i, n_r, 3, device=device), "r_geo": torch.zeros(i, n_r, g, device=device),
        "r_mask": torch.zeros(i, n_r, dtype=torch.bool, device=device),
        "scale": torch.zeros(i, 2, device=device),
    }
    for j, q in enumerate(queries):
        n, m = q.token_index.numel(), q.bank.k_lq.shape[0]
        out["q_tok"][j, :n] = cond[q.sample, q.token_index.to(device)]
        out["q_xyz"][j, :n] = q.xyz.to(device)
        out["q_geo"][j, :n] = q.geo.to(device)
        out["q_t"][j, :n] = q.t.to(device).clamp(0, 3)
        out["q_mask"][j, :n] = True
        out["r_lq"][j, :m] = q.bank.k_lq.to(device=device, dtype=cond.dtype)
        out["r_hq"][j, :m] = q.bank.k_hq.to(device=device, dtype=cond.dtype)
        out["r_xyz"][j, :m] = q.bank.xyz.to(device)
        out["r_geo"][j, :m] = q.bank.geo.to(device)
        out["r_mask"][j, :m] = True
        out["scale"][j] = _scale_feature(q, device)
    return out


def scatter_residual(cond: torch.Tensor, queries: list[FaceQuery], residual: torch.Tensor) -> torch.Tensor:
    """cond [B, N, C] + residual [I, Nq_pad, C] written at each instance's tokens (out of place)."""
    rows = []
    for b in range(cond.shape[0]):
        row = cond[b]
        for j, q in enumerate(queries):
            if q.sample == b:
                n = q.token_index.numel()
                row = row.index_add(0, q.token_index.to(cond.device), residual[j, :n].to(row.dtype))
        rows.append(row)
    return torch.stack(rows)


def apply_adapter(adapter: FaceHintAdapter, conditions: list[torch.Tensor], queries: list[FaceQuery],
                  strength: float = 1.0):
    """Return (new_conditions, adapter_output). Conditions keep their original length unless
    extra blocks are configured, in which case zero conditions are appended up to the last block."""
    if not queries:
        return conditions, None
    base = conditions[0]
    batch = pack_instances(queries, base)
    out = adapter(batch)
    new = list(conditions)
    new[0] = scatter_residual(base, queries, out["delta"] * strength)
    blocks = getattr(adapter, "module", adapter).cfg.extra_blocks
    if blocks:
        while len(new) <= max(blocks):
            new.append(torch.zeros_like(base))
        for head_out, block in zip(out["extras"], blocks):
            new[block] = scatter_residual(new[block], queries, head_out * strength)
    out["batch"] = batch
    return new, out
