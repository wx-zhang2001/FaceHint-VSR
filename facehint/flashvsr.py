"""Bridge to a local OpenImagingLab/FlashVSR_Plus checkout (Turbo preset), kept frozen.

Two ways of running the same frozen model:
* training: a differentiable replica of the first stream chunk
  (LQ projection -> 30 DiT blocks via block.forward_stream -> one-step scheduler
  -> TCDecoder with fresh memory), with gradient checkpointing. Gradients flow
  only into the adapter's residual on the condition tokens.
* inference: the official streaming runner; the adapter is attached by wrapping
  runner._project_lq_chunk on the instance (FlashVSR+ source is not modified).
"""
from __future__ import annotations

import contextlib
import dataclasses
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

FLASHVSR_REVISION = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"


def import_flashvsr(root):
    root = Path(root).expanduser().resolve()
    if not (root / "inference/decoders/tiny_model.py").is_file():
        raise ValueError(f"--flash-root must be a FlashVSR_Plus checkout, got {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import inference

    if Path(inference.__file__).resolve().parent != (root / "inference").resolve():
        raise RuntimeError("Another package named 'inference' is already imported")
    return root, inference


class FlashVSRPlus:
    def __init__(self, root, device="cuda", mode="turbo", training=False, seed=1, decode_every=4,
                 tiny_decoder_mode="serial", overrides=None, model_paths=None, factories=None):
        """overrides / model_paths / factories exist for tests (tiny random FlashVSR+ on CPU)."""
        root, inference = import_flashvsr(root)
        self.root, self.device = root, torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        # sdpa is the only differentiable sparse-attention kernel; Triton kernels are inference-only.
        config = inference.stream_config_for_mode(
            mode, device=str(self.device), seed=seed, decode_every=decode_every,
            tiny_decoder_mode=tiny_decoder_mode, temporal_compression=4, color_correction=False,
            hardware_profile="generic" if training else "auto")
        for key, value in (overrides or {}).items():
            target = config
            *parents, leaf = key.split(".")
            for name in parents:
                target = getattr(target, name)
            setattr(target, leaf, value)
        self.config = config
        paths = model_paths if model_paths is not None else inference.model_paths_for_mode(root, mode)
        if factories is not None:
            from inference.loading import build_model_bundle

            self.pipeline = inference.build_inference_pipeline(
                config, bundle=build_model_bundle(config, paths, factories))
        else:
            self.pipeline = inference.build_inference_pipeline(config, paths)
        self.bundle = self.pipeline.bundle
        self.runner = self.pipeline.runner
        self.dit = self.bundle.denoiser
        self.proj = self.dit.LQ_proj_in
        self.tae = self.bundle.decoder.module
        self.scheduler = self.bundle.scheduler
        for module in (self.dit, self.tae):
            module.eval().requires_grad_(False)
        self.dtype = next(self.dit.parameters()).dtype
        if self.proj is None:
            raise RuntimeError("FlashVSR+ checkpoint has no LQ projection")
        from models.attention import AttentionRuntime
        from models.embeddings import sinusoidal_embedding_1d
        from inference.decoders.tiny_model import MemBlock

        self._runtime_cls, self._sinusoid, self._memblock = AttentionRuntime, sinusoidal_embedding_1d, MemBlock
        self._runtime_fields = {f.name for f in dataclasses.fields(AttentionRuntime)}
        self.timestep = self.scheduler.timesteps(1, self.device, self.dtype)[0]
        self.cond_dim = self.dit.dim
        self.num_blocks = len(self.dit.blocks)

    # ------------------------------------------------------------------ shared
    def project(self, video: torch.Tensor) -> list[torch.Tensor]:
        """LQ projection with stream semantics. video [B,3,1+4k,H,W] in [-1,1] -> k token frames."""
        p = self.proj
        if (video.shape[2] - 1) % 4:
            raise ValueError("projection input must have 1+4k frames")
        video = video.to(self.device, self.dtype)
        iterations = 1 + (video.shape[2] - 1) // 4
        video = torch.cat([video[:, :, :1].repeat(1, 1, 3, 1, 1), video], dim=2)
        cache1 = cache2 = None
        outs = []
        for i in range(iterations):
            x = p.pixel_shuffle(video[:, :, 4 * i: 4 * i + 4])
            next1 = x[:, :, -2:]
            x = p.act(p.norm1(p.conv1(x, cache1)))
            cache1, next2 = next1, x[:, :, -2:]
            if i == 0:
                cache2 = next2
                continue
            x = p.act(p.norm2(p.conv2(x, cache2)))
            cache2 = next2
            outs.append(x)
        tokens = torch.cat(outs, dim=2).permute(0, 2, 3, 4, 1).flatten(1, 3)
        return [layer(tokens) for layer in p.linear_layers]

    def encode_still(self, image: torch.Tensor) -> torch.Tensor:
        """A still photo as FlashVSR+ sees a static shot: [B,3,H,W] -> [B, (H/16)*(W/16), C]."""
        return self.project(image[:, :, None].expand(-1, -1, 5, -1, -1))[0]

    def topk(self, height: int, width: int) -> int:
        if self.config.sparse_topk is not None:
            return int(self.config.sparse_topk)
        windows = (height // 16 // 8) * (width // 16 // 8)
        return int(windows * windows * self.config.sparse_topk_ratio) - 1

    # ---------------------------------------------------------------- training
    def _runtime(self, token_shape, topk):
        values = dict(token_shape=token_shape, temporal_offset=0, stream_cache=None, stream_topk=topk,
                      stream_cache_blocks=int(self.config.sparse_kv_ratio),
                      stream_block_size=self.config.block_size,
                      stream_ffn_chunk_tokens=getattr(self.config, "stream_ffn_chunk_tokens", None),
                      stream_block_m=getattr(self.config, "stream_block_m", 128),
                      stream_compact_cache=False, stream_write_cache=False, stream_release_workspaces=False)
        return self._runtime_cls(**{k: v for k, v in values.items() if k in self._runtime_fields})

    def dit_chunk(self, noise: torch.Tensor, conditions: list[torch.Tensor], use_checkpoint=True):
        """First stream chunk (4 latents, empty KV cache) -> denoised latents [B,16,4,h,w]."""
        dit = self.dit
        b = noise.shape[0]
        if noise.shape[2] != 4:
            raise ValueError("training chunk must have 4 latent frames")
        h, w = noise.shape[-2] * 8, noise.shape[-1] * 8
        if h % 128 or w % 128:
            raise ValueError("training crops must be multiples of 128 pixels")
        with torch.no_grad():
            timestep = self.timestep.expand(b)
            t_emb = dit.time_embedding(self._sinusoid(dit.freq_dim, timestep).to(self.dtype))
            t_mod = dit.time_projection(t_emb).unflatten(1, (6, dit.dim))
            context = self.bundle.context
            context = context.unsqueeze(0) if context.ndim == 2 else context
            ctx = dit.text_embedding(context.to(self.device, self.dtype).expand(b, -1, -1))
        x, token_shape = dit.patchify(noise.to(self.dtype))
        topk = self.topk(h, w)
        for index, block in enumerate(dit.blocks):
            if index < len(conditions):
                x = x + conditions[index].to(x.dtype)
            runtime = self._runtime(token_shape, topk)

            def run(value, block=block, runtime=runtime):
                return block.forward_stream(value, ctx, t_mod, runtime, None)[0]

            x = torch_checkpoint(run, x, use_reentrant=False) if use_checkpoint and x.requires_grad else run(x)
        prediction = dit.unpatchify(dit.head(x, t_emb), token_shape)
        return self.scheduler.step(prediction, self.timestep, noise.to(self.dtype))

    def _segments(self):
        layers, groups, current = list(self.tae.decoder), [], []
        for layer in layers:
            if isinstance(layer, self._memblock):
                if current:
                    groups.append(current)
                groups.append([layer])
                current = []
            else:
                current.append(layer)
        if current:
            groups.append(current)
        return groups

    def _run_layers(self, layers, n, x):
        for layer in layers:
            if isinstance(layer, self._memblock):
                frames = x.shape[0] // n
                seq = x.reshape(n, frames, *x.shape[1:])
                past = torch.cat([torch.zeros_like(seq[:, :1]), seq[:, :-1]], dim=1).reshape(x.shape)
                x = layer(x, past)
            else:
                x = layer(x)
        return x

    def decode(self, latents: torch.Tensor, lq_cond: torch.Tensor, use_checkpoint=True) -> torch.Tensor:
        """TCDecoder with fresh memory (first stream segment).

        latents [B,16,4,h,w]; lq_cond [B,3,13,8h,8w] in [-1,1] -> video [B,3,13,8h,8w] in [-1,1].
        """
        tae = self.tae
        cond = tae.pixel_shuffle(lq_cond.to(self.device, self.dtype))
        x = torch.cat([cond, latents.transpose(1, 2).to(self.dtype)], dim=2)
        n = x.shape[0]
        x = x.reshape(-1, *x.shape[2:])
        for group in self._segments():
            fn = partial(self._run_layers, group, n)
            x = torch_checkpoint(fn, x, use_reentrant=False) if use_checkpoint and x.requires_grad else fn(x)
        x = x.reshape(n, -1, *x.shape[1:])[:, tae.frames_to_trim:]
        return x.transpose(1, 2).mul(2).sub(1)

    # --------------------------------------------------------------- inference
    @contextlib.contextmanager
    def chunk_hook(self, fn):
        """fn(process_index, conditions) -> conditions, called once per 4-latent stream chunk."""
        runner = self.runner
        original = runner._project_lq_chunk

        def wrapped(lq_video, process_index, **kwargs):
            return fn(process_index, original(lq_video, process_index, **kwargs))

        runner._project_lq_chunk = wrapped
        try:
            yield
        finally:
            del runner._project_lq_chunk
