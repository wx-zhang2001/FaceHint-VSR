"""CPU tests. Run: FLASH_ROOT=/path/to/FlashVSR_Plus python -m pytest -q tests/test_core_cpu.py
(or plain `python tests/test_core_cpu.py`). FlashVSR+ integration tests use a tiny random model."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facehint.adapter import AdapterConfig, FaceHintAdapter, GEO_DIM          # noqa: E402
from facehint.data.degradation import RealBasicVSRDegradation                 # noqa: E402
from facehint.geometry.tokens import face_token_grid, geo_features, latent_support, affine  # noqa: E402
from facehint.packing import FaceQuery, RefBank, apply_adapter, placeholder_query  # noqa: E402
from facehint.rope import FaceRoPE                                             # noqa: E402

FLASH_ROOT = os.environ.get("FLASH_ROOT", str(ROOT.parent / "refs/FlashVSR_Plus"))
HAS_FLASH = (Path(FLASH_ROOT) / "inference/decoders/tiny_model.py").is_file()


def test_rope_relative():
    torch.manual_seed(0)
    rope = FaceRoPE(64)
    q, k = torch.randn(1, 2, 5, 64), torch.randn(1, 2, 5, 64)
    p, r = torch.rand(1, 5, 3) * 2 - 1, torch.rand(1, 5, 3) * 2 - 1
    d = torch.tensor([0.3, -0.2, 0.1])
    a = rope(q, p) @ rope(k, r).transpose(-1, -2)
    b = rope(q, p + d) @ rope(k, r + d).transpose(-1, -2)
    assert torch.allclose(a, b, atol=1e-4)


def _fake_queries(n_inst=2, c=64, nq=(7, 5), nr=(9, 4)):
    queries = []
    for j in range(n_inst):
        bank = RefBank(torch.randn(nr[j], c), torch.randn(nr[j], c), torch.rand(nr[j], 3) * 2 - 1,
                       torch.rand(nr[j], GEO_DIM), 6.0)
        idx = torch.randperm(40)[: nq[j]]
        queries.append(FaceQuery(0, idx, torch.randint(0, 4, (nq[j],)), torch.rand(nq[j], 3) * 2 - 1,
                                 torch.rand(nq[j], GEO_DIM), 5.0, bank))
    return queries


def test_adapter_zero_init_and_grad():
    torch.manual_seed(0)
    model = FaceHintAdapter(AdapterConfig(cond_dim=64, dim=32, heads=4, layers=2, extra_blocks=(2,)))
    cond = torch.randn(1, 40, 64)
    queries = _fake_queries()
    new, out = apply_adapter(model, [cond], queries)
    assert torch.equal(new[0], cond), "zero-initialized adapter must not change FlashVSR+"
    _, placeholder = apply_adapter(model, [cond], [placeholder_query(cond)])
    assert torch.isfinite(placeholder["delta"]).all()
    assert len(new) == 3 and torch.equal(new[2], torch.zeros_like(cond))
    loss = sum(x.square().sum() for x in new) + out["delta"].sum()
    loss.backward()
    assert model.out.weight.grad is not None and model.out.weight.grad.abs().sum() > 0
    untouched = torch.ones(40, dtype=torch.bool)
    for q in queries:
        untouched[q.token_index] = False
    torch.nn.init.normal_(model.out.weight, std=0.1)
    new, _ = apply_adapter(model, [cond], queries)
    assert torch.equal(new[0][0, untouched], cond[0, untouched]), "only face tokens may change"
    print("adapter params (default config):", FaceHintAdapter().num_parameters())


def test_degradation_replay():
    deg = RealBasicVSRDegradation()
    rng = np.random.default_rng(3)
    frames = (np.random.default_rng(0).random((5, 128, 128, 3)) * 255).astype(np.uint8)
    params = deg.sample(rng, 5)
    lr1, p1 = deg(frames, params)
    lr2, _ = deg(frames, params)
    assert lr1.shape == (5, 32, 32, 3) and lr1.dtype == np.uint8
    assert np.array_equal(lr1, lr2), "same params must replay exactly"
    up = deg.upsample(lr1, (128, 128))
    assert up.shape == (5, 128, 128, 3)
    single, _ = deg(frames[:1], deg.preset("medium"))
    assert single.shape == (1, 32, 32, 3)
    print("video codec used:", p1["video1"], "skipped" if p1["video1"].get("skipped") else "ok")


def test_token_geometry():
    m = 32
    xyz = np.zeros((m, m, 3), np.float32)
    xyz[..., 0] = np.linspace(-1, 1, m)[None, :]
    mask = np.ones((m, m), np.float32)
    roi = np.array([64, 32, 128, 96], np.float32)   # 64 px face ROI -> 4x4 tokens at (2..5, 4..7)
    grid_xyz, cov = face_token_grid({0: (xyz, mask, roi)}, [0], (128, 192))
    assert grid_xyz.shape == (8, 12, 3)
    assert cov[2:6, 4:8].min() > 0.9 and cov[:, :3].max() == 0 and cov[7].max() == 0
    assert grid_xyz[3, 4, 0] < grid_xyz[3, 7, 0], "canonical x must increase to the right"
    # crop/scale transform: half-size output keeps the same tokens at half the grid
    g2, c2 = face_token_grid({0: (xyz, mask, roi)}, [0], (64, 96), affine(0.5, 0.5))
    assert c2[1:3, 2:4].min() > 0.9
    geo = geo_features(grid_xyz, cov)
    assert geo.shape == (8, 12, GEO_DIM) and np.isfinite(geo).all()
    assert latent_support(0, 17) == [0, 1, 2, 3, 4] and latent_support(3, 17, "output") == [9, 10, 11, 12]


def test_flashvsr_replica_matches_stream():
    if not HAS_FLASH:
        print("skip: FLASH_ROOT not found")
        return
    from facehint.testing import tiny_flashvsr

    flash = tiny_flashvsr(FLASH_ROOT, "cpu")
    for size in (256, 128):   # 256 has 4 sparse-attention windows, so top-k selection is exercised
        _check_replica(flash, size)


def _check_replica(flash, size):
    torch.manual_seed(1)
    lq = torch.rand(1, 3, 17, size, size) * 2 - 1
    with torch.no_grad():
        conds = flash.project(lq)
        # 1) projection == official stream_forward sequence
        proj = flash.proj
        proj.clear_cache()
        parts = [proj.stream_forward(lq[:, :, :1])]
        parts += [proj.stream_forward(lq[:, :, 1 + 4 * i: 5 + 4 * i]) for i in range(4)]
        stream = torch.cat([p[0] for p in parts if p is not None], 1)
        assert torch.allclose(conds[0], stream, atol=1e-5)
        # 2) DiT replica == official forward_stream (first chunk, fresh state)
        from inference.streaming.state import StreamState

        noise = torch.randn(1, 16, 4, size // 8, size // 8)
        ours = flash.dit_chunk(noise, conds, use_checkpoint=False)
        state = StreamState(attention_topk=flash.topk(size, size), attention_cache_blocks=int(flash.config.sparse_kv_ratio),
                            attention_block_size=flash.config.block_size)
        ctx = flash.bundle.context[None]
        pred = flash.dit.forward_stream(noise, flash.timestep.expand(1), ctx, layer_conditions=conds, state=state)
        ref = flash.scheduler.step(pred, flash.timestep, noise)
        assert torch.allclose(ours, ref, atol=1e-4), (ours - ref).abs().max()
        # 3) decoder replica == official serial decoder with fresh memory
        video = flash.decode(ours, lq[:, :, :13], use_checkpoint=False)
        flash.tae.clean_mem()
        serial = flash.tae.decode_video(ours.transpose(1, 2), parallel=False, cond=lq[:, :, :13]).transpose(1, 2)
        assert video.shape == (1, 3, 13, size, size)
        assert torch.allclose(video, serial.mul(2).sub(1), atol=1e-4), (video - serial.mul(2).sub(1)).abs().max()
    # 4) gradient reaches the adapter through DiT + decoder (with checkpointing)
    adapter = FaceHintAdapter(AdapterConfig(cond_dim=flash.cond_dim, dim=32, heads=4, layers=1))
    torch.nn.init.normal_(adapter.out.weight, std=0.02)
    bank = RefBank(torch.randn(6, flash.cond_dim), torch.randn(6, flash.cond_dim), torch.rand(6, 3) * 2 - 1,
                   torch.rand(6, GEO_DIM), 3.0)
    q = FaceQuery(0, torch.arange(10, 30), torch.zeros(20, dtype=torch.long), torch.rand(20, 3) * 2 - 1,
                  torch.rand(20, GEO_DIM), 3.0, bank)
    new, _ = apply_adapter(adapter, conds, [q])
    z = flash.dit_chunk(noise, new, use_checkpoint=True)
    y = flash.decode(z, lq[:, :, :13], use_checkpoint=True)
    y.square().mean().backward()
    assert adapter.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in flash.dit.parameters()), "FlashVSR+ must stay frozen"


def test_inference_hook_identity():
    if not HAS_FLASH:
        print("skip: FLASH_ROOT not found")
        return
    from facehint.testing import tiny_flashvsr
    from facehint.pipeline import Sink

    flash = tiny_flashvsr(FLASH_ROOT, "cpu", training=False)
    from inference.preprocessing import TemporalVideoStream
    torch.manual_seed(2)
    clip = [torch.rand(1, 3, 1, 128, 128) * 2 - 1 for _ in range(21)]

    # the random tiny decoder is nearly black, so compare the denoised latents as well as the frames
    scheduler, step = flash.scheduler, flash.scheduler.step
    latents = []
    scheduler.step = lambda *a, **k: latents.append(step(*a, **k)) or latents[-1]

    def run(hook=None):
        latents.clear()
        sink = Sink(128, 128, keep=True)
        stream = TemporalVideoStream(iter(clip), 4, 4)
        if hook is None:
            flash.runner.run(stream, None, segment_writer=sink)
        else:
            with flash.chunk_hook(hook):
                flash.runner.run(stream, None, segment_writer=sink)
        assert sink.count == 21, sink.count
        return np.stack(sink.frames), torch.cat(latents, 2)

    try:
        base, base_z = run()
        calls = []
        same, same_z = run(lambda p, c: calls.append(p) or c)
        assert np.array_equal(base, same) and torch.equal(base_z, same_z), "identity hook must be exact"
        assert calls == [0, 1], calls
        noise = torch.randn(256, flash.cond_dim, generator=torch.Generator().manual_seed(0))
        _, edited_z = run(lambda p, c: [c[0] + 0.5 * c[0].std() * noise] + c[1:])
        assert (edited_z - base_z).abs().max() > 1e-2, (edited_z - base_z).abs().max()
    finally:
        del scheduler.step
    assert "_project_lq_chunk" not in vars(flash.runner)


class _FakeAnalyzer:
    """Stands in for SCRFD + ArcFace: known boxes per frame; identity = which side of the frame / ref colour."""

    def __init__(self, video_faces, ref_colors):
        self.video_faces, self.ref_colors, self.frame = video_faces, ref_colors, 0

    def detect(self, rgb, fallback_threshold=None):
        from facehint.testing import _face_kps

        if rgb.shape[:2] == (512, 512):   # a reference photo drawn by make_synthetic_dataset
            kps = _face_kps(256, 256, 260)
            return [dict(bbox=np.array([256 - 117, 256 - 156, 256 + 117, 256 + 156], np.float32), kps=kps, score=1.0)]
        faces = [dict(bbox=b.copy(), kps=k.copy(), score=1.0) for b, k in self.video_faces[self.frame]]
        self.frame += 1
        return faces

    def embed(self, rgb, kps_list):
        out = np.zeros((len(kps_list), 512), np.float32)
        for i, kps in enumerate(kps_list):
            if rgb.shape[:2] == (512, 512):
                color = np.median(rgb[240:270, 280:310].reshape(-1, 3), 0)   # robust to texture dots
                ident = int(np.argmin([np.abs(color - c).sum() for c in self.ref_colors]))
            else:
                ident = 0 if kps[:, 0].mean() < rgb.shape[1] / 2 else 1
            out[i, ident] = 1.0
        return out


SYNTH_COLORS = [(200, 160, 130), (230, 190, 160), (150, 110, 90), (210, 175, 140)]


class _ColorFaceAnalyzer:
    """Stateless stand-in for SCRFD + ArcFace on synthetic frames: skin-coloured blobs are faces,
    the blob's median colour is the identity."""

    def __init__(self, *args, **kwargs):
        pass

    def detect(self, rgb, fallback_threshold=None):
        import cv2

        from facehint.testing import _face_kps

        r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
        skin = ((r > 120) & (r > b + 25) & (g > 80)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
        faces = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 60:
                continue
            cx, cy, fw = x + w / 2, y + h / 2, w / 0.84
            faces.append(dict(bbox=np.array([cx - 0.45 * fw, cy - 0.6 * fw, cx + 0.45 * fw, cy + 0.6 * fw], np.float32),
                              kps=_face_kps(cx, cy, fw), score=1.0))
        return faces

    def embed(self, rgb, kps_list):
        out = np.zeros((len(kps_list), 512), np.float32)
        for i, kps in enumerate(kps_list):
            cx, cy = kps[:, 0].mean(), kps[:, 1].mean()
            s = max(2, int(abs(kps[1, 0] - kps[0, 0]) * 0.3))
            patch = rgb[max(0, int(cy) - s): int(cy) + s, max(0, int(cx) - s): int(cx) + s].reshape(-1, 3)
            color = np.median(patch, 0)
            out[i, int(np.argmin([np.abs(color - np.array(c)).sum() for c in SYNTH_COLORS]))] = 1.0
        return out


def test_pipeline_routing_multi_person():
    if not HAS_FLASH:
        print("skip: FLASH_ROOT not found")
        return
    import cv2

    from facehint.geometry.ddfa import CanonicalGeometry
    from facehint.pipeline import FaceHintVideoSR
    from facehint.testing import _draw_face, make_synthetic_dataset, tiny_flashvsr

    flash = tiny_flashvsr(FLASH_ROOT, "cpu", training=False)
    pipe = FaceHintVideoSR(FLASH_ROOT, None, None, device="cpu", flash=flash)
    torch.manual_seed(0)
    adapter = FaceHintAdapter(AdapterConfig(cond_dim=flash.cond_dim, dim=32, heads=4, layers=1))
    torch.nn.init.normal_(adapter.out.weight, std=0.05)
    pipe.adapter = adapter.eval()
    pipe.geometry = CanonicalGeometry("affine5")
    colors = [(200, 160, 130), (230, 190, 160), (150, 110, 90)]
    with tempfile.TemporaryDirectory() as tmp:
        data_root, _, _ = make_synthetic_dataset(Path(tmp), n_identities=3, frames=4)
        hr, faces = [], []
        for t in range(21):   # two people in one 256x384 frame
            img = np.full((256, 384, 3), 70, np.uint8)
            cv2.rectangle(img, (150, 20), (230, 120), (40, 90, 140), -1)
            per = [_draw_face(img, 100 + t, 140, 90, colors[0]), _draw_face(img, 280 - t, 130, 80, colors[1])]
            hr.append(img)
            faces.append(per)
        lr = [cv2.resize(f, (96, 64), interpolation=cv2.INTER_AREA) for f in hr]

        def run(ref_ids):
            pipe.analyzer = _FakeAnalyzer(faces, colors)
            idents = [pipe.load_identity([str(data_root / f"refs/id{i}.png")]) for i in ref_ids]
            pipe.analyzer.frame = 0
            frames, stats = pipe.run(iter(lr), idents, keep_frames=True)
            return np.stack(frames), stats

        base, st0 = run([])
        assert base.shape == (21, 256, 384, 3) and not st0["active"]
        both, st2 = run([0, 1])
        assert st2["chunks_with_faces"] == 2 and st2["face_queries"] == 4, st2   # 2 chunks x 2 people
        one, st1 = run([1])
        assert st1["face_queries"] == 2, st1
        stranger, st3 = run([2])   # nobody in the video matches -> exactly FlashVSR+
        assert st3.get("chunks_with_faces", 0) == 0 and np.array_equal(stranger, base)
        assert pipe.flash.runner.__dict__.get("_project_lq_chunk") is None


def test_dataset_and_smoke_train():
    if not HAS_FLASH:
        print("skip: FLASH_ROOT not found")
        return
    from facehint.data.dataset import FaceHintClips, collate
    from facehint.testing import make_synthetic_cache, make_synthetic_dataset

    with tempfile.TemporaryDirectory() as tmp:
        data_root, csv_path, truth = make_synthetic_dataset(Path(tmp) / "data")
        cache = make_synthetic_cache(data_root, csv_path, truth, Path(tmp) / "cache")
        ds = FaceHintClips(data_root, cache, "train", crop_sizes=(128,), face_px=(48, 96), neg_prob=0.5)
        batch = collate([ds[0]])
        assert batch["lq"].shape == (1, 3, 17, 128, 128) and batch["tok_cov"].shape == (1, 4, 8, 8)
        assert batch["tok_cov"].max() > 0.5 and batch["ref"][0]["hq"].shape[0] == 3
        val = FaceHintClips(data_root, cache, "val", train=False, crop_sizes=(128,), face_px=(48, 96),
                            with_negative=True)
        a, b = val[0], val[0]
        assert np.array_equal(a["lq"], b["lq"]), "validation samples must be deterministic"
        import train

        common = ["--data-root", str(data_root), "--cache", str(cache), "--flash-root", FLASH_ROOT, "--smoke-tiny",
                  "--workers", "0", "--crop-sizes", "128", "--face-px", "48,96", "--val-items", "2",
                  "--log-every", "1", "--dim", "32", "--heads", "4", "--layers", "1", "--extra-blocks", "2",
                  "--out", f"{tmp}/ckpt", "--runlog-dir", f"{tmp}/runlogs"]

        def run(*extra):
            train.Trainer(train.parse(common + list(extra))).train()

        run("--stage", "cond", "--max-steps", "2", "--val-every", "2", "--save-every", "2", "--run-name", "cond")
        assert (Path(tmp) / "ckpt/cond/last.pt").is_file()
        run("--stage", "e2e", "--max-steps", "3", "--val-every", "3", "--save-every", "3", "--grad-accum", "2",
            "--neg-prob", "0.5", "--init", f"{tmp}/ckpt/cond/last.pt", "--run-name", "e2e")
        state = torch.load(Path(tmp) / "ckpt/e2e/last.pt", weights_only=False)
        assert state["step"] == 3 and state["adapter_config"]["extra_blocks"] == [2]
        assert state["train_args"]["geometry"] == "affine5", "geometry must follow the prepared cache"
        run("--stage", "e2e", "--max-steps", "4", "--val-every", "100", "--save-every", "100", "--resume", "auto",
            "--run-name", "e2e")
        assert torch.load(Path(tmp) / "ckpt/e2e/last.pt", weights_only=False)["step"] == 4
        runlog = (Path(tmp) / "runlogs/e2e/RUNLOG.md").read_text()
        assert "完成" in runlog and "验证" in runlog
        assert "| 3 | face_psnr" in runlog and "| 4 | face_psnr" in runlog, "resume must keep the run history"
        assert "重启 1 次" in runlog
        assert (Path(tmp) / "runlogs/e2e/images/val_0.jpg").is_file()
        print(runlog[:1200])

        import test as tester

        tester.main(["--checkpoint", f"{tmp}/ckpt/e2e/last.pt", "--data-root", str(data_root), "--cache", str(cache),
                     "--flash-root", FLASH_ROOT, "--smoke-tiny", "--crop-size", "128", "--face-px", "56,96",
                     "--out", f"{tmp}/results", "--runlog-dir", f"{tmp}/runlogs", "--run-name", "test", "--strips", "2"])
        summary = json.loads((Path(tmp) / "results/test/summary_crop.json").read_text())
        assert summary["step"] == 4 and summary["summary"]["all"]["n"] >= 3, summary["summary"]["all"]
        assert "base/face_psnr" in summary["summary"]["all"] and "ours/gate" in summary["summary"]["all"]
        print((Path(tmp) / "results/test/summary_crop.md").read_text()[:1500])
        test_log = (Path(tmp) / "runlogs/test/RUNLOG.md").read_text()
        assert "## 测试" in test_log and "crop:all" in test_log

        import facehint.pipeline as pipeline_mod

        real_analyzer = pipeline_mod.FaceAnalyzer
        pipeline_mod.FaceAnalyzer = _ColorFaceAnalyzer
        try:
            tester.main(["--checkpoint", f"{tmp}/ckpt/e2e/last.pt", "--data-root", str(data_root), "--cache", str(cache),
                         "--csv", str(csv_path), "--flash-root", FLASH_ROOT, "--smoke-tiny", "--mode", "full",
                         "--split", "train", "--full-frames", "21", "--out", f"{tmp}/results", "--runlog-dir",
                         f"{tmp}/runlogs", "--run-name", "testfull", "--strips", "1", "--no-lpips"])
        finally:
            pipeline_mod.FaceAnalyzer = real_analyzer
        full = json.loads((Path(tmp) / "results/testfull/summary_full.json").read_text())["summary"]["all"]
        assert full["n"] == 3 and "ours/face_psnr_later" in full and "ours/gate" in full, full
        rows = list(csv.DictReader(open(Path(tmp) / "results/testfull/per_clip_full.csv")))
        assert all(float(r["ours_chunks_with_faces"]) > 0 for r in rows), rows
        assert all(r["wrong_identical"] == "True" for r in rows), "a wrong reference must be rejected by routing"

        import oracle

        oracle.main(["--data-root", str(data_root), "--cache", str(cache), "--flash-root", FLASH_ROOT, "--smoke-tiny",
                     "--split", "val", "--crop-size", "128", "--face-px", "64", "--items", "2", "--out", f"{tmp}/results",
                     "--runlog-dir", f"{tmp}/runlogs", "--run-name", "oracle", "--strips", "1"])
        osum = json.loads((Path(tmp) / "results/oracle/summary_oracle.json").read_text())["summary"]["all"]
        for c in oracle.CONDITIONS:
            assert f"{c}/face_psnr" in osum, c
        assert osum["cond_all/psnr"] != osum["base/psnr"], "C(GT) conditions must change the output"
        olog = (Path(tmp) / "runlogs/oracle/RUNLOG.md").read_text()
        assert "## Oracle 诊断" in olog and "cond_face" in olog


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"== {name}")
            fn()
    print("all tests passed")
