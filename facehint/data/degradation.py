"""RealBasicVSR-style clip degradation (the LR synthesis used by FlashVSR / FlashVSR+).

Order: blur -> resize -> noise -> JPEG -> video codec -> [p=0.8] blur -> resize -> noise
-> JPEG -> shuffle{video codec, (resize to HR/4 + [p=0.8] sinc)} -> quantize.
Every random choice is drawn once per clip; blur / noise / JPEG strengths drift
slowly from frame to frame (the RealBasicVSR *_step parameters). The parameters
are a plain dict, so the same degradation can be replayed on a reference photo.
The LR result is upsampled back to HR with PIL bicubic (FlashVSR+ stream input).
"""
from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import _basicsr_kernels as K

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/degradation_realbasicvsr.json"
_INTERP = {"bilinear": 1, "area": 3, "bicubic": 2}   # cv2 INTER_LINEAR / INTER_AREA / INTER_CUBIC


def _walk(rng, start, step, lo, hi, n):
    out = [float(start)]
    for _ in range(n - 1):
        out.append(float(np.clip(out[-1] + rng.uniform(-step, step), lo, hi)))
    return out


class RealBasicVSRDegradation:
    def __init__(self, config_path=None, scale=4):
        with open(config_path or DEFAULT_CONFIG) as f:
            self.cfg = json.load(f)
        self.scale = scale
        self._codec_backend = None

    # ------------------------------------------------------------ sampling
    def _blur(self, rng, key, n, sinc_only=False):
        cfg, steps = self.cfg[key] if key != "final" else self.cfg["final_sinc"], self.cfg["blur_steps"]
        if rng.uniform() >= cfg["prob"]:
            return None
        size = int(rng.choice(self.cfg["kernel_sizes"]))
        kind = "sinc" if sinc_only else str(rng.choice(self.cfg["kernel_list"], p=self.cfg["kernel_prob"]))
        if kind == "sinc":
            lo = cfg["omega"][0] if (sinc_only or size < 13) else math.pi / 5
            omega = _walk(rng, rng.uniform(lo, cfg["omega"][1]), steps["omega"], lo, cfg["omega"][1], n)
            return dict(kind=kind, size=size, omega=omega)
        lo, hi = cfg["sigma"]
        sx = _walk(rng, rng.uniform(lo, hi), steps["sigma"], lo, hi, n)
        iso = kind in ("iso", "generalized_iso", "plateau_iso")
        sy = sx if iso else _walk(rng, rng.uniform(lo, hi), steps["sigma"], lo, hi, n)
        angle = [0.0] * n if iso else _walk(rng, rng.uniform(-math.pi, math.pi), steps["angle"], -math.pi, math.pi, n)
        out = dict(kind=kind, size=size, sx=sx, sy=sy, angle=angle)
        if kind.startswith("generalized"):
            b = cfg["beta_gaussian"]
            out["beta"] = _walk(rng, rng.uniform(*b), steps["beta_gaussian"], b[0], b[1], n)
        elif kind.startswith("plateau"):
            b = cfg["beta_plateau"]
            out["beta"] = _walk(rng, rng.uniform(*b), steps["beta_plateau"], b[0], b[1], n)
        return out

    def _resize(self, rng, key):
        cfg = self.cfg[key]
        mode = rng.choice(["up", "down", "keep"], p=cfg["mode_prob"])
        lo, hi = cfg["scale"]
        scale = rng.uniform(1, hi) if mode == "up" else rng.uniform(lo, 1) if mode == "down" else 1.0
        return dict(scale=float(scale), interp=str(rng.choice(self.cfg["resize_opts"])))

    def _noise(self, rng, key, n):
        cfg, steps = self.cfg[key], self.cfg["noise_steps"]
        gray = bool(rng.uniform() < cfg["gray_prob"])
        if rng.uniform() < cfg["gaussian_prob"]:
            lo, hi = cfg["gaussian_sigma"]
            return dict(kind="gaussian", gray=gray,
                        strength=_walk(rng, rng.uniform(lo, hi), steps["gaussian_sigma"], lo, hi, n))
        lo, hi = cfg["poisson_scale"]
        return dict(kind="poisson", gray=gray,
                    strength=_walk(rng, rng.uniform(lo, hi), steps["poisson_scale"], lo, hi, n))

    def _jpeg(self, rng, key, n):
        lo, hi = self.cfg[key]["quality"]
        return _walk(rng, rng.uniform(lo, hi), self.cfg[key]["step"], lo, hi, n)

    def _video(self, rng):
        cfg = self.cfg["video_compression"]
        return dict(codec=str(rng.choice(cfg["codecs"], p=cfg["codec_prob"])),
                    bitrate=float(rng.uniform(*cfg["bitrate"])))

    def sample(self, rng: np.random.Generator, num_frames: int) -> dict:
        n = num_frames
        return dict(
            profile=self.cfg["profile"], frames=n,
            blur1=self._blur(rng, "blur1", n), resize1=self._resize(rng, "resize1"),
            noise1=self._noise(rng, "noise1", n), jpeg1=self._jpeg(rng, "jpeg1", n), video1=self._video(rng),
            blur2=self._blur(rng, "blur2", n), resize2=self._resize(rng, "resize2"),
            noise2=self._noise(rng, "noise2", n), jpeg2=self._jpeg(rng, "jpeg2", n),
            final_order=str(rng.choice(["video_first", "resize_first"])),
            final_interp=str(rng.choice(self.cfg["resize_opts"])),
            final_sinc=self._blur(rng, "final", n, sinc_only=True), video2=self._video(rng),
            noise_seed=int(rng.integers(0, 2**31 - 1)))

    # ----------------------------------------------------------- operators
    @staticmethod
    def _kernel(spec, t):
        t = min(t, len(spec.get("omega", spec.get("sx", [0]))) - 1)
        size, kind = spec["size"], spec["kind"]
        if kind == "sinc":
            kernel = K.circular_lowpass_kernel(spec["omega"][t], size, pad_to=21)
        else:
            iso = kind.endswith("iso") and not kind.endswith("aniso")
            args = (size, spec["sx"][t], spec["sy"][t], spec["angle"][t])
            if kind in ("iso", "aniso"):
                kernel = K.bivariate_Gaussian(*args, isotropic=iso)
            elif kind.startswith("generalized"):
                kernel = K.bivariate_generalized_Gaussian(*args, spec["beta"][t], isotropic=iso)
            else:
                kernel = K.bivariate_plateau(*args, spec["beta"][t], isotropic=iso)
        return (kernel / kernel.sum()).astype(np.float32)

    def _apply_blur(self, frames, spec):
        import cv2

        if spec is None:
            return frames
        return [cv2.filter2D(f, -1, self._kernel(spec, t), borderType=cv2.BORDER_REFLECT_101)
                for t, f in enumerate(frames)]

    @staticmethod
    def _resize_to(frames, size_hw, interp):
        import cv2

        h, w = size_hw
        if frames[0].shape[:2] == (h, w):
            return frames
        return [cv2.resize(f, (w, h), interpolation=_INTERP[interp]) for f in frames]

    @staticmethod
    def _even(v):
        return max(16, int(round(v / 2)) * 2)

    def _apply_noise(self, frames, spec, rng):
        out = []
        for t, f in enumerate(frames):
            s = spec["strength"][min(t, len(spec["strength"]) - 1)]
            if spec["kind"] == "gaussian":
                shape = f.shape[:2] + (1,) if spec["gray"] else f.shape
                noise = rng.standard_normal(shape).astype(np.float32) * (s / 255.0)
            else:
                img = np.clip(f, 0, 1)
                if spec["gray"]:
                    img = (img @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
                img = np.round(img * 255) / 255
                vals = 2 ** np.ceil(np.log2(max(len(np.unique(img)), 2)))
                noise = (rng.poisson(img * vals).astype(np.float32) / vals - img) * s
            out.append(np.clip(f + noise, 0, 1).astype(np.float32))
        return out

    @staticmethod
    def _apply_jpeg(frames, qualities):
        import cv2

        out = []
        for t, f in enumerate(frames):
            q = int(round(qualities[min(t, len(qualities) - 1)]))
            u8 = np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
            dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            out.append(dec.astype(np.float32) / 255)
        return out

    def _apply_video(self, frames, spec, hr_area):
        cfg = self.cfg["video_compression"]
        bitrate = spec["bitrate"] * (hr_area / cfg["reference_hr_area"] if cfg["bitrate_area_norm"] else 1)
        u8 = [np.clip(np.round(f * 255), 0, 255).astype(np.uint8) for f in frames]
        h, w = u8[0].shape[:2]
        if h % 2 or w % 2:
            u8 = [np.pad(f, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge") for f in u8]
        try:
            decoded = self._codec_av(u8, spec["codec"], int(bitrate), cfg["fps"])
        except Exception:
            decoded = self._codec_ffmpeg(u8, spec["codec"], int(bitrate), cfg["fps"])
        if decoded is None or len(decoded) != len(u8):
            spec["skipped"] = True
            return frames
        return [d[:h, :w].astype(np.float32) / 255 for d in decoded]

    @staticmethod
    def _codec_av(frames, codec, bitrate, fps):
        import av

        buf = io.BytesIO()
        with av.open(buf, "w", "mp4") as container:
            stream = container.add_stream(codec, rate=fps)
            stream.height, stream.width = frames[0].shape[:2]
            stream.pix_fmt = "yuv420p"
            stream.bit_rate = bitrate
            for f in frames:
                frame = av.VideoFrame.from_ndarray(f, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        buf.seek(0)
        with av.open(buf, "r", "mp4") as container:
            return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]

    @staticmethod
    def _codec_ffmpeg(frames, codec, bitrate, fps):
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
        h, w = frames[0].shape[:2]
        encoder = {"h264": "libx264"}.get(codec, codec)
        raw = b"".join(f.tobytes() for f in frames)
        try:
            enc = subprocess.run([exe, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                  "-r", str(fps), "-i", "-", "-c:v", encoder, "-b:v", str(bitrate),
                                  "-pix_fmt", "yuv420p", "-f", "matroska", "-"],
                                 input=raw, capture_output=True, check=True, timeout=120).stdout
            dec = subprocess.run([exe, "-loglevel", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 input=enc, capture_output=True, check=True, timeout=120).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        arr = np.frombuffer(dec, np.uint8)
        if arr.size != len(frames) * h * w * 3:
            return None
        return list(arr.reshape(len(frames), h, w, 3))

    # ----------------------------------------------------------------- API
    def __call__(self, frames_u8, params=None, rng=None):
        """frames_u8: [T,H,W,3] uint8 HR (H, W divisible by scale) -> (LR uint8 [T,H/s,W/s,3], params)."""
        frames_u8 = np.asarray(frames_u8)
        t, h, w = frames_u8.shape[:3]
        if h % self.scale or w % self.scale:
            raise ValueError("HR size must be divisible by the SR scale")
        if params is None:
            params = self.sample(rng if rng is not None else np.random.default_rng(), t)
        params = json.loads(json.dumps(params))   # never mutate the caller's copy
        noise_rng = np.random.default_rng(params["noise_seed"])
        x = [f.astype(np.float32) / 255 for f in frames_u8]
        area = h * w
        x = self._apply_blur(x, params["blur1"])
        s1 = params["resize1"]
        x = self._resize_to(x, (self._even(h * s1["scale"]), self._even(w * s1["scale"])), s1["interp"])
        x = self._apply_noise(x, params["noise1"], noise_rng)
        x = self._apply_jpeg(x, params["jpeg1"])
        x = self._apply_video(x, params["video1"], area)
        x = self._apply_blur(x, params["blur2"])
        s2 = params["resize2"]
        x = self._resize_to(x, (self._even(h / self.scale * s2["scale"]), self._even(w / self.scale * s2["scale"])),
                            s2["interp"])
        x = self._apply_noise(x, params["noise2"], noise_rng)
        x = self._apply_jpeg(x, params["jpeg2"])
        target = (h // self.scale, w // self.scale)

        def final_resize(v):
            return self._apply_blur(self._resize_to(v, target, params["final_interp"]), params["final_sinc"])

        if params["final_order"] == "video_first":
            x = final_resize(self._apply_video(x, params["video2"], area))
        else:
            x = self._apply_video(final_resize(x), params["video2"], area)
        lr = np.stack([np.clip(np.round(f * 255), 0, 255).astype(np.uint8) for f in x])
        return lr, params

    @staticmethod
    def upsample(lr_u8, hr_hw):
        """PIL bicubic LR -> HR, as FlashVSR+ stream preprocessing does."""
        from PIL import Image

        h, w = hr_hw
        return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.BICUBIC)) for f in lr_u8])

    def preset(self, level="medium", num_frames=1) -> dict:
        """Fixed, deterministic degradation used for reference keys at inference."""
        levels = {"light": (0.6, 0.6, 2, 90), "medium": (1.2, 0.8, 5, 70), "heavy": (2.0, 1.2, 10, 45)}
        s1, s2, noise, q = levels[level]
        n = num_frames
        return dict(profile=f"preset_{level}", frames=n,
                    blur1=dict(kind="iso", size=21, sx=[s1] * n, sy=[s1] * n, angle=[0.0] * n),
                    resize1=dict(scale=0.5, interp="area"),
                    noise1=dict(kind="gaussian", gray=False, strength=[float(noise)] * n),
                    jpeg1=[float(q)] * n, video1=dict(codec="libx264", bitrate=50000.0),
                    blur2=dict(kind="iso", size=21, sx=[s2] * n, sy=[s2] * n, angle=[0.0] * n),
                    resize2=dict(scale=1.0, interp="area"),
                    noise2=dict(kind="gaussian", gray=False, strength=[float(noise) / 2] * n),
                    jpeg2=[float(q)] * n, final_order="resize_first", final_interp="area",
                    final_sinc=None, video2=dict(codec="libx264", bitrate=50000.0), noise_seed=0)
