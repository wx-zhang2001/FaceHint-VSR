"""Video / image I/O (RGB uint8)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_image(path) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def video_info(path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise IOError(f"cannot open video {path}")
        return dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=float(cap.get(cv2.CAP_PROP_FPS) or 24.0),
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def read_frames(path, start=0, count=None, step=1) -> list[np.ndarray]:
    """Decode frames [start, start+count) sequentially (exact, no keyframe seeking errors)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    frames = []
    try:
        if start > 0:
            # grab() skips without color conversion; much cheaper than read().
            for _ in range(start):
                if not cap.grab():
                    return frames
        index = 0
        while count is None or len(frames) < count:
            ok, bgr = cap.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        cap.release()
    return frames


def iter_frames(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class VideoWriter:
    """H.264 mp4 via imageio-ffmpeg when available, else OpenCV mp4v."""

    def __init__(self, path, fps=24.0, quality=8):
        self.path, self.fps, self.quality = Path(path), fps, quality
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._cv = None

    def write(self, frame: np.ndarray):
        if self._writer is None and self._cv is None:
            try:
                import imageio

                self._writer = imageio.get_writer(str(self.path), fps=self.fps, codec="libx264",
                                                  quality=self.quality, macro_block_size=1)
            except Exception:
                import cv2

                h, w = frame.shape[:2]
                self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if self._writer is not None:
            self._writer.append_data(frame)
        else:
            import cv2

            self._cv.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._writer is not None:
            self._writer.close()
        if self._cv is not None:
            self._cv.release()
