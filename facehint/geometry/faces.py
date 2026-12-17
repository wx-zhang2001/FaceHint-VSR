"""Face detection (SCRFD det_10g), identity embedding (ArcFace w600k_r50), tracking, routing.

ONNX assets: <weights_root>/insightface_models/models/buffalo_l/{det_10g,w600k_r50}.onnx
(the same files used by TIGER / face-vsr). All images are RGB uint8.
SCRFD decoding and the 5-point similarity follow the FaceRoPE-FlashVSR implementation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ARCFACE_TEMPLATE = np.array([(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
                             (41.5493, 92.3655), (70.7299, 92.2041)], dtype=np.float32)
FLIP_ORDER = [1, 0, 2, 4, 3]  # landmark order after a horizontal flip


def decode_scrfd(outputs, side, threshold=0.5, iou_limit=0.4):
    if len(outputs) != 9:
        raise ValueError("Expected det_10g with 3 score, 3 box and 3 keypoint outputs")
    levels = []
    for level, stride in enumerate((8, 16, 32)):
        scores = outputs[level].reshape(-1)
        n = side // stride
        if scores.size != 2 * n * n:
            raise ValueError("Unexpected detector anchor grid")
        keep = np.flatnonzero(scores >= threshold)
        if not keep.size:
            continue
        row, col = np.divmod(keep // 2, n)
        center = np.column_stack([col, row]).astype(np.float32) * stride
        offsets = outputs[level + 3].reshape(-1, 4)[keep] * stride
        points = outputs[level + 6].reshape(-1, 5, 2)[keep] * stride + center[:, None]
        levels.append(np.column_stack([center - offsets[:, :2], center + offsets[:, 2:],
                                       scores[keep], points.reshape(-1, 10)]))
    if not levels:
        return []
    rows = np.concatenate(levels)
    rows = rows[np.isfinite(rows).all(1) & (rows[:, 2:4] > rows[:, :2]).all(1)]
    area = np.prod(rows[:, 2:4] - rows[:, :2], axis=1)
    order = np.argsort(-rows[:, 4])
    faces = []
    while len(order):
        idx, order = order[0], order[1:]
        box = rows[idx]
        faces.append(dict(bbox=box[:4].copy(), score=float(box[4]), kps=box[5:].reshape(5, 2).copy()))
        lo = np.maximum(rows[order, :2], box[:2])
        hi = np.minimum(rows[order, 2:4], box[2:4])
        overlap = np.maximum(hi - lo, 0).prod(1)
        order = order[overlap <= iou_limit * (area[idx] + area[order] - overlap)]
    return faces


def similarity(src, dst):
    """Least-squares similarity (no reflection) mapping src points to dst points, 2x3."""
    x, y = np.asarray(src, dtype=np.float64).T
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    system = np.vstack([np.column_stack([x, -y, ones, zeros]), np.column_stack([y, x, zeros, ones])])
    pars, _, rank, _ = np.linalg.lstsq(system, np.asarray(dst, dtype=np.float64).T.flatten(), rcond=None)
    if rank < 4 or not np.isfinite(pars).all():
        raise ValueError("Degenerate landmarks")
    a, b, tx, ty = pars
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:4], b[2:4])
    inter = float(np.prod(np.maximum(hi - lo, 0)))
    union = float(np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2]) - inter)
    return inter / max(union, 1e-6)


class FaceAnalyzer:
    def __init__(self, weights_root, side=640, device="cpu", det_threshold=0.5):
        import onnxruntime as ort

        folder = Path(weights_root) / "insightface_models/models/buffalo_l"
        if not folder.is_dir():
            raise FileNotFoundError(f"buffalo_l ONNX folder not found: {folder}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if str(device).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            index = int(str(device).split(":")[1]) if ":" in str(device) else 0
            providers = [("CUDAExecutionProvider", {"device_id": index}), "CPUExecutionProvider"]

        def load(name):
            return ort.InferenceSession(str(folder / name), sess_options=options, providers=providers)

        self.det, self.rec = load("det_10g.onnx"), load("w600k_r50.onnx")
        shape = self.det.get_inputs()[0].shape[-2:]
        if all(isinstance(v, int) and v > 0 for v in shape):
            side = shape[0]
        self.side, self.threshold = side, det_threshold
        try:
            import onnx

            graph = onnx.load(str(folder / "w600k_r50.onnx"), load_external_data=False).graph
            ops = {node.op_type for node in list(graph.node)[:8]}
            self.embedded_norm = "Sub" in ops and bool(ops & {"Mul", "Div"})
        except ImportError:
            self.embedded_norm = False

    @staticmethod
    def _run(session, images, center, scale):
        x = (np.asarray(images, dtype=np.float32) - center) / scale
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        return session.run(None, {session.get_inputs()[0].name: x})

    def detect(self, rgb, fallback_threshold=None) -> list[dict]:
        """Detect RGB faces; optionally retry decoding only when the normal threshold finds none.

        The fallback does not run ONNX again and is intended for reference portraits, whose
        SCRFD confidence can be low despite an accurate box. Video callers keep the strict
        default threshold unless they explicitly request a fallback.
        """
        import cv2

        h, w = rgb.shape[:2]
        gain = self.side / max(h, w)
        nw, nh = max(1, round(gain * w)), max(1, round(gain * h))
        canvas = np.zeros((self.side, self.side, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if gain < 1 else cv2.INTER_LINEAR)
        outputs = [o[0] if o.ndim == 3 else o for o in self._run(self.det, canvas[None], 127.5, 128.0)]
        faces = decode_scrfd(outputs, self.side, self.threshold)
        if not faces and fallback_threshold is not None:
            if not 0 < fallback_threshold < self.threshold:
                raise ValueError("fallback_threshold must be positive and below det_threshold")
            faces = decode_scrfd(outputs, self.side, fallback_threshold)
        factors = np.array([w / nw, h / nh], dtype=np.float32)
        for face in faces:
            face["bbox"] = face["bbox"] * np.tile(factors, 2)
            face["kps"] = face["kps"] * factors
        return faces

    def embed(self, rgb, kps_list) -> np.ndarray:
        """ArcFace embeddings [N,512] (L2-normalized) for faces given by 5-point landmarks."""
        import cv2

        if not len(kps_list):
            return np.zeros((0, 512), dtype=np.float32)
        crops = [cv2.warpAffine(rgb, similarity(k, ARCFACE_TEMPLATE), (112, 112), borderValue=0.0)
                 for k in kps_list]
        norm = (0.0, 1.0) if self.embedded_norm else (127.5, 127.5)
        feats = self._run(self.rec, np.stack(crops), *norm)[0].reshape(len(crops), -1)
        return feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-8)


class FaceTracker:
    """Greedy IoU tracker with track-level identity voting over reference embeddings."""

    def __init__(self, ref_embeddings: np.ndarray, iou_threshold=0.3, max_age=8, id_threshold=0.3,
                 id_margin=0.05, min_votes=2):
        self.refs = np.asarray(ref_embeddings, dtype=np.float32).reshape(-1, 512)
        self.iou_threshold, self.max_age = iou_threshold, max_age
        self.id_threshold, self.id_margin, self.min_votes = id_threshold, id_margin, min_votes
        self.tracks: list[dict] = []
        self.next_id = 0

    def update(self, frame_index: int, faces: list[dict], embeddings: np.ndarray | None) -> list[dict]:
        """Returns faces annotated with 'track' and 'identity' (-1 = unknown / no reference)."""
        alive = [t for t in self.tracks if frame_index - t["last"] <= self.max_age]
        pairs = sorted(((iou(t["box"], f["bbox"]), ti, fi) for ti, t in enumerate(alive)
                        for fi, f in enumerate(faces)), reverse=True)
        used_t, used_f, assign = set(), set(), {}
        for score, ti, fi in pairs:
            if score < self.iou_threshold or ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            assign[fi] = alive[ti]
        for fi, face in enumerate(faces):
            track = assign.get(fi)
            if track is None:
                track = dict(id=self.next_id, votes=np.zeros(len(self.refs)), count=0, identity=-1)
                self.next_id += 1
                alive.append(track)
            track["box"], track["last"] = face["bbox"], frame_index
            if embeddings is not None and len(self.refs):
                track["votes"] = track["votes"] + embeddings[fi] @ self.refs.T
                track["count"] += 1
                track["identity"] = self._decide(track)
            face["track"], face["identity"] = track["id"], track["identity"]
        self.tracks = alive
        return faces

    def _decide(self, track) -> int:
        if track["count"] < 1:
            return -1
        mean = track["votes"] / track["count"]
        order = np.argsort(-mean)
        best = mean[order[0]]
        second = mean[order[1]] if len(order) > 1 else -1.0
        if best < self.id_threshold or best - second < self.id_margin:
            return -1
        if track["count"] < self.min_votes and best < self.id_threshold + 0.15:
            return -1
        return int(order[0])
