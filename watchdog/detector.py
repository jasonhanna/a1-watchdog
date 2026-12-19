"""Print-failure detector: runs an external spaghetti-detection model (ONNX) over
the watched area of each camera frame.

The model is NOT part of this repository. By default it is Obico's open-source
"failure detection" model (AGPL-3.0, (c) Obico / The Spaghetti Detective),
fetched at runtime from Obico's GitHub release into ~/.watchdog-models/obico/
(202 MB, checked by SHA-256). This code only feeds it images and reads its two
outputs; it contains none of Obico's code.

What the model looks like from the outside (inspected with onnxruntime):
    input  "input": float32 [1, 3, 416, 416]   (an RGB image scaled to 0..1)
    output "boxes": float32 [1, 845, 1, 4]     x1, y1, x2, y2 as fractions of the image
    output "confs": float32 [1, 845, 1]        one "failure" confidence per box
845 = 13 x 13 grid cells x 5 anchor boxes, so the YOLO-style decoding (sigmoids,
anchors, grid offsets) is already inside the graph. What's left is the usual
detector routine: keep boxes above a confidence threshold, scale them back to
pixels, and drop overlapping duplicates (non-maximum suppression).
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger(__name__)

DEFAULT_MODEL = Path.home() / ".watchdog-models" / "obico" / "model-weights-5a6b1be1fa.onnx"
MODEL_SHA256 = "0a6ebd8e30dbf6a450c50f9c0a5406f04ba7eb1c99fd5996e888c78bb383b9aa"
MODEL_URL = ("https://github.com/TheSpaghettiDetective/obico-server/releases/download/"
             "ml-models-2026-11-23/model-weights-5a6b1be1fa.onnx")

BOX_THRESH = 0.08  # per-box confidence kept (the thresholds below were tuned with it)
NMS_THRESH = 0.45  # boxes overlapping a stronger one by more than this IoU are dropped


@dataclass
class Detection:
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels


def ensure_model(path: Path = DEFAULT_MODEL, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> Path:
    """Download the model once if it isn't there yet, and check its hash."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    log.warning("downloading the failure-detection model (202 MB, AGPL-3.0, not part of this repo): %s", url)
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"model download failed its SHA-256 check ({h.hexdigest()})")
    tmp.replace(path)
    return path


class FailureDetector:
    def __init__(self, model_path: str | Path | None = None, use_gpu: bool = False,
                 download: bool = True):
        path = Path(model_path or os.environ.get("WATCHDOG_MODEL") or DEFAULT_MODEL)
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Model not found at {path}. It downloads from {MODEL_URL}")
            path = ensure_model(path)
        providers = (["CUDAExecutionProvider"] if use_gpu else []) + ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = (int(inp.shape[3]), int(inp.shape[2]))   # (w, h) = 416, 416
        self.output_names = [o.name for o in self.session.get_outputs()]

    def detect(self, image_bgr: np.ndarray, thresh: float = BOX_THRESH,
               roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        """Detect failures. With roi=(x1,y1,x2,y2), only that region is scored,
        split into overlapping square tiles so small prints keep their detail
        (each tile is resized to the model input instead of the whole frame).
        Boxes are returned in full-image pixels."""
        h, w = image_bgr.shape[:2]
        dets: list[Detection] = []
        for (tx1, ty1, tx2, ty2) in tiles_for(w, h, roi):
            for d in self._detect_region(image_bgr[ty1:ty2, tx1:tx2], thresh):
                x1, y1, x2, y2 = d.box
                dets.append(Detection(d.conf, (x1 + tx1, y1 + ty1, x2 + tx1, y2 + ty1)))
        if len(dets) <= 1:
            return dets
        keep = non_max_suppression([d.box for d in dets], [d.conf for d in dets], NMS_THRESH)
        return [dets[i] for i in keep]

    def _detect_region(self, region_bgr: np.ndarray, thresh: float) -> list[Detection]:
        """Run the model on one image region; boxes in that region's pixels."""
        rh, rw = region_bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(region_bgr, self.size), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = dict(zip(self.output_names, self.session.run(None, {self.input_name: x})))
        boxes = out["boxes"].reshape(-1, 4)
        confs = out["confs"].reshape(-1)
        idx = np.flatnonzero(confs >= thresh)
        if idx.size == 0:
            return []
        scale = np.array([rw, rh, rw, rh], np.float32)
        px = np.clip(boxes[idx] * scale, 0, scale)          # fractions -> pixels, inside the region
        keep = non_max_suppression(px, confs[idx], NMS_THRESH)
        return [Detection(float(confs[idx][i]), tuple(int(v) for v in px[i])) for i in keep]

    def detect_jpeg(self, jpeg: bytes, thresh: float = BOX_THRESH,
                    roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode JPEG")
        return self.detect(img, thresh, roi)


def non_max_suppression(boxes, scores, iou_limit: float) -> list[int]:
    """Indices of the boxes to keep, strongest first: a box is dropped when it
    overlaps an already-kept box by more than iou_limit (intersection / union)."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    s = np.asarray(scores, np.float32).reshape(-1)
    area = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    remaining = list(np.argsort(-s, kind="stable"))
    keep: list[int] = []
    while remaining:
        best = remaining.pop(0)
        keep.append(int(best))
        if not remaining:
            break
        rest = np.array(remaining)
        iw = np.clip(np.minimum(b[best, 2], b[rest, 2]) - np.maximum(b[best, 0], b[rest, 0]), 0, None)
        ih = np.clip(np.minimum(b[best, 3], b[rest, 3]) - np.maximum(b[best, 1], b[rest, 1]), 0, None)
        inter = iw * ih
        iou = inter / np.maximum(area[best] + area[rest] - inter, 1e-9)
        remaining = [r for r, o in zip(remaining, iou) if o <= iou_limit]
    return keep


TILE_SIDE = 560   # tile size the thresholds were tuned on (the Z=0 area's height)


def tiles_for(w: int, h: int, roi: tuple[int, int, int, int] | None,
              overlap: float = 0.15, side: int | None = TILE_SIDE) -> list[tuple[int, int, int, int]]:
    """Square tiles of a fixed size covering the roi (clipped to the image).
    Keeping the tile size fixed matters: scores depend on how big things look in
    a tile, so a taller area (print height grows) gets more rows of the same
    tiles instead of bigger tiles. None roi = whole frame as one tile."""
    if roi is None:
        return [(0, 0, w, h)]
    x1, y1, x2, y2 = max(0, roi[0]), max(0, roi[1]), min(w, roi[2]), min(h, roi[3])
    rw, rh = x2 - x1, y2 - y1
    if rw <= 0 or rh <= 0:
        raise ValueError(f"roi {roi} is outside the {w}x{h} frame")
    side = min(side or min(rw, rh), rw, rh)

    def spans(lo, length):
        n = max(1, int(np.ceil((length - side * overlap) / (side * (1 - overlap)))))
        if n == 1 or length <= side + 40:     # < ~5 mm of growth: keep one row
            return [(lo, lo + side)]
        step = (length - side) / (n - 1)
        return [(int(lo + i * step), int(lo + i * step) + side) for i in range(n)]

    return [(a, b, c, d) for (b, d) in spans(y1, rh) for (a, c) in spans(x1, rw)]


def frame_score(dets: list[Detection]) -> float:
    """Per-frame failure score: the sum of the box confidences."""
    return float(sum(d.conf for d in dets))


def draw(image_bgr: np.ndarray, dets: list[Detection], label: str = "",
         roi: tuple[int, int, int, int] | None = None, show_tiles: bool = False) -> np.ndarray:
    out = image_bgr.copy()
    if roi is not None:
        h, w = out.shape[:2]
        if show_tiles:
            for i, (a, b, c, d) in enumerate(tiles_for(w, h, roi)):
                col = [(255, 200, 0), (255, 0, 200), (0, 255, 255), (200, 255, 0)][i % 4]
                cv2.rectangle(out, (a + 4 * i, b + 4 * i), (c - 4 * i, d - 4 * i), col, 2)
        # dim everything outside the roi
        mask = np.zeros(out.shape[:2], np.uint8)
        mask[roi[1]:roi[3], roi[0]:roi[2]] = 1
        out[mask == 0] = (out[mask == 0] * 0.35).astype(np.uint8)
        cv2.rectangle(out, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), (0, 255, 0), 3)
    for d in dets:
        x1, y1, x2, y2 = d.box
        color = (0, 0, 255) if d.conf >= 0.3 else (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(out, f"{d.conf:.2f}", (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    if label:
        cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(out, label, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return out
