"""Our own failure classifier (tools/train_classifier.py), run in "watch only"
(shadow) mode: it scores every printing frame next to the Obico detector and
the score is logged and charted, but it never pauses or alerts.

The preprocessing mirrors train_classifier.load_img: the height-aware band of
the frame (rows 60 .. 420 + 7.52 * z, capped at 1000), letterboxed into
896x336, RGB, ImageNet-normalised. Output: probability of "failure".
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import ROI_MAX_Y, Z_PX_PER_MM, data_dir

log = logging.getLogger(__name__)

MODEL_PATH = data_dir() / "models" / "a1-failure-resnet18.onnx"
BAND = (60, 420)
SIZE = (896, 336)
SCALE = 896 / 1536
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ShadowModel:
    def __init__(self, path: Path = MODEL_PATH):
        import onnxruntime as ort
        self.path = Path(path)
        self.sess = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    @staticmethod
    def load() -> "ShadowModel | None":
        if not MODEL_PATH.exists():
            log.info("own model not found (%s) - watch-only scoring off", MODEL_PATH)
            return None
        try:
            return ShadowModel()
        except Exception as e:
            log.warning("own model couldn't load: %s - watch-only scoring off", e)
            return None

    def score(self, img_bgr: np.ndarray, z_mm: float | None) -> float:
        z = max(float(z_mm or 0.0), 0.0)
        y0, y1 = BAND[0], int(min(BAND[1] + Z_PX_PER_MM * z, ROI_MAX_Y))
        band = img_bgr[y0:y1]
        h, w = band.shape[:2]
        s = min(SCALE, SIZE[0] / w, SIZE[1] / h)
        band = cv2.resize(band, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        canvas[: band.shape[0], : band.shape[1]] = band
        x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
        logit = float(self.sess.run(None, {self.inp: x.transpose(2, 0, 1)[None]})[0].ravel()[0])
        return 1.0 / (1.0 + np.exp(-logit))
