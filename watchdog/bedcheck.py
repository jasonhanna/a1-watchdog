"""'Is the bed clear?' check: compare a frame of the parked bed to a reference
photo of the empty plate.

When a print finishes or is stopped, the A1 parks the bed forward, so it sits in
the same place in the camera image every time. We:
  1. take the build-plate outline (fixed: the parked bed is always in the same place),
  2. align the new frame to the reference (small translation, ECC) and refuse
     to judge if it doesn't line up (bed elsewhere, hand in the way, ...),
  3. colour-difference the aligned frames inside the plate mask, after
     matching overall brightness, and report blobs big enough to be objects.
Warn-only: nothing here talks to the printer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import data_dir

REFERENCE_PATH = data_dir() / "bed-reference.jpg"


@dataclass
class BedCheckSettings:
    min_corr: float = 0.65        # ECC alignment quality needed to judge at all (parked: >=0.8, moving: <=0.58)
    max_shift: float = 30.0       # px; bigger = bed not in its parked position (parked: <=2 px)
    diff_thresh: float = 28.0     # Lab colour distance counted as "changed"
    min_area: int = 250           # px; smaller blobs ignored (dust, noise)


@dataclass
class BedCheckResult:
    verdict: str                  # "clear", "objects", "not_comparable"
    reason: str = ""
    corr: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)
    objects: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # x, y, w, h, area
    changed_fraction: float = 0.0


# Outline of the build plate with the bed parked (after a print finishes or is
# stopped), in pixels of the A1's 1536x1080 frame, inset from the edges.
# Override with [bed_check] plate = [[x, y], ...] in config.toml.
DEFAULT_PLATE = ((590, 338), (1325, 332), (1440, 490), (1460, 800), (140, 725), (200, 630), (440, 415))


def plate_mask(shape: tuple[int, ...], polygon=DEFAULT_PLATE) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, np.int32)], 1)
    if mask.sum() < 0.05 * mask.size:
        raise ValueError("bed_check plate polygon is too small")
    return mask


class BedChecker:
    def __init__(self, reference_bgr: np.ndarray, settings: BedCheckSettings | None = None,
                 plate=DEFAULT_PLATE):
        self.s = settings or BedCheckSettings()
        self.ref = reference_bgr
        self.mask = plate_mask(reference_bgr.shape, plate)
        self._ref_small = self._gray_small(reference_bgr)
        self._mask_small = cv2.resize(self.mask, (self._ref_small.shape[1], self._ref_small.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)

    @classmethod
    def load(cls, path: str | Path = REFERENCE_PATH, **kw) -> "BedChecker":
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"no bed reference at {path}; run: python -m watchdog bed-reference")
        return cls(img, **kw)

    @staticmethod
    def _gray_small(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

    def _align(self, img: np.ndarray) -> tuple[float, np.ndarray]:
        warp = np.eye(2, 3, dtype=np.float32)
        q = self._gray_small(img)
        # align on the plate plus its surroundings (edges carry the position)
        m = cv2.dilate(self._mask_small, np.ones((25, 25), np.uint8))
        try:
            corr, warp = cv2.findTransformECC(self._ref_small, q, warp, cv2.MOTION_TRANSLATION,
                                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5),
                                              m, 5)
        except cv2.error:
            return 0.0, warp
        warp[:, 2] *= 4.0  # back to full resolution
        return float(corr), warp

    def check(self, img: np.ndarray) -> BedCheckResult:
        if img.shape != self.ref.shape:
            return BedCheckResult("not_comparable", f"frame size {img.shape[:2]} != reference {self.ref.shape[:2]}")
        corr, warp = self._align(img)
        shift = (float(warp[0, 2]), float(warp[1, 2]))
        if corr < self.s.min_corr or max(abs(shift[0]), abs(shift[1])) > self.s.max_shift:
            return BedCheckResult("not_comparable",
                                  "bed isn't in its parked position (or the view is blocked)",
                                  corr, shift)
        h, w = img.shape[:2]
        aligned = cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        a = cv2.cvtColor(cv2.GaussianBlur(aligned, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        r = cv2.cvtColor(cv2.GaussianBlur(self.ref, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        m = self.mask.astype(bool)
        # match brightness/colour cast inside the plate (room lighting changes)
        for c in range(3):
            a[:, :, c] += r[:, :, c][m].mean() - a[:, :, c][m].mean()
        dist = np.sqrt(((a - r) ** 2).sum(axis=2))
        changed = ((dist > self.s.diff_thresh) & m).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(changed)
        objs = [tuple(int(v) for v in stats[i, :5]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= self.s.min_area]
        objs.sort(key=lambda o: -o[4])
        frac = float(changed.sum()) / float(m.sum())
        verdict = "objects" if objs else "clear"
        reason = f"{len(objs)} object(s) on the plate" if objs else "plate matches the empty reference"
        return BedCheckResult(verdict, reason, corr, shift, objs, frac)


def draw_result(img: np.ndarray, checker: BedChecker, res: BedCheckResult) -> np.ndarray:
    out = img.copy()
    cnts, _ = cv2.findContours(checker.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    for x, y, w, h, _ in res.objects:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    color = {"clear": (0, 160, 0), "objects": (0, 0, 220), "not_comparable": (0, 140, 255)}[res.verdict]
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), color, -1)
    cv2.putText(out, f"BED {res.verdict.upper()}: {res.reason}  (align {res.corr:.2f})", (10, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return out
