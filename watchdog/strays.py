"""'Stray parts' change signal: filament lying on bare plate away from the print.

In normal printing all filament on the plate belongs to one compact group (the
parts being printed). When parts break off they get dragged and end up as
separate pieces on bare plate. This module finds light blobs on the dark build
plate, groups the ones close together, and measures how much filament lies
outside the largest group ("stray area") - a number that stays ~0 while
printing normally and jumps when parts are knocked loose.

Works on the A1 built-in camera frame (1536x1080). No ML, ~5 ms per frame.
Also reports scene brightness so the guard can warn when it's too dark to see.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Region where the build plate surface is visible while printing (bed moves
# along Y, which mostly shifts it sideways in this view).
REGION = (0, 60, 1536, 470)   # x1, y1, x2, y2


@dataclass
class StrayResult:
    stray_area: int        # px of filament outside the main group
    main_area: int         # px in the main group (the print)
    n_groups: int
    brightness: float      # mean V of the frame region (0-255)
    too_dark: bool
    boxes: list            # stray group boxes (x, y, w, h) in frame px


def analyze(img_bgr: np.ndarray, dark_level: float = 35.0, group_px: int = 45,
            min_blob: int = 40) -> StrayResult:
    x1, y1, x2, y2 = REGION
    roi = img_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    brightness = float(v.mean())
    if brightness < dark_level:
        return StrayResult(0, 0, 0, brightness, True, [])
    # plate = large dark region
    vb = cv2.GaussianBlur(v, (0, 0), 3)
    plate = (vb < np.percentile(vb, 45)).astype(np.uint8)
    plate = cv2.morphologyEx(plate, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(plate)
    if n <= 1:
        return StrayResult(0, 0, 0, brightness, False, [])
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    plate = (lab == big).astype(np.uint8)
    # fill holes inside the plate (that's where parts are): hull-free fill
    filled = plate.copy()
    cnts, _ = cv2.findContours(plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    inside = cv2.erode(filled, np.ones((9, 9), np.uint8))
    # filament = clearly brighter than the local plate, inside the plate area
    local = cv2.medianBlur(np.clip(vb, 0, 255).astype(np.uint8), 31).astype(np.float32)
    fil = ((v - local > 28) & (inside > 0)).astype(np.uint8)
    fil = cv2.morphologyEx(fil, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(fil)
    keep = np.zeros_like(fil)
    for i in range(1, n2):
        a = st2[i, cv2.CC_STAT_AREA]
        if min_blob <= a <= 20000:
            keep[lab2 == i] = 1
    if keep.sum() == 0:
        return StrayResult(0, 0, 0, brightness, False, [])
    groups = cv2.dilate(keep, np.ones((group_px, group_px), np.uint8))
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(groups)
    areas = [(int((keep & (lab3 == i)).sum()), i) for i in range(1, n3)]
    areas.sort(reverse=True)
    main_area, main_id = areas[0]
    stray = [(a, i) for a, i in areas[1:] if a >= min_blob]
    boxes = []
    for a, i in stray:
        x, y, w, h = st3[i, :4]
        boxes.append((int(x + x1), int(y + y1), int(w), int(h)))
    return StrayResult(sum(a for a, _ in stray), main_area, len(areas), brightness, False, boxes)
