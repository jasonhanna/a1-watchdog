"""Label saved frames "normal" / "failure" by time, for training our own model.

Labels come only from when each failure was seen to start (and manual review
of the contact sheets) - never from Obico's model or its scores.

    python tools/build_dataset.py

Writes <data_dir>/dataset/labels.csv (path, run, time, layer, label) and
contact sheets <data_dir>/dataset/sheet-<run>-<label>.jpg to skim for mistakes.
Frames are referenced in place, not copied.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from watchdog.config import data_dir  # noqa: E402
from watchdog.jobfile import parse_gcode  # noqa: E402

D = data_dir()

# The job file (G-code) each run printed, for each frame's real Z height.
LOFTYO = D / "jobs" / "The Loftyo Figure_plate_1.gcode"

# Each run: frame sources, then (normal_until, failure_from) as HH:MM:SS.
# Frames between the two are "unsure" and left out.
# Frames from the printer's own recordings (tools/extract_ipcam.py), ~1 per second.
IPCAM = D / "ipcam-frames" / "20261216"

RUNS = {
    "run1": {"sources": [("recorder", D / "print-20261216-1905-the-loftyo-figure"),
                         ("guard", IPCAM, "1900", "1935")],
             "normal_until": "19:26:00", "failure_from": "19:26:40"},
    "run0": {"sources": [("guard", D / "guard" / "20261216-193722" / "frames", "2053", "2142"),
                         ("guard", IPCAM, "2050", "2145")],
             "normal_until": "00:00:00", "failure_from": "21:41:40"},   # dark until 21:41:40: only the lit end
    "run2": {"sources": [("guard", D / "guard" / "20261216-193722" / "frames", "2213", "2226"),
                         ("guard", D / "guard" / "20261216-222533" / "frames", "0000", "2359"),
                         ("guard", IPCAM, "2210", "2300")],
             "normal_until": "22:36:00", "failure_from": "22:44:00"},
    # 2026-12-17 morning: same figures re-sliced with a brim; printed all 171
    # layers with nothing loose (checked every 15 min). All normal.
    "run3": {"sources": [("guard", D / "guard" / "20261216-230133" / "frames", "0600", "1100")],
             "gcode": D / "jobs" / "20261217-morning" / "The_Loftyo_Figure_plate_1.gcode",
             "normal_until": "23:59:59", "failure_from": "99"},
    # Older prints from the printer's own recordings (no logs, no G-code): height
    # from the LED in each frame (extract_ipcam.py --no-log), times = video times.
    # Failure starts confirmed by Jason from frame strips.
    "p06": {"sources": [("guard", D / "ipcam-frames" / "p06", "0000", "2359")], "gcode": None,
            "normal_until": "08:44:00", "failure_from": "08:46:00"},   # 2 Aug, parts moved at 08:46
    "p16": {"sources": [("guard", D / "ipcam-frames" / "p16", "0000", "2359")], "gcode": None,
            "normal_until": "22:11:00", "failure_from": "22:13:00"},   # 12 Aug, pieces loose from ~22:13
    "p21": {"sources": [("guard", D / "ipcam-frames" / "p21", "0000", "2359")], "gcode": None,
            "normal_until": "20:34:00", "failure_from": "20:36:00"},   # 12 Dec, pieces loose from ~20:36
    # Good prints (Jason: everything not marked failed), 1-2 ten-minute videos each,
    # grouped three ways so leave-one-run-out tests on prints it never saw.
    "goodA": {"sources": [("guard", D / "ipcam-frames" / f"p{i:02d}", "0000", "2359") for i in (1, 2, 3, 4, 5)],
              "gcode": None, "normal_until": "23:59:59", "failure_from": "99"},
    "goodB": {"sources": [("guard", D / "ipcam-frames" / f"p{i:02d}", "0000", "2359") for i in (9, 10, 11, 12, 13)],
              "gcode": None, "normal_until": "23:59:59", "failure_from": "99"},
    "goodC": {"sources": [("guard", D / "ipcam-frames" / f"p{i:02d}", "0000", "2359") for i in (14, 15, 19, 22, 23)],
              "gcode": None, "normal_until": "23:59:59", "failure_from": "99"},
}
DARK = 35.0


def frames_for(src):
    if src[0] == "recorder":
        rows = list(csv.DictReader(open(src[1] / "frames.csv", encoding="utf-8")))
        for r in rows:
            if r["gcode_state"] == "RUNNING":   # paused frames (toolhead parked) would be a shortcut cue
                yield src[1] / r["file"], r["time"][11:], int(r["layer"] or 0)
    else:
        _, folder, lo, hi = src
        if not folder.exists():
            return
        for p in sorted(folder.glob("*.jpg")):
            m = re.match(r"(\d{2})(\d{2})(\d{2})-\d+-L(\d+)\.jpg", p.name)
            if m and lo <= p.name[:4] <= hi:
                yield p, f"{m[1]}:{m[2]}:{m[3]}", int(m[4])


def is_dark(path: Path) -> bool:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return img is None or float(img[: img.shape[0] * 45 // 100].mean()) < DARK


def main() -> int:
    out = D / "dataset"
    out.mkdir(exist_ok=True)
    rows, counts = [], {}
    jobs = {}
    for run, spec in RUNS.items():
        g = spec.get("gcode", LOFTYO)
        if g not in jobs:
            jobs[g] = parse_gcode(g) if g is not None and Path(g).exists() else None
        job = jobs[g]
        for src in spec["sources"]:
            for path, t, layer in frames_for(src):
                if layer < 1 or is_dark(path):
                    continue
                if t < spec["normal_until"]:
                    label = "normal"
                elif t >= spec["failure_from"]:
                    label = "failure"
                else:
                    continue  # unsure window around the onset
                z = job.height_at_layer(layer) if job else 0.2 * layer
                rows.append((str(path), run, t, layer, f"{z:.2f}", label))
                counts[(run, label)] = counts.get((run, label), 0) + 1
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "run", "time", "layer", "z", "label"])
        w.writerows(rows)
    for (run, label), n in sorted(counts.items()):
        print(f"{run:5s} {label:8s} {n:5d}")
        pick = [r for r in rows if r[1] == run and r[5] == label]
        pick = [pick[i] for i in np.linspace(0, len(pick) - 1, min(24, len(pick))).astype(int)]
        tiles = []
        for p, _, t, layer, _, _ in pick:
            im = cv2.resize(cv2.imread(p)[0:560], (480, 175))
            cv2.putText(im, f"{t} L{layer}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / f"sheet-{run}-{label}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(rows)} labelled frames -> {out / 'labels.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
