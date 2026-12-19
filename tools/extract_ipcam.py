"""Turn the printer's own camera recordings (/ipcam AVI files) into labelled
training frames, named like the watchdog's saved frames (HHMMSS-mmm-L<layer>.jpg).

The printer records MJPEG at 1.5-2 frames/s in ~10-minute files named
ipcam-record.YYYY-MM-DD_HH-MM-SS.N.avi. A frame's time is the file's start
plus its share of the file's length (end time from end-times.json). Layer and printer state
come from our own logs of the same print (recorder frames.csv and guard
scores.csv); frames with no RUNNING log entry within --match seconds are
skipped, so paused or idle stretches never become training data.

    python tools/extract_ipcam.py --shift-hours -13 --offset 6 --every 2
"""

from __future__ import annotations

import argparse
import bisect
import json
import csv
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from watchdog.config import data_dir  # noqa: E402

D = data_dir()
DARK = 35.0
NAME = re.compile(r"ipcam-record\.(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d+)\.avi$")


def video_start(p: Path) -> datetime:
    m = NAME.search(p.name)
    return datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S")


def load_log() -> list[tuple[datetime, str, int]]:
    """(time, state, layer) from every recorder / guard log we have."""
    rows = []
    for f in D.glob("print-*/frames.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            rows.append((datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S"), r["gcode_state"], int(r["layer"] or 0)))
    for f in (D / "guard").glob("*/scores.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            rows.append((datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S"), r["gcode_state"], int(r["layer"] or 0)))
    return sorted(rows)


# Print height from the image: the printer's green LED ring sits still while the
# camera rides up with Z, so the LED drops down the picture. Fitted on this
# morning's print (real Z from its G-code): y = 7.60 * z + 545.2, sd 0.22 mm.
LED_Y0, LED_PX_PER_MM = 545.2, 7.60


def led_z(img) -> float | None:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (45, 90, 90), (90, 255, 255))
    m[:300] = 0
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 30:
        return None
    return (cen[i][1] - LED_Y0) / LED_PX_PER_MM


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=D / "ipcam")
    ap.add_argument("--out", type=Path, default=D / "ipcam-frames")
    ap.add_argument("--every", type=int, default=2, help="keep every Nth video frame")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="seconds to add to video time (printer clock vs PC clock)")
    ap.add_argument("--shift-hours", type=float, default=0.0,
                    help="hours to add to the file-name time; in LAN-only mode this A1's clock "
                         "ran 13 h ahead (use -13), checked by matching frames against our own")
    ap.add_argument("--match", type=float, default=6.0)
    ap.add_argument("--files", nargs="*", help="only these video files (names)")
    ap.add_argument("--no-log", action="store_true",
                    help="prints we have no logs for: keep every lit frame, height from the LED")
    ap.add_argument("--sub", help="output subfolder (default: the date)")
    args = ap.parse_args()

    log = [] if args.no_log else load_log()
    ends = json.load(open(args.videos / "end-times.json", encoding="utf-8"))
    times = [t for t, _, _ in log]
    vids = sorted(args.videos.glob("ipcam-record.*.avi"), key=video_start)
    if args.files:
        vids = [v for v in vids if v.name in set(args.files)]
    z_cur = 0.2
    args.out.mkdir(parents=True, exist_ok=True)
    kept = 0
    for i, v in enumerate(vids):
        start = video_start(v) + timedelta(hours=args.shift_hours, seconds=args.offset)
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # The frame rate varies (1.5-2 fps) with load, so spread frames over the
        # file's real length: start -> end time the printer reports (FTP MDTM,
        # saved to end-times.json when copying). Checked by matching against our
        # own frames: within a few seconds.
        if v.name not in ends:
            print(f"{v.name}: no end time in end-times.json, skipped")
            continue
        span = (datetime.strptime(ends[v.name], "%Y%m%d%H%M%S") - video_start(v)).total_seconds()
        step = span / max(n, 1)
        k = 0
        file_kept = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if k % args.every == 0 and args.no_log:
                t = start + timedelta(seconds=k * step)
                ok, img = cap.retrieve()
                if ok and img[: img.shape[0] * 45 // 100].mean() >= DARK:
                    z = led_z(img)   # the gantry's real height (it also lifts while homing)
                    if z is not None and -1.0 <= z <= 120:
                        z_cur = max(0.2, z)
                    layer = max(1, round(z_cur / 0.2))
                    sub = args.out / (args.sub or f"{t:%Y%m%d}")
                    sub.mkdir(exist_ok=True)
                    cv2.imwrite(str(sub / f"{t:%H%M%S}-{t.microsecond // 1000:03d}-L{layer}.jpg"), img,
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    kept += 1
                    file_kept += 1
            elif k % args.every == 0:
                t = start + timedelta(seconds=k * step)
                j = bisect.bisect_left(times, t)
                near = [x for x in (j - 1, j) if 0 <= x < len(log)]
                best = min(near, key=lambda x: abs((times[x] - t).total_seconds()), default=None)
                if best is not None and abs((times[best] - t).total_seconds()) <= args.match:
                    _, state, layer = log[best]
                    if state == "RUNNING" and layer >= 1:
                        ok, img = cap.retrieve()
                        if ok and img[: img.shape[0] * 45 // 100].mean() < DARK:
                            ok = False   # too dark to see anything (same rule as the dataset)
                        if ok:
                            name = f"{t:%H%M%S}-{t.microsecond // 1000:03d}-L{layer}.jpg"
                            day = args.out / f"{t:%Y%m%d}"
                            day.mkdir(exist_ok=True)
                            cv2.imwrite(str(day / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            kept += 1
                            file_kept += 1
            k += 1
        print(f"{v.name}: {n} frames over {span:.0f}s ({n / span:.2f} fps), kept {file_kept}", flush=True)
    print("kept", kept, "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
