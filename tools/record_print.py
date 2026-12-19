"""Record camera frames for the whole of the current print (dataset capture).

    python tools/record_print.py [--interval 3] [--name label]

Saves frames to <data_dir>/print-<date>-<name>/ with frames.csv (time, state,
layer, file). Stops by itself when the print ends (FINISH/FAILED/IDLE after
printing) or after --max-hours. Read-only: never sends print commands.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from watchdog import PrinterClient, load_config  # noqa: E402
from watchdog.camera import CameraClient  # noqa: E402
from watchdog.config import data_dir  # noqa: E402

PRINTING = ("RUNNING", "PREPARE", "PAUSE", "SLICING")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=3.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-hours", type=float, default=6.0)
    args = ap.parse_args()

    cfg = load_config()
    with PrinterClient(cfg, client_id=f"a1-recorder-{int(time.time())}") as p:
        p.wait_for_state(15)
        s = p.summary()
        job = args.name or re.sub(r"[^A-Za-z0-9]+", "-", (s.get("subtask_name") or "print").rsplit(".", 1)[0]).strip("-").lower()
        out = data_dir() / f"print-{time.strftime('%Y%m%d-%H%M')}-{job}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"recording {s.get('subtask_name')} to {out}", flush=True)
        cam = CameraClient(cfg)
        cam.start()
        saved, last_saved, seen_printing = 0, 0.0, False
        end = time.time() + args.max_hours * 3600
        with open(out / "frames.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["time", "gcode_state", "layer", "total_layers", "percent", "file"])
            try:
                while time.time() < end:
                    fr = cam.wait_for_frame(after=last_saved, timeout=60)
                    s = p.summary()
                    state = s.get("gcode_state")
                    if state in PRINTING:
                        seen_printing = True
                    elif seen_printing:
                        print(f"print ended ({state}); stopping", flush=True)
                        break
                    if fr is None:
                        print("no camera frame for 60 s", flush=True)
                        continue
                    ts, jpeg = fr
                    if ts - last_saved < args.interval:
                        time.sleep(0.2)   # frame too soon after the last one saved; wait
                        continue
                    name = time.strftime("%H%M%S", time.localtime(ts)) + f"-{int(ts * 1000) % 1000:03d}.jpg"
                    (out / name).write_bytes(jpeg)
                    w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), state,
                                s.get("layer_num"), s.get("total_layer_num"), s.get("mc_percent"), name])
                    f.flush()
                    saved += 1
                    last_saved = ts
                    if saved % 100 == 0:
                        print(f"{saved} frames, {state} layer {s.get('layer_num')}/{s.get('total_layer_num')}", flush=True)
            except KeyboardInterrupt:
                pass
            finally:
                cam.stop()
        print(f"done: {saved} frames in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
