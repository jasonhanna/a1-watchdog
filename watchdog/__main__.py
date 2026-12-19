"""CLI: python -m watchdog status|watch|pause|resume|stop|snapshot|record|crop-preview|guard|bed-reference|bed-check|app"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .camera import CameraClient
from .config import load_bed_plate, load_config, load_detector_config, load_guard_config
from .printer import CommandRefused, PrinterClient, SUMMARY_FIELDS


def _fmt(s: dict) -> str:
    def g(k):
        v = s.get(k)
        return "-" if v is None else v

    lines = [
        f"state:    {g('gcode_state')}   job: {g('subtask_name')}",
        f"progress: {g('mc_percent')}%   layer {g('layer_num')}/{g('total_layer_num')}"
        f"   remaining: {g('mc_remaining_time')} min",
        f"nozzle:   {g('nozzle_temper')} / {g('nozzle_target_temper')} C",
        f"bed:      {g('bed_temper')} / {g('bed_target_temper')} C",
        f"error:    {g('print_error')}   hms: {json.dumps(s.get('hms') or [])}",
    ]
    return "\n".join(lines)


def cmd_status(p: PrinterClient, args) -> int:
    if not p.wait_for_state(args.timeout):
        print("No report received from printer.", file=sys.stderr)
        return 1
    time.sleep(0.5)  # let the full pushall response land
    print(json.dumps(p.state, indent=2) if args.json else _fmt(p.summary()))
    return 0


def cmd_watch(p: PrinterClient, args) -> int:
    last: dict = {}

    def on_update(delta, full):
        nonlocal last
        cur = {k: full.get(k) for k in SUMMARY_FIELDS}
        changed = {k: v for k, v in cur.items() if last.get(k) != v}
        if changed:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] " + "  ".join(f"{k}={v}" for k, v in changed.items()), flush=True)
            last = cur

    p.add_callback(on_update)
    p.pushall()
    print("Watching (Ctrl+C to quit)...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        return 0


def cmd_command(p: PrinterClient, args) -> int:
    if args.cmd == "stop" and not args.yes:
        ans = input("Stop (cancel) the current print? This cannot be resumed. [y/N] ")
        if ans.strip().lower() != "y":
            print("Aborted.")
            return 1
    p.wait_for_state(args.timeout)
    before = p.summary().get("gcode_state")
    getattr(p, args.cmd)()
    # Watch for the state change so the user knows it took effect.
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        now = p.summary().get("gcode_state")
        if now != before:
            print(f"{args.cmd}: gcode_state {before} -> {now}")
            return 0
        time.sleep(0.5)
    print(f"{args.cmd} sent; gcode_state still {before} after {args.timeout}s")
    return 0


from .config import data_dir

CAPTURES_DIR = data_dir()


def _stamp(ts: float) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + f"-{int(ts * 1000) % 1000:03d}"


def cmd_light(p: PrinterClient, args) -> int:
    if not p.wait_for_state(10):
        print("No report received from printer.", file=sys.stderr)
        return 1
    if args.action != "status":
        if not p.set_light(args.action == "on"):
            print(f"light: asked for {args.action}, printer reports {p.light()}", file=sys.stderr)
            return 1
    print(f"light: {p.light()}")
    return 0


def cmd_snapshot(cam: CameraClient, args) -> int:
    ts, jpeg = cam.grab(timeout=args.timeout)
    out = Path(args.output) if args.output else CAPTURES_DIR / f"{_stamp(ts)}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(jpeg)
    print(f"saved {out} ({len(jpeg)} bytes)")
    return 0


def cmd_record(cam: CameraClient, args) -> int:
    out_dir = Path(args.output_dir) if args.output_dir else CAPTURES_DIR / time.strftime("rec-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    end = start + args.duration if args.duration else None
    last_saved = 0.0
    saved = received = 0
    print(f"recording to {out_dir} (Ctrl+C to stop)...", flush=True)
    try:
        for ts, jpeg in cam.frames(reconnect=True):
            received += 1
            if ts - last_saved >= args.interval:
                (out_dir / f"{_stamp(ts)}.jpg").write_bytes(jpeg)
                saved += 1
                last_saved = ts
            if end and time.time() >= end:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
    elapsed = time.time() - start
    fps = received / elapsed if elapsed else 0
    print(f"received {received} frames in {elapsed:.1f}s ({fps:.2f} fps), saved {saved} to {out_dir}")
    return 0


def cmd_crop_preview(cfg, args) -> int:
    """Draw the detector's region of interest (and its tiles) on a frame."""
    import cv2
    import numpy as np
    from .detector import draw, tiles_for

    dcfg = load_detector_config(args.config)
    z = args.z if args.z is not None else (0.2 * args.layer if args.layer else None)
    roi = dcfg.roi_at(z)
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"can't read image {args.image}")
    else:
        _, jpeg = CameraClient(cfg, read_timeout=max(args.timeout, 30.0)).grab(timeout=args.timeout)
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    tiles = tiles_for(w, h, roi)
    label = (f"roi {list(roi) if roi else 'full frame'}  -> {len(tiles)} tile(s)"
             + (f"  at Z {z:.1f} mm" if z else ""))
    out = Path(args.output) if args.output else CAPTURES_DIR / "crop-preview.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw(img, [], label, roi=roi, show_tiles=True))
    print(f"{label}\nsaved {out}  (green = region scored, dimmed = ignored)")
    return 0


def _frame(cfg, args, image):
    import cv2
    import numpy as np
    if image:
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"can't read image {image}")
        return img
    _, jpeg = CameraClient(cfg, read_timeout=max(args.timeout, 30.0)).grab(timeout=args.timeout)
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def cmd_bed_reference(cfg, args) -> int:
    """Save the empty-bed reference (bed parked, plate clear)."""
    import cv2
    from .bedcheck import DEFAULT_PLATE, REFERENCE_PATH, BedChecker, BedCheckResult, draw_result

    plate = load_bed_plate(args.config) or DEFAULT_PLATE
    if not args.image:
        with PrinterClient(cfg) as p:
            p.wait_for_state(args.timeout)
            state = p.summary().get("gcode_state")
        if state in ("RUNNING", "PREPARE", "PAUSE", "SLICING"):
            print(f"error: printer is {state}; take the reference when it's idle with the bed parked and empty",
                  file=sys.stderr)
            return 2
    img = _frame(cfg, args, args.image)
    preview = draw_result(img, BedChecker(img, plate=plate), BedCheckResult("clear", "reference: plate outline in green"))
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev_path = REFERENCE_PATH.with_name("bed-reference-preview.jpg")
    cv2.imwrite(str(prev_path), preview)
    if args.preview:
        print(f"preview only (reference unchanged): {prev_path}")
        return 0
    cv2.imwrite(str(REFERENCE_PATH), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"saved {REFERENCE_PATH}\npreview with the plate outline: {prev_path}\n"
          "Make sure the plate was empty and the green outline sits on it.")
    return 0


def cmd_bed_check(cfg, args) -> int:
    import cv2
    from .bedcheck import BedChecker, draw_result

    from .bedcheck import DEFAULT_PLATE
    bc = BedChecker.load(plate=load_bed_plate(args.config) or DEFAULT_PLATE)
    img = _frame(cfg, args, args.image)
    res = bc.check(img)
    out = Path(args.output) if args.output else CAPTURES_DIR / "bed-check.jpg"
    cv2.imwrite(str(out), draw_result(img, bc, res))
    print(f"{res.verdict}: {res.reason} (alignment {res.corr:.2f})\nsaved {out}")
    return 0 if res.verdict == "clear" else 1


def cmd_guard(cfg, args) -> int:
    """Failure watch. Alerts always; pauses only with auto_pause (config or --auto-pause).
    Never sends stop."""
    from .detector import FailureDetector
    from .guard import GUARD_DIR, Guard, run_live, run_replay

    gcfg = load_guard_config(args.config)
    auto_pause = (gcfg.auto_pause or args.auto_pause) and not args.warn_only
    from .bedcheck import DEFAULT_PLATE, REFERENCE_PATH, BedChecker

    roi = load_detector_config(args.config).roi
    stamp = time.strftime("%Y%m%d-%H%M%S")
    det = FailureDetector()
    bed = None
    if REFERENCE_PATH.exists():
        bed = BedChecker.load(plate=load_bed_plate(args.config) or DEFAULT_PLATE)
    elif not args.replay:
        logging.getLogger(__name__).info("no bed reference yet; bed-clear check off (run: python -m watchdog bed-reference)")
    if args.replay:
        src = Path(args.replay)
        files = sorted(src.glob("*.jpg")) if src.is_dir() else [src]
        if not files:
            raise FileNotFoundError(f"no .jpg frames in {src}")
        guard = Guard(det, roi, GUARD_DIR / f"replay-{stamp}", use_notify=args.notify_replay)
        try:
            rows = run_replay(files, guard)
        finally:
            guard.close()
        for name, score, ewm, level in rows:
            if score > 0 or level != "ok":
                print(f"{name}  score {score:.2f}  ewm {ewm:.2f}  {level}")
        c = guard.counts
        print(f"{c['scored']} frames: {c['warn']} warn, {c['pause']} would-pause. Log: {guard.out_dir}")
        return 0
    try:
        with PrinterClient(cfg) as p:
            from .guard import SmootherSettings
            guard = Guard(det, roi, GUARD_DIR / stamp, use_notify=not args.no_notify, bed_checker=bed,
                          auto_pause=auto_pause, printer=p,
                          settings=SmootherSettings(slow_level=gcfg.slow_pause_level))
            guard.save_frames = gcfg.save_frames
            guard.detector_config = load_detector_config(args.config)
            logging.getLogger(__name__).warning("AUTO-PAUSE %s", "ON" if auto_pause else "OFF (alerts only)")
            p.wait_for_state(args.timeout)
            run_live(p, CameraClient(cfg, read_timeout=30.0), guard)
    finally:
        if "guard" in locals():
            guard.close()
            c = guard.counts
            print(f"stopped. {c['scored']} frames scored, {c['warn']} warn, {c['pause']} pause-level, "
                  f"{c['auto_paused']} auto-paused. Log: {guard.out_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m watchdog")
    ap.add_argument("--config", help="path to config.toml (default: repo root)")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="print current printer status")
    s.add_argument("--json", action="store_true", help="dump full merged state")
    sub.add_parser("watch", help="stream status changes")
    sub.add_parser("pause", help="pause the current print")
    sub.add_parser("resume", help="resume a paused print")
    st = sub.add_parser("stop", help="cancel the current print")
    st.add_argument("-y", "--yes", action="store_true", help="skip confirmation")
    li = sub.add_parser("light", help="the printer's light (by the camera): on / off / status")
    li.add_argument("action", choices=("on", "off", "status"), nargs="?", default="status")
    sn = sub.add_parser("snapshot", help="save one camera JPEG (read-only)")
    sn.add_argument("-o", "--output", help="output path (default captures/<timestamp>.jpg)")
    rc = sub.add_parser("record", help="save camera frames periodically (read-only)")
    rc.add_argument("--interval", type=float, default=5.0, help="seconds between saved frames")
    rc.add_argument("--duration", type=float, default=0, help="seconds to record (0 = until Ctrl+C)")
    rc.add_argument("--output-dir", help="default captures/rec-<timestamp>/")
    cp = sub.add_parser("crop-preview", help="save a frame with the detector's region drawn on it")
    cp.add_argument("image", nargs="?", help="existing JPEG (default: grab a camera frame)")
    cp.add_argument("-o", "--output", help="default captures/crop-preview.jpg")
    cp.add_argument("--z", type=float, help="print height in mm (the area grows as Z rises)")
    cp.add_argument("--layer", type=int, help="layer number (Z = layer x 0.2 mm)")
    gd = sub.add_parser("guard", help="watch for print failures (alerts; pauses if auto_pause is on)")
    gd.add_argument("--warn-only", action="store_true", help="alerts only, never pause (overrides config)")
    gd.add_argument("--auto-pause", action="store_true", help="pause on a detected failure (also [guard] auto_pause)")
    gd.add_argument("--no-notify", action="store_true", help="no desktop notifications")
    gd.add_argument("--replay", metavar="DIR_OR_JPG", help="score saved frames instead of the live camera")
    gd.add_argument("--notify-replay", action="store_true", help="show notifications during --replay")
    br = sub.add_parser("bed-reference", help="save a photo of the empty, parked bed for the bed-clear check")
    br.add_argument("image", nargs="?", help="use an existing frame instead of the camera")
    br.add_argument("--preview", action="store_true", help="only save a preview with the plate outline")
    bk = sub.add_parser("bed-check", help="is the bed clear? (compares to the reference)")
    bk.add_argument("image", nargs="?", help="existing frame (default: live camera)")
    bk.add_argument("-o", "--output", help="default captures/bed-check.jpg")
    sub.add_parser("app", help="open the desktop app (status, camera, start/stop watchdog)")
    args = ap.parse_args(argv)
    if args.cmd == "app":
        from .app import main as app_main
        app_main()
        return 0

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.cmd == "crop-preview" and args.image:
            return cmd_crop_preview(None, args)
        if args.cmd == "guard" and args.replay:
            return cmd_guard(None, args)
        if args.cmd in ("bed-reference", "bed-check") and args.image:
            return (cmd_bed_reference if args.cmd == "bed-reference" else cmd_bed_check)(None, args)
        cfg = load_config(args.config)
        if args.cmd == "crop-preview":
            return cmd_crop_preview(cfg, args)
        if args.cmd == "guard":
            return cmd_guard(cfg, args)
        if args.cmd == "bed-reference":
            return cmd_bed_reference(cfg, args)
        if args.cmd == "bed-check":
            return cmd_bed_check(cfg, args)
        if args.cmd in ("snapshot", "record"):
            # Camera only: never opens the MQTT control connection.
            cam = CameraClient(cfg, read_timeout=max(args.timeout, 30.0))
            return cmd_snapshot(cam, args) if args.cmd == "snapshot" else cmd_record(cam, args)
        with PrinterClient(cfg) as p:
            if args.cmd == "status":
                return cmd_status(p, args)
            if args.cmd == "watch":
                return cmd_watch(p, args)
            if args.cmd == "light":
                return cmd_light(p, args)
            return cmd_command(p, args)
    except (FileNotFoundError, ValueError, OSError, ConnectionError, CommandRefused) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
