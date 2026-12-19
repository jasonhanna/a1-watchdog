"""A1 Watchdog desktop app (Tkinter): printer status, live camera, start/stop the
warn-only guard, bed check, alerts.

Run:  pythonw -m watchdog app     (or the "A1 Watchdog" shortcut)

With auto-pause on ([guard] auto_pause in config.toml, or the checkbox), the
watchdog PAUSES the print when it detects a failure. It never cancels a print.
The manual Pause/Resume buttons ask for confirmation first; the Light button doesn't.
"""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from .camera import CameraClient
from .config import load_bed_plate, load_config, load_detector_config, load_guard_config
from .printer import CommandRefused, PrinterClient

ROOT = Path(__file__).resolve().parent.parent
from .config import data_dir

CAPTURES = data_dir()
ICON = ROOT / "assets" / "a1-watchdog.ico"


def open_path(p) -> None:
    """Open a file or folder with the system's default app (Windows, macOS, Linux)."""
    p = str(p)
    try:
        if sys.platform == "win32":
            os.startfile(p)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])
    except OSError as e:
        logging.getLogger(__name__).warning("could not open %s: %s", p, e)
PREVIEW_W, PREVIEW_H = 576, 405
CHART_W, CHART_H = 330, 120
WARN, PAUSE = 0.38, 0.78

log = logging.getLogger("watchdog.app")


class QueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue):
        super().__init__(logging.INFO)
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.q.put(("log", self.format(record), record.levelno))
        except Exception:
            pass


def _fmt(v, suffix="", nd=0):
    if v is None or v == "":
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


class WatchdogApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("A1 Watchdog")
        self.geometry("1000x690")
        self.minsize(940, 640)
        if ICON.exists():
            try:
                self.iconbitmap(str(ICON))
            except tk.TclError:
                pass
        self.q: queue.Queue = queue.Queue()
        logging.getLogger().addHandler(QueueHandler(self.q))
        logging.getLogger().setLevel(logging.INFO)

        self.cfg = None
        self.printer: PrinterClient | None = None
        self._light_pending = False
        self.camera: CameraClient | None = None
        self.detector = None
        self._stop = threading.Event()
        self._want_watch = True          # start watching as soon as everything is ready
        self._watching = False
        self._guard = None
        self._live = None
        self._events_seen = 0
        self.ewm_hist: deque = deque(maxlen=150)
        self.ours_hist: deque = deque(maxlen=150)   # our own model, watch only
        self.shadow = None
        self._latest_jpeg: bytes | None = None
        self._photo = None

        self._build_ui()
        self._load_past_events()
        self.roi = load_detector_config().roi
        self.gcfg = load_guard_config()
        self.v_auto.set(self.gcfg.auto_pause)
        self._show_mode()
        self._worker_thread = threading.Thread(target=self._worker, name="worker", daemon=True)
        self._worker_thread.start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(150, self._poll)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        st = ttk.Style(self)
        try:
            st.theme_use("vista")
        except tk.TclError:
            pass
        st.configure("Big.TButton", font=("Segoe UI", 12, "bold"), padding=8)
        st.configure("H.TLabel", font=("Segoe UI", 11, "bold"))
        st.configure("Val.TLabel", font=("Segoe UI", 11))
        st.configure("State.TLabel", font=("Segoe UI", 16, "bold"))

        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        self.v_state = tk.StringVar(value="connecting…")
        self.v_job = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.v_state, style="State.TLabel").pack(side="left")
        ttk.Label(top, textvariable=self.v_job, style="Val.TLabel", foreground="#555").pack(side="left", padx=14)
        self.v_conn = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.v_conn, foreground="#777").pack(side="right")

        info = ttk.Frame(self, padding=(10, 0))
        info.pack(fill="x")
        self.v_info = {}
        for i, (k, label) in enumerate([("layer", "Layer"), ("pct", "Progress"), ("left", "Time left"),
                                        ("nozzle", "Nozzle"), ("bed", "Bed")]):
            ttk.Label(info, text=label, foreground="#666").grid(row=0, column=i, sticky="w", padx=(0, 26))
            v = tk.StringVar(value="–")
            ttk.Label(info, textvariable=v, style="Val.TLabel").grid(row=1, column=i, sticky="w", padx=(0, 26))
            self.v_info[k] = v

        body = ttk.Frame(self, padding=10)
        body.pack(fill="both", expand=True)

        # left: camera + buttons
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        self.cam_label = tk.Label(left, width=PREVIEW_W, height=PREVIEW_H, bg="#222", fg="#aaa",
                                  text="waiting for camera…")
        self.cam_label.pack()
        self.v_camts = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.v_camts, foreground="#777").pack(anchor="w")
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Snapshot", command=self._snapshot).pack(side="left")
        ttk.Button(btns, text="Bed check now", command=self._bed_check).pack(side="left", padx=4)
        ttk.Button(btns, text="Retake empty-bed reference", command=self._bed_reference).pack(side="left")
        ttk.Button(btns, text="Open captures", command=lambda: open_path(CAPTURES)).pack(side="right")
        pb = ttk.Frame(left)
        pb.pack(fill="x", pady=(6, 0))
        ttk.Label(pb, text="Manual control:", foreground="#666").pack(side="left")
        ttk.Button(pb, text="Pause print", command=lambda: self._print_cmd("pause")).pack(side="left", padx=4)
        ttk.Button(pb, text="Resume print", command=lambda: self._print_cmd("resume")).pack(side="left")
        self.v_light = tk.StringVar(value="Light: –")
        self.btn_light = ttk.Button(pb, text="Light on", command=self._toggle_light)
        self.btn_light.pack(side="right")
        ttk.Label(pb, textvariable=self.v_light, foreground="#666").pack(side="right", padx=6)

        # right: watchdog panel
        right = ttk.Frame(body, padding=(14, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        self.btn_watch = tk.Button(right, text="Starting…", font=("Segoe UI", 13, "bold"), height=2,
                                   relief="flat", bg="#999", fg="white", activeforeground="white",
                                   command=self._toggle_watch)
        self.btn_watch.pack(fill="x")
        mode = ttk.Frame(right)
        mode.pack(fill="x", pady=(4, 6))
        self.v_auto = tk.BooleanVar(value=False)
        ttk.Checkbutton(mode, text="Auto-pause on failure", variable=self.v_auto,
                        command=self._auto_changed).pack(side="left")
        self.lbl_mode = tk.Label(mode, text="", font=("Segoe UI", 9, "bold"), padx=6)
        self.lbl_mode.pack(side="right")
        sc = ttk.Frame(right)
        sc.pack(fill="x")
        self.v_score = tk.StringVar(value="score –")
        self.v_level = tk.StringVar(value="")
        ttk.Label(sc, textvariable=self.v_score, style="H.TLabel").pack(side="left")
        self.lbl_level = ttk.Label(sc, textvariable=self.v_level, style="H.TLabel")
        self.lbl_level.pack(side="right")
        self.chart = tk.Canvas(right, width=CHART_W, height=CHART_H, bg="white",
                               highlightthickness=1, highlightbackground="#ccc")
        self.chart.pack(fill="x", pady=(4, 2))
        self.chart.bind("<Configure>", lambda _e: self._draw_chart())
        self.v_bed = tk.StringVar(value="Bed check: –")
        ttk.Label(right, textvariable=self.v_bed).pack(anchor="w", pady=(4, 6))
        ttk.Label(right, text="Alerts (double-click to open evidence)", style="H.TLabel").pack(anchor="w")
        self.alerts = tk.Listbox(right, height=7, activestyle="none")
        self.alerts.pack(fill="both", expand=True, pady=(2, 6))
        self.alerts.bind("<Double-Button-1>", self._open_alert)
        self._alert_paths: list[str] = []
        ttk.Label(right, text="Log", style="H.TLabel").pack(anchor="w")
        self.logbox = tk.Text(right, height=7, wrap="none", font=("Consolas", 9), bg="#fafafa")
        self.logbox.pack(fill="both", expand=True)
        self.logbox.tag_configure("warn", foreground="#b00")
        self._draw_chart()

    def _show_mode(self):
        if self.v_auto.get():
            self.lbl_mode.config(text="AUTO-PAUSE ON · never cancels", bg="#b71c1c", fg="white")
        else:
            self.lbl_mode.config(text="ALERTS ONLY · won't pause", bg="#e0e0e0", fg="#333")

    def _auto_changed(self):
        on = self.v_auto.get()
        if self._guard is not None:
            self._guard.auto_pause = on
        log.warning("auto-pause %s", "ON" if on else "OFF (alerts only)")
        self._show_mode()

    def _set_watch_button(self):
        if self.detector is None:
            self.btn_watch.config(text="Loading detector…", bg="#999", activebackground="#999")
        elif self._watching:
            self.btn_watch.config(text="●  WATCHING  —  click to stop", bg="#2e7d32", activebackground="#1b5e20")
        else:
            self.btn_watch.config(text="Not watching  —  click to start", bg="#c62828", activebackground="#8e0000")

    def _draw_chart(self):
        c = self.chart
        c.delete("all")
        w = max(int(c.winfo_width()), CHART_W)
        h = CHART_H
        ymax = 1.2
        y = lambda v: h - 4 - (min(v, ymax) / ymax) * (h - 8)
        for lvl, col, name in ((WARN, "#f0a000", "warn"), (PAUSE, "#d32f2f", "pause level")):
            c.create_line(0, y(lvl), w, y(lvl), fill=col, dash=(4, 3))
            c.create_text(w - 4, y(lvl) - 7, text=name, anchor="e", fill=col, font=("Segoe UI", 8))
        pts = list(self.ewm_hist)
        if len(pts) >= 2:
            step = w / (self.ewm_hist.maxlen - 1)
            x0 = w - (len(pts) - 1) * step
            coords = []
            for i, v in enumerate(pts):
                coords += [x0 + i * step, y(v)]
            c.create_line(*coords, fill="#1565c0", width=2)
            ours = list(self.ours_hist)
            if len(ours) >= 2:
                # own model, watch only: mean of the last 9 frames (~20 s), on the same 0-1 scale
                sm = [sum(ours[max(0, i - 8):i + 1]) / len(ours[max(0, i - 8):i + 1]) for i in range(len(ours))]
                x1 = w - (len(sm) - 1) * step
                oc = []
                for i, v in enumerate(sm):
                    oc += [x1 + i * step, y(v)]
                c.create_line(*oc, fill="#8e24aa", width=1, dash=(3, 2))
                c.create_text(4, 8, text="— Obico (acts)   - - own model (watch only)", anchor="w",
                              fill="#666", font=("Segoe UI", 8))
        else:
            c.create_text(w / 2, h / 2, text="smoothed failure score (while printing)", fill="#999")

    # ------------------------------------------------------------------ worker thread
    def _worker(self):
        try:
            self.cfg = load_config()
        except Exception as e:
            self.q.put(("fatal", f"Config problem: {e}"))
            return
        # detector loads in parallel with the connections
        threading.Thread(target=self._load_detector, daemon=True).start()
        while not self._stop.is_set():
            try:
                self.printer = PrinterClient(self.cfg, client_id=f"a1-watchdog-app-{os.getpid()}")
                self.printer.connect()
                self.printer.wait_for_state(10)
                break
            except Exception as e:
                self.q.put(("conn", f"printer: {e} — retrying"))
                self._stop.wait(10)
        if self._stop.is_set():
            return
        self.camera = CameraClient(self.cfg)
        self.camera.start()
        self.q.put(("conn", "connected"))
        last_frame = 0.0
        last_status = 0.0
        last_light = None
        last_pushall = time.time()
        while not self._stop.is_set():
            self._sync_watch_state()
            frame = self.camera.wait_for_frame(after=last_frame, timeout=1.0)
            status = self.printer.summary()
            if time.time() - last_status > 1.0:
                light = self.printer.light()
                if light is None and time.time() - last_pushall > 20:
                    # lights_report only comes with a full report; ask again if we missed it
                    self.printer.pushall()
                    last_pushall = time.time()
                if light and last_light and light != last_light:
                    req = self.printer.last_light_request
                    if not (req and req[0] == light and time.time() - req[1] < 30):
                        log.info("Light %s (changed on the printer or in Bambu Handy)", light)
                last_light = light or last_light
                status = dict(status, light=light)
                self.q.put(("status", status))
                last_status = time.time()
            if frame is None:
                continue
            last_frame = frame[0]
            self._latest_jpeg = frame[1]
            level = None
            if self._watching and self._live is not None:
                try:
                    level = self._live.step(frame, status)
                except Exception:
                    log.exception("guard error")
                self._push_new_events()
            info = None
            if level == "dark":
                info = {"dark": True}
            elif level and level != "idle" and self._guard is not None:
                sm = self._guard.smoother
                info = {"score": sm.recent[-1] if sm.recent else 0.0, "ewm": sm.ewm, "level": level,
                        "ours": self._guard.last_shadow}
            bed = self._live.last_bed if self._live else None
            self.q.put(("frame", frame, info, bed))
        self._close_guard()

    def _load_detector(self):
        try:
            from .detector import FailureDetector
            self.detector = FailureDetector()
            log.info("failure detector ready")
            if self.gcfg.shadow_model:
                from .shadow import ShadowModel
                self.shadow = ShadowModel.load()
                if self.shadow is not None:
                    log.info("own model ready (watch only - never pauses): %s", self.shadow.path.name)
        except Exception as e:
            self.q.put(("fatal", f"Detector couldn't load: {e}"))
        self.q.put(("watchbtn",))

    def _sync_watch_state(self):
        """Create/close the guard in the worker thread when the toggle changes."""
        if self._want_watch and not self._watching and self.detector is not None:
            from .bedcheck import DEFAULT_PLATE, REFERENCE_PATH, BedChecker
            from .guard import GUARD_DIR, Guard, LiveGuard, SmootherSettings
            bed = None
            if REFERENCE_PATH.exists():
                try:
                    bed = BedChecker.load(plate=load_bed_plate() or DEFAULT_PLATE)
                except Exception as e:
                    log.warning("bed check disabled: %s", e)
            self._guard = Guard(self.detector, load_detector_config().roi,
                                GUARD_DIR / time.strftime("%Y%m%d-%H%M%S"), bed_checker=bed,
                                auto_pause=bool(self.v_auto.get()), printer=self.printer,
                                settings=SmootherSettings(slow_level=self.gcfg.slow_pause_level))
            self._guard.save_frames = self.gcfg.save_frames
            self._guard.shadow = self.shadow
            self._guard.detector_config = load_detector_config()
            self._live = LiveGuard(self._guard)
            self._events_seen = 0
            self._watching = True
            log.info("watchdog started (%s%s)%s", "AUTO-PAUSE ON" if self._guard.auto_pause else "alerts only",
                     ", saving frames" if self._guard.save_frames else "", "" if bed else "; no bed reference yet")
            self.q.put(("watchbtn",))
        elif not self._want_watch and self._watching:
            self._close_guard()
            log.info("watchdog stopped")
            self.q.put(("watchbtn",))

    def _close_guard(self):
        self._watching = False
        if self._guard is not None:
            self._push_new_events()
            self._guard.close()
        self._guard, self._live = None, None

    def _push_new_events(self):
        if self._guard is None:
            return
        p = self._guard.out_dir / "events.jsonl"
        if not p.exists():
            return
        lines = p.read_text(encoding="utf-8").splitlines()
        for line in lines[self._events_seen:]:
            try:
                self.q.put(("event", json.loads(line)))
            except ValueError:
                pass
        self._events_seen = len(lines)

    # ------------------------------------------------------------------ UI thread
    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "status":
                    self._show_status(item[1])
                elif kind == "frame":
                    self._show_frame(*item[1:])
                elif kind == "event":
                    self._add_event(item[1], front=True)
                elif kind == "log":
                    self._add_log(item[1], item[2])
                elif kind == "conn":
                    self.v_conn.set(item[1])
                elif kind == "watchbtn":
                    self._set_watch_button()
                elif kind == "fatal":
                    self._add_log(item[1], logging.ERROR)
                    messagebox.showerror("A1 Watchdog", item[1])
                elif kind == "info":
                    messagebox.showinfo("A1 Watchdog", item[1])
                elif kind == "open":
                    open_path(item[1])
                elif kind == "light_done":
                    self._light_done(item[1], item[2])
                elif kind == "bed":
                    self.v_bed.set(item[1])
        except queue.Empty:
            pass
        if not self._stop.is_set():
            self.after(150, self._poll)

    def _show_status(self, s: dict):
        state = s.get("gcode_state") or "?"
        nice = {"RUNNING": "Printing", "PAUSE": "Paused", "FINISH": "Finished", "IDLE": "Idle",
                "FAILED": "Failed / stopped", "PREPARE": "Preparing"}.get(state, state)
        self.v_state.set(nice)
        self.v_job.set(s.get("subtask_name") or "")
        self.v_info["layer"].set(f"{_fmt(s.get('layer_num'))} / {_fmt(s.get('total_layer_num'))}")
        self.v_info["pct"].set(_fmt(s.get("mc_percent"), "%"))
        left = s.get("mc_remaining_time")
        self.v_info["left"].set("–" if left is None else f"{left // 60}h {left % 60:02d}m" if left >= 60 else f"{left} min")
        self.v_info["nozzle"].set(f"{_fmt(s.get('nozzle_temper'), '°', 0)} / {_fmt(s.get('nozzle_target_temper'), '°', 0)}")
        self.v_info["bed"].set(f"{_fmt(s.get('bed_temper'), '°', 0)} / {_fmt(s.get('bed_target_temper'), '°', 0)}")
        light = s.get("light")
        if "light" in s and not self._light_pending:
            self.v_light.set(f"Light: {light or '?'}")
            self.btn_light.config(text="Light off" if light == "on" else "Light on")
        if s.get("print_error") or s.get("hms"):
            self.v_job.set(f"{s.get('subtask_name') or ''}   ⚠ printer error {s.get('print_error')} {s.get('hms') or ''}")

    def _show_frame(self, frame, info, bed):
        ts, jpeg = frame
        try:
            im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        except Exception:
            return
        roi = (self._guard.last_roi if self._guard is not None and self._guard.last_roi else self.roi)
        if self._watching and roi:
            ImageDraw.Draw(im).rectangle(roi, outline=(0, 200, 0), width=4)
        im = im.resize((PREVIEW_W, PREVIEW_H), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(im)
        self.cam_label.config(image=self._photo, text="", width=PREVIEW_W, height=PREVIEW_H)
        self.v_camts.set(f"camera {time.strftime('%H:%M:%S', time.localtime(ts))}"
                         + ("   (green box = area the detector watches)" if self._watching else "")
                         + ("   · saving frames" if self._watching and self.gcfg.save_frames
                            and self.printer and self.printer.summary().get("gcode_state") in ("RUNNING", "PREPARE", "PAUSE") else ""))
        if info and info.get("dark"):
            self.v_score.set("too dark to see the print - turn on a light")
            self.v_level.set("DARK")
            self.lbl_level.config(foreground="#b71c1c")
        elif info:
            self.ewm_hist.append(info["ewm"])
            ours = info.get("ours")
            if ours is not None:
                self.ours_hist.append(ours)
            self.v_score.set(f"score {info['score']:.2f}   smoothed {info['ewm']:.2f}"
                             + ("" if ours is None else f"   ·   own model {ours:.2f} (watch only)"))
            lvl = info["level"]
            self.v_level.set({"ok": "OK", "warn": "WARNING", "pause": "FAILURE"}.get(lvl, ""))
            self.lbl_level.config(foreground={"ok": "#2e7d32", "warn": "#e65100", "pause": "#b71c1c"}.get(lvl, "#555"))
            self._draw_chart()
        elif self._watching:
            self.v_score.set("score –   (scores while printing, layer 1+)")
            self.v_level.set("")
        else:
            self.v_score.set("score –")
            self.v_level.set("")
        if bed:
            self.v_bed.set("Bed check at print start: " + {"clear": "✔ clear", "objects": "✖ NOT CLEAR",
                                                           "not_comparable": "couldn't see the parked bed"}.get(bed, bed))

    def _add_event(self, ev: dict, front: bool):
        lvl = ev.get("level")
        t = ev.get("time", "")[:15]
        when = f"{t[9:11]}:{t[11:13]}:{t[13:15]}  {t[4:6]}/{t[6:8]}" if len(t) >= 15 else t
        if lvl == "dark":
            text = f"{when}   TOO DARK TO WATCH  layer {ev.get('layer')}"
        elif lvl == "risk":
            text = f"{when}   RISKY PRINT ({ev.get('risk')}): {len(ev.get('risky_parts', []))}+ fragile parts"
        elif lvl == "bed_not_clear":
            text = f"{when}   BED NOT CLEAR ({len(ev.get('objects', []))} objects)"
        else:
            act = ev.get("action") or ""
            tag = ("AUTO-PAUSED" if act.startswith("PAUSED") else "PAUSE FAILED?" if "pause" in act.lower()
                   else "FAILURE (no pause)" if lvl == "pause" else "WARNING")
            text = f"{when}   {tag}  score {ev.get('ewm', 0):.2f}  layer {ev.get('layer')}"
        frame = ev.get("frame", "")
        annotated = frame.replace(".jpg", "-annotated.jpg") if frame else ""
        path = annotated if annotated and Path(annotated).exists() else frame
        if front:
            self.alerts.insert(0, text)
            self._alert_paths.insert(0, path)
            self.alerts.itemconfig(0, foreground="#b71c1c" if lvl != "warn" else "#e65100")
        else:
            self.alerts.insert("end", text)
            self._alert_paths.append(path)

    def _load_past_events(self):
        evs = []
        for p in sorted((CAPTURES / "guard").glob("*/events.jsonl")):
            if p.parent.name.startswith("replay"):
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    evs.append(json.loads(line))
                except ValueError:
                    pass
        for ev in reversed(evs[-50:]):
            self._add_event(ev, front=False)

    def _open_alert(self, _e=None):
        sel = self.alerts.curselection()
        if sel and self._alert_paths[sel[0]] and Path(self._alert_paths[sel[0]]).exists():
            open_path(self._alert_paths[sel[0]])

    def _add_log(self, text, level):
        self.logbox.insert("end", text + "\n", "warn" if level >= logging.WARNING else ())
        lines = int(self.logbox.index("end-1c").split(".")[0])
        if lines > 300:
            self.logbox.delete("1.0", f"{lines - 300}.0")
        self.logbox.see("end")

    # ------------------------------------------------------------------ actions
    def _toggle_watch(self):
        if self.detector is None:
            return
        self._want_watch = not self._watching
        self.btn_watch.config(text="…", bg="#999")

    def _need_frame(self) -> bytes | None:
        if self._latest_jpeg is None:
            messagebox.showwarning("A1 Watchdog", "No camera frame yet.")
        return self._latest_jpeg

    def _snapshot(self):
        jpeg = self._need_frame()
        if jpeg:
            CAPTURES.mkdir(exist_ok=True)
            p = CAPTURES / f"snapshot-{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            p.write_bytes(jpeg)
            log.info("saved %s", p.name)
            open_path(p)

    def _bed_check(self):
        jpeg = self._need_frame()
        if not jpeg:
            return

        def run():
            import cv2
            import numpy as np
            from .bedcheck import DEFAULT_PLATE, BedChecker, draw_result
            try:
                bc = BedChecker.load(plate=load_bed_plate() or DEFAULT_PLATE)
            except FileNotFoundError:
                self.q.put(("info", "No empty-bed reference yet. Park the bed with the plate empty, "
                                    "then click 'Retake empty-bed reference'."))
                return
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            res = bc.check(img)
            out = CAPTURES / "bed-check.jpg"
            cv2.imwrite(str(out), draw_result(img, bc, res))
            msg = {"clear": "✔ bed clear", "objects": f"✖ NOT CLEAR: {len(res.objects)} object(s)",
                   "not_comparable": "can't tell: bed isn't parked (or view blocked)"}[res.verdict]
            log.info("bed check now: %s", msg)
            self.q.put(("bed", f"Bed check now: {msg}"))
            self.q.put(("open", str(out)))

        threading.Thread(target=run, daemon=True).start()

    def _bed_reference(self):
        jpeg = self._need_frame()
        if not jpeg:
            return
        state = self.printer.summary().get("gcode_state") if self.printer else None
        if state in ("RUNNING", "PREPARE", "PAUSE"):
            messagebox.showwarning("A1 Watchdog", "The printer is busy. Take the reference when it's idle "
                                                  "with the bed parked forward and the plate empty.")
            return
        if not messagebox.askyesno("Retake empty-bed reference",
                                   "Use the current camera view as the EMPTY bed?\n\n"
                                   "The bed should be parked forward (as after a print) and the plate "
                                   "completely clear."):
            return
        import cv2
        import numpy as np
        from .bedcheck import DEFAULT_PLATE, REFERENCE_PATH, BedChecker, BedCheckResult, draw_result
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        plate = load_bed_plate() or DEFAULT_PLATE
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(REFERENCE_PATH), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        prev = REFERENCE_PATH.with_name("bed-reference-preview.jpg")
        cv2.imwrite(str(prev), draw_result(img, BedChecker(img, plate=plate),
                                           BedCheckResult("clear", "new reference: plate outline in green")))
        log.info("saved new empty-bed reference (takes effect next time the watchdog starts)")
        if self._watching:
            self._want_watch = False      # restart so the guard picks up the new reference
            self.after(2500, lambda: setattr(self, "_want_watch", True))
        open_path(prev)

    def _print_cmd(self, cmd: str):
        if self.printer is None:
            return
        state = self.printer.summary().get("gcode_state")
        if cmd == "pause" and state != "RUNNING":
            messagebox.showinfo("A1 Watchdog", f"Nothing to pause (printer is {state}).")
            return
        if cmd == "resume" and state != "PAUSE":
            messagebox.showinfo("A1 Watchdog", f"Nothing to resume (printer is {state}).")
            return
        if not messagebox.askyesno(f"{cmd.title()} print", f"{cmd.title()} the current print now?"):
            return

        def run():
            try:
                getattr(self.printer, cmd)()
                log.info("%s sent; printer accepted", cmd)
            except CommandRefused as e:
                self.q.put(("fatal", str(e)))
            except Exception as e:
                self.q.put(("fatal", f"{cmd} failed: {e}"))

        threading.Thread(target=run, daemon=True).start()

    def _toggle_light(self):
        """Switch the printer's light (no confirmation: it's harmless). Turning it
        off by hand during a print stops the watchdog switching it back on for
        that print; the too-dark alert still works. The button waits for the
        printer to confirm (its reports can lag), so a second click can't
        re-send the old state."""
        if self.printer is None or self._light_pending:
            return
        on = self.printer.light() != "on"
        if not on and self._live is not None:
            self._live.light_tried = True     # respect a manual "off" for this print
        word = "on" if on else "off"
        self._light_pending = True
        self.btn_light.config(state="disabled")
        self.v_light.set(f"Light: switching {word}…")

        def run():
            ok = False
            try:
                ok = self.printer.set_light(on)
                if ok:
                    log.info("Light %s (app button%s)", word, ", resent, confirmed" if self.printer.last_light_resent else "")
                else:
                    log.warning("Light %s (app button, not confirmed: printer still reports %s)", word, self.printer.light())
            except Exception as e:
                self.q.put(("fatal", f"light {word} failed: {e}"))
            finally:
                self.q.put(("light_done", word, ok))

        threading.Thread(target=run, daemon=True).start()

    def _light_done(self, word: str, ok: bool):
        self._light_pending = False
        self.btn_light.config(state="normal")
        now = self.printer.light() if self.printer else None
        self.v_light.set(f"Light: {now or '?'}" + ("" if ok else f"  (asked {word}: not confirmed)"))
        self.btn_light.config(text="Light off" if now == "on" else "Light on")

    def _on_close(self):
        if self._watching and not messagebox.askyesno(
                "Quit A1 Watchdog", "The watchdog is watching. Quit and stop watching?"):
            return
        self._stop.set()
        self.v_state.set("closing…")
        self.update_idletasks()
        try:
            if self.camera:
                self.camera.stop()
            if self.printer:
                self.printer.disconnect()
        except Exception:
            pass
        self._worker_thread.join(timeout=5)   # worker closes the guard on its way out
        self.destroy()


def main():
    app = WatchdogApp()
    app.mainloop()


if __name__ == "__main__":
    main()
