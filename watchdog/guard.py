"""Guard loop: camera -> failure detector -> smoothed score -> alerts.

It reads printer status (to score only while actually printing) and the camera.
On a sustained detection it logs, saves evidence frames and shows a desktop
notification. With auto_pause on, reaching the pause level also PAUSES the print
(verified, retried once). It never sends stop or resume. After an auto-pause it
stays disarmed until the print is resumed (or a new print starts).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .detector import Detection, FailureDetector, draw, frame_score

log = logging.getLogger(__name__)

from .config import data_dir

GUARD_DIR = data_dir() / "guard"


# ---------------------------------------------------------------- smoothing

@dataclass
class SmootherSettings:
    ewm_span: int = 12          # frames (~25-30 s at the A1's ~0.45 fps)
    frame_hit: float = 0.2      # a frame "hits" if its score >= this
    window: int = 6             # look at the last M frames ...
    warn_hits: int = 4          # ... warn needs N hits in them
    pause_hits: int = 5
    warn_level: float = 0.38    # Obico's THRESHOLD_LOW
    pause_level: float = 0.78   # Obico's THRESHOLD_HIGH
    # Second, slower pause trigger: plain mean of the last `slow_window` frame
    # scores. Catches failures the detector only sees in every other frame
    # (bed motion/blur), which keep the EWM below pause_level. 0 = off.
    # Tuned 2026-12-16 on two real failures: run 2 caught at 22:43:53 (vs
    # 22:53:22 with EWM only); normal stretches peaked at 0.31 / 0.14.
    slow_window: int = 50       # frames (~2 min at ~0.43 fps)
    slow_level: float = 0.0


@dataclass
class Smoother:
    """Exponentially weighted mean of per-frame scores + an N-of-M hit rule.
    A single spike can't raise an alert: both conditions must hold."""
    s: SmootherSettings = field(default_factory=SmootherSettings)
    ewm: float = 0.0
    n: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=128))

    def reset(self) -> None:
        self.ewm, self.n = 0.0, 0
        self.recent.clear()

    def slow_mean(self) -> float:
        r = list(self.recent)[-self.s.slow_window:]
        return sum(r) / len(r) if r else 0.0

    def update(self, score: float) -> str:
        """Feed one frame's score; returns 'ok', 'warn' or 'pause'."""
        alpha = 2.0 / (self.s.ewm_span + 1)
        self.ewm = score if self.n == 0 else alpha * score + (1 - alpha) * self.ewm
        self.n += 1
        self.recent.append(score)
        hits = sum(1 for x in list(self.recent)[-self.s.window:] if x >= self.s.frame_hit)
        if self.ewm >= self.s.pause_level and hits >= self.s.pause_hits:
            return "pause"
        if self.s.slow_level > 0 and len(self.recent) >= self.s.slow_window:
            if self.slow_mean() >= self.s.slow_level:
                return "pause"
        if self.ewm >= self.s.warn_level and hits >= self.s.warn_hits:
            return "warn"
        return "ok"


# ---------------------------------------------------------------- alerts

def notify(title: str, body: str) -> None:
    """Desktop pop-up, best effort and non-blocking, no extra packages: a toast via
    PowerShell on Windows, osascript on macOS, notify-send on Linux (if installed)."""
    if sys.platform == "darwin":
        # Text goes in through the environment, so no AppleScript quoting is needed.
        script = 'display notification (system attribute "WD_BODY") with title (system attribute "WD_TITLE")'
        _spawn(["osascript", "-e", script], dict(os.environ, WD_TITLE=title, WD_BODY=body))
        return
    if sys.platform != "win32":
        if shutil.which("notify-send"):
            _spawn(["notify-send", "--app-name=A1 Watchdog", "--", title, body])
        return
    ps = (
        "$x=[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]"
        "::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        "$t=$x.GetElementsByTagName('text');"
        "[void]$t.Item(0).AppendChild($x.CreateTextNode($env:WD_TITLE));"
        "[void]$t.Item(1).AppendChild($x.CreateTextNode($env:WD_BODY));"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
        "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe')"
        ".Show([Windows.UI.Notifications.ToastNotification]::new($x))"
    )
    env = dict(os.environ, WD_TITLE=title, WD_BODY=body)  # passed via env: no quoting issues
    _spawn(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], env)


def _spawn(args: list[str], env: dict | None = None) -> None:
    try:
        subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:
        log.warning("desktop notification failed: %s", e)


# ---------------------------------------------------------------- guard core

class Guard:
    def __init__(self, detector: FailureDetector, roi, out_dir: Path,
                 settings: SmootherSettings | None = None, use_notify: bool = True,
                 cooldown: float = 120.0, bed_checker=None, auto_pause: bool = False,
                 printer=None):
        self.det = detector
        self.bed = bed_checker
        self.auto_pause = auto_pause
        self.printer = printer      # needed for auto_pause: .pause() and .summary()
        self.armed = True           # False after an auto-pause until resumed / new print
        if auto_pause and printer is None:
            raise ValueError("auto_pause needs a printer")
        self.roi = roi             # fixed area, or the Z=0 area when it tracks Z
        self.detector_config = None # set a DetectorConfig to make the area follow print height
        self.last_roi = roi
        self.smoother = Smoother(settings or SmootherSettings())
        self.out_dir = out_dir
        self.use_notify = use_notify
        self.cooldown = cooldown
        self._last_alert: dict[str, float] = {}
        self.on_event = None        # optional callback(event dict), e.g. phone/remote alert
        self.save_frames = False    # save every frame while printing to out_dir/frames/
        self.shadow = None          # our own model (watchdog.shadow.ShadowModel): watch only, never acts
        self.last_shadow = None
        self.counts = {"frames": 0, "scored": 0, "warn": 0, "pause": 0, "auto_paused": 0}
        out_dir.mkdir(parents=True, exist_ok=True)
        self._csv_f = open(out_dir / "scores.csv", "a", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_f)
        if self._csv_f.tell() == 0:
            self._csv.writerow(["time", "gcode_state", "layer", "score", "ewm", "level", "boxes", "ours"])

    def close(self) -> None:
        self._csv_f.close()

    def reset(self) -> None:
        self.smoother.reset()

    def roi_for(self, status: dict):
        """Watched area for this frame. The camera rides up with Z, so the plate
        drops down the image as the print grows; with a DetectorConfig the area's
        bottom edge follows (status['z_mm'], else layer x 0.2 mm)."""
        if self.detector_config is None:
            return self.roi
        z = status.get("z_mm")
        if z is None and status.get("layer_num"):
            z = 0.2 * float(status["layer_num"])
        return self.detector_config.roi_at(z)

    def process(self, ts: float, jpeg: bytes, status: dict) -> str:
        """Score one frame. Returns 'skip', 'ok', 'warn' or 'pause'."""
        self.counts["frames"] += 1
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            log.warning("undecodable camera frame skipped")
            return "skip"
        roi = self.roi_for(status)
        self.last_roi = roi
        dets = self.det.detect(img, roi=roi)
        score = frame_score(dets)
        level = self.smoother.update(score)
        self.counts["scored"] += 1
        ours = None
        if self.shadow is not None:       # watch only: logged and charted, never pauses or alerts
            try:
                z = status.get("z_mm")
                if z is None and status.get("layer_num"):
                    z = 0.2 * float(status["layer_num"])
                ours = self.shadow.score(img, z)
            except Exception as e:
                log.warning("own model failed on a frame (%s) - watch-only scoring off", e)
                self.shadow = None
        self.last_shadow = ours
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
        self._csv.writerow([stamp, status.get("gcode_state"), status.get("layer_num"),
                            f"{score:.3f}", f"{self.smoother.ewm:.3f}", level,
                            json.dumps([[round(d.conf, 3), list(d.box)] for d in dets]),
                            "" if ours is None else f"{ours:.3f}"])
        self._csv_f.flush()
        log.debug("score %.3f ewm %.3f -> %s", score, self.smoother.ewm, level)
        if level != "ok":
            self.counts[level] += 1
            action = None
            if level == "pause" and self.auto_pause and self.armed:
                action = self._do_pause()
            self._alert(level, ts, jpeg, img, dets, score, status, action)
        return level

    def _do_pause(self) -> str:
        """Send pause and confirm the printer reports PAUSE; retry once. Never stop."""
        from .printer import CommandRefused
        self.armed = False
        for attempt in (1, 2):
            if self.printer.summary().get("gcode_state") != "RUNNING":
                return "not sent (printer no longer RUNNING)"
            try:
                log.warning("AUTO-PAUSE: sending pause (attempt %d)", attempt)
                self.printer.pause()
            except CommandRefused as e:
                log.error("AUTO-PAUSE refused by printer: %s", e)
                return f"pause REFUSED: {e}"
            except Exception as e:
                log.error("AUTO-PAUSE send failed: %s", e)
            deadline = time.time() + 15
            while time.time() < deadline:
                if self.printer.summary().get("gcode_state") == "PAUSE":
                    self.counts["auto_paused"] += 1
                    log.warning("AUTO-PAUSE: printer confirms PAUSE")
                    return "PAUSED (printer confirmed)"
                time.sleep(0.5)
        log.error("AUTO-PAUSE: printer did not report PAUSE after 2 attempts")
        return "pause sent but NOT confirmed - check the printer!"

    def check_bed(self, ts: float, jpeg: bytes, status: dict) -> str:
        """Run the 'is the bed clear?' check on a parked-bed frame.
        Returns the verdict ('clear', 'objects', 'not_comparable', 'no_reference')."""
        if self.bed is None:
            return "no_reference"
        from .bedcheck import draw_result
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return "not_comparable"
        res = self.bed.check(img)
        log.info("bed check: %s (%s; photo match %.2f)", res.verdict, res.reason, res.corr)
        if res.verdict != "objects":
            return res.verdict
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + "-bed-not-clear"
        ev_dir = self.out_dir / "events"
        ev_dir.mkdir(exist_ok=True)
        (ev_dir / f"{name}.jpg").write_bytes(jpeg)
        cv2.imwrite(str(ev_dir / f"{name}-annotated.jpg"), draw_result(img, self.bed, res))
        event = {"time": name, "level": "bed_not_clear", "action": "none (warn-only)",
                 "objects": [list(o) for o in res.objects], "job": status.get("subtask_name"),
                 "frame": str(ev_dir / f"{name}.jpg")}
        with open(self.out_dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        log.warning("BED NOT CLEAR: %d object(s) on the plate as the print starts. Evidence: %s",
                    len(res.objects), ev_dir / f"{name}-annotated.jpg")
        if self.use_notify:
            notify("A1 watchdog: bed not clear!",
                   f"{len(res.objects)} object(s) on the plate as a print starts. Check the bed.")
        return res.verdict

    def _alert(self, level, ts, jpeg, img, dets: list[Detection], score, status, action=None) -> None:
        now = time.time()
        # A 'pause' always fires even within a warn cooldown; repeats are rate-limited
        # (but an auto-pause action is always recorded).
        if action is None and now - self._last_alert.get(level, 0) < self.cooldown:
            return
        self._last_alert[level] = now
        if level == "pause":
            self._last_alert["warn"] = now
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + f"-{level}"
        ev_dir = self.out_dir / "events"
        ev_dir.mkdir(exist_ok=True)
        (ev_dir / f"{name}.jpg").write_bytes(jpeg)
        label = f"{level.upper()} score {score:.2f} ewm {self.smoother.ewm:.2f} layer {status.get('layer_num')}"
        cv2.imwrite(str(ev_dir / f"{name}-annotated.jpg"), draw(img, dets, label, roi=self.last_roi))
        if action:
            what = f"print failure - {action}"
        elif level == "pause":
            what = ("would PAUSE (warn-only mode, nothing sent)" if not self.auto_pause
                    else "failure still detected (already paused once; waiting for you)")
        else:
            what = "possible print failure"
        event = {"time": name, "level": level, "action": action or "none", "score": round(score, 3),
                 "ewm": round(self.smoother.ewm, 3), "recent": [round(x, 3) for x in list(self.smoother.recent)[-6:]],
                 "gcode_state": status.get("gcode_state"), "layer": status.get("layer_num"),
                 "progress": status.get("mc_percent"), "job": status.get("subtask_name"),
                 "frame": str(ev_dir / f"{name}.jpg")}
        with open(self.out_dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        log.warning("%s: %s (score %.2f, ewm %.2f) evidence: %s", level.upper(), what, score,
                    self.smoother.ewm, ev_dir / f"{name}-annotated.jpg")
        if self.use_notify:
            notify(f"A1 watchdog: {what}",
                   f"layer {status.get('layer_num')}/{status.get('total_layer_num')}, "
                   f"score {self.smoother.ewm:.2f}. Check the printer.")
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:
                log.exception("on_event callback failed")


PRINTING_STATES = ("RUNNING", "PREPARE", "SLICING", "PAUSE")


def should_score(status: dict) -> bool:
    return status.get("gcode_state") == "RUNNING" and (status.get("layer_num") or 0) >= 1


# ---------------------------------------------------------------- runners

class LiveGuard:
    """Per-frame guard logic for a live printer: decides when to score, runs the
    bed check at print start, resets smoothing between prints. Never sends
    print commands. Feed it every camera frame with step()."""

    def __init__(self, guard: Guard):
        self.guard = guard
        self.was_scoring = False
        self.last_job = None
        self.idle_frame = None      # latest frame while not printing (bed parked)
        self.prev_state = None
        self.bed_pending = 0        # frames left to try the bed check at print start
        self.last_bed = None        # last bed-check verdict at a print start
        self.dark_since = None      # when frames got too dark to see the print
        self.dark_alerted = False
        self.light_tried = False    # switched the A1's light on for this print already
        self.job = None             # parsed job file (watchdog.jobfile.JobInfo) of the current print
        self.risk = None            # its pre-print risk assessment

    def step(self, frame: tuple[float, bytes], status: dict) -> str:
        """Returns 'idle' (not scoring) or the guard level ('ok'/'warn'/'pause'/'skip')."""
        g = self.guard
        state = status.get("gcode_state")
        printing = state in PRINTING_STATES
        if not printing:
            self.idle_frame = frame
            self.bed_pending = 0
        elif self.prev_state is not None and self.prev_state not in PRINTING_STATES and g.bed is not None:
            # A print just started: check the bed as it was just before
            # (parked), else try the next few frames while it's preparing.
            v = "not_comparable"
            if self.idle_frame and frame[0] - self.idle_frame[0] < 180:
                v = g.check_bed(self.idle_frame[0], self.idle_frame[1], status)
            self.last_bed = v
            self.bed_pending = 0 if v != "not_comparable" else 10
        elif self.bed_pending and (status.get("layer_num") or 0) < 1:
            self.bed_pending -= 1
            v = g.check_bed(frame[0], frame[1], status)
            self.last_bed = v
            if v != "not_comparable":
                self.bed_pending = 0
            elif self.bed_pending == 0:
                log.info("bed check skipped: never saw the bed in its parked position")
        scoring = should_score(status)
        job = status.get("subtask_name")
        if job != self.last_job:          # new print: start smoothing fresh
            g.reset()
            g.armed = True
            self.last_job = job
            self.job = self.risk = None
            self.light_tried = False
            if job and printing and g.printer is not None and hasattr(g.printer, "cfg"):
                threading.Thread(target=self._load_job, args=(job, status), daemon=True).start()
        if state == "RUNNING" and self.prev_state == "PAUSE" and not g.armed:
            g.armed = True                # resumed by a person: watch again
            log.info("print resumed - auto-pause active again")
        if scoring and not self.was_scoring:
            log.info("printing (layer %s) - watching", status.get("layer_num"))
        if not scoring and self.was_scoring:  # paused/finished: forget old evidence
            g.reset()
            log.info("not printing now (printer %s, layer %s) - scoring paused", state, status.get("layer_num"))
        self.was_scoring = scoring
        self.prev_state = state
        if g.save_frames and printing:
            fd = g.out_dir / "frames"
            fd.mkdir(exist_ok=True)
            stamp = time.strftime("%H%M%S", time.localtime(frame[0])) + f"-{int(frame[0] * 1000) % 1000:03d}"
            (fd / f"{stamp}-L{status.get('layer_num') or 0}.jpg").write_bytes(frame[1])
        if not scoring:
            self.dark_since, self.dark_alerted = None, False
            return "idle"
        if self._too_dark(frame, status):
            return "dark"
        if self.job is not None and status.get("layer_num"):
            status = dict(status, z_mm=self.job.height_at_layer(int(status["layer_num"])))
        return g.process(frame[0], frame[1], status)

    def _load_job(self, job_name: str, status: dict) -> None:
        """Fetch the job's G-code from the printer (read-only FTPS), parse it and
        warn if the plate looks likely to fail (many small / low-contact parts)."""
        from .jobfile import assess_risk, fetch_job, parse_gcode
        try:
            path = fetch_job(self.guard.printer.cfg, job_name, self.guard.out_dir.parent.parent / "jobs")
            self.job = parse_gcode(path)
            self.risk = assess_risk(self.job)
        except Exception as e:
            log.info("couldn't read the job file for %s: %s", job_name, e)
            return
        log.info("job: %d parts, %d layers; risk %s", len(self.job.parts), self.job.total_layers, self.risk.level)
        if self.risk.level == "ok":
            return
        ev = {"time": time.strftime("%Y%m%d-%H%M%S") + "-risk", "level": "risk", "action": "none",
              "risk": self.risk.level, "summary": self.risk.summary, "job": job_name,
              "risky_parts": self.risk.risky_parts[:10]}
        with open(self.guard.out_dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")
        log.warning("PRINT RISK %s: %s", self.risk.level.upper(), self.risk.summary)
        if self.guard.use_notify:
            notify(f"A1 watchdog: risky print ({self.risk.level})", self.risk.summary[:200])
        if self.guard.on_event:
            self.guard.on_event(ev)

    def _too_dark(self, frame, status, level: float = 35.0, after_s: float = 60.0) -> bool:
        """With the room dark the camera sees nothing and the detector scores 0.
        First switch on the A1's own light (once per print, left on); alert
        once per dark spell only if it's still too dark after_s later."""
        img = cv2.imdecode(np.frombuffer(frame[1], np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if img is None or float(img[: img.shape[0] * 45 // 100].mean()) >= level:
            if self.dark_since is not None:
                log.info("camera image bright enough again - watching")
            self.dark_since, self.dark_alerted = None, False
            return False
        if self.dark_since is None:
            self.dark_since = frame[0]
            self._light_on(status)
        if not self.dark_alerted and frame[0] - self.dark_since >= after_s:
            self.dark_alerted = True
            lit = " even with the printer's light on" if self.light_tried else ""
            log.warning("TOO DARK: can't see the print%s - failures can't be detected", lit)
            if self.guard.use_notify:
                notify("A1 watchdog: too dark to watch",
                       f"The camera can't see the print{lit}. Turn on a light near the printer.")
            ev = {"time": time.strftime("%Y%m%d-%H%M%S", time.localtime(frame[0])) + "-dark", "level": "dark",
                  "action": "none", "layer": status.get("layer_num"), "job": status.get("subtask_name")}
            with open(self.guard.out_dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
            if self.guard.on_event:
                self.guard.on_event(ev)
        return True


    def _light_on(self, status: dict) -> None:
        """Too dark: switch on the A1's light (once per print) in the background."""
        p = self.guard.printer
        if self.light_tried or p is None or not hasattr(p, "set_light"):
            return
        self.light_tried = True
        if p.light() == "on":
            return

        def go():
            try:
                ok = p.set_light(True)
                log.warning("Light on (auto: too dark%s)", ", resent, confirmed" if ok and getattr(p, "last_light_resent", False)
                            else "" if ok else ", not confirmed by the printer")
            except Exception as e:
                log.info("couldn't switch the printer's light on: %s", e)
        threading.Thread(target=go, daemon=True).start()


def run_live(printer, camera, guard: Guard, camera_timeout: float = 60.0,
             stop: "threading.Event | None" = None) -> None:
    """Main loop until Ctrl+C or stop is set. Never sends print commands."""
    camera.start()
    lg = LiveGuard(guard)
    last_ts = time.time()
    last_frame_ts = 0.0
    camera_down_alerted = False
    log.info("guard running (warn-only). Ctrl+C to stop. Logs: %s", guard.out_dir)
    try:
        while not (stop and stop.is_set()):
            frame = camera.wait_for_frame(after=last_frame_ts, timeout=1.0)
            status = printer.summary()
            if frame is None:
                if (time.time() - last_ts > camera_timeout and status.get("gcode_state") == "RUNNING"
                        and not camera_down_alerted):
                    log.warning("no camera frame for %.0fs while printing", camera_timeout)
                    if guard.use_notify:
                        notify("A1 watchdog: camera down", "No camera frames while printing; not watching.")
                    camera_down_alerted = True
                continue
            camera_down_alerted = False
            last_ts = time.time()
            last_frame_ts = frame[0]
            lg.step(frame, status)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()


def run_replay(files: Iterable[Path], guard: Guard) -> list[tuple[str, float, float, str]]:
    """Feed saved frames through the guard as if printing (layer 1+)."""
    rows = []
    status = {"gcode_state": "RUNNING", "layer_num": 1, "total_layer_num": None, "subtask_name": "replay"}
    for f in files:
        ts = f.stat().st_mtime
        level = guard.process(ts, f.read_bytes(), status)
        rows.append((f.name, frame_score_last(guard), guard.smoother.ewm, level))
    return rows


def frame_score_last(guard: Guard) -> float:
    return guard.smoother.recent[-1] if guard.smoother.recent else 0.0
