"""Local MQTT client for a Bambu Lab A1 (LAN / Developer Mode).

The printer runs an MQTT broker on port 8883 with TLS and a self-signed cert.
  user:      bblp
  password:  the LAN access code shown on the printer
  reports:   device/<SERIAL>/report   (printer -> us)
  commands:  device/<SERIAL>/request  (us -> printer)

The A1 sends partial (delta) reports, so we keep a merged copy of everything
seen under "print" and expose a small summary of the fields the watchdog uses.
"""

from __future__ import annotations

import json
import logging
import ssl
import threading
import time
from typing import Any, Callable

import paho.mqtt.client as mqtt

from .config import PrinterConfig

log = logging.getLogger(__name__)

# Fields surfaced by PrinterClient.summary()
SUMMARY_FIELDS = (
    "gcode_state",
    "mc_percent",
    "mc_remaining_time",
    "layer_num",
    "total_layer_num",
    "nozzle_temper",
    "nozzle_target_temper",
    "bed_temper",
    "bed_target_temper",
    "print_error",
    "hms",
    "subtask_name",
)

PRINT_COMMANDS = ("pause", "resume", "stop")

# Reply err_code seen when firmware with Bambu's authorization lock rejects
# LAN control because the printer is not in LAN-only + Developer Mode.
ERR_NOT_AUTHORIZED = 84033543


class CommandRefused(RuntimeError):
    pass

StateCallback = Callable[[dict[str, Any], dict[str, Any]], None]


class PrinterClient:
    """Thread-safe client. Call connect(), then read .state / send commands."""

    def __init__(self, cfg: PrinterConfig, client_id: str = "a1-watchdog"):
        self.cfg = cfg
        self.report_topic = f"device/{cfg.serial}/report"
        self.request_topic = f"device/{cfg.serial}/request"

        self._state: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._connected = threading.Event()
        self._got_report = threading.Event()
        self._callbacks: list[StateCallback] = []
        self._pending: dict[str, tuple[threading.Event, dict]] = {}
        # Start sequence ids high so replies don't collide with the printer's own.
        self._seq = int(time.time()) % 100000 * 10

        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=mqtt.MQTTv311,
        )
        self.last_light_request: tuple[str, float] | None = None  # (mode, when) of our last light command
        self.last_light_resent = False
        self._client.username_pw_set("bblp", cfg.access_code)
        # Printer uses a self-signed cert: encrypt, but don't verify.
        self._client.tls_set(cert_reqs=ssl.CERT_NONE)
        self._client.tls_insecure_set(True)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)

    # ---------- lifecycle ----------

    def connect(self, timeout: float = 10.0) -> None:
        log.info("Connecting to %s:%s", self.cfg.host, self.cfg.port)
        self._client.connect_async(self.cfg.host, self.cfg.port, keepalive=30)
        self._client.loop_start()
        if not self._connected.wait(timeout):
            self.disconnect()
            raise TimeoutError(
                f"Could not connect to printer at {self.cfg.host}:{self.cfg.port} "
                "(check IP, access code, and that LAN/Developer Mode is on)"
            )

    def disconnect(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()

    def __enter__(self) -> "PrinterClient":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    def wait_for_state(self, timeout: float = 10.0) -> bool:
        """Block until the first report has arrived."""
        return self._got_report.wait(timeout)

    # ---------- state ----------

    @property
    def state(self) -> dict[str, Any]:
        """Copy of the full merged 'print' state."""
        with self._lock:
            return json.loads(json.dumps(self._state))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {k: self._state.get(k) for k in SUMMARY_FIELDS}

    def add_callback(self, cb: StateCallback) -> None:
        """cb(delta, full_state) is called on every report (from the MQTT thread)."""
        self._callbacks.append(cb)

    # ---------- commands ----------

    def pushall(self) -> None:
        """Ask the printer for a full status report."""
        self._publish({"pushing": {"sequence_id": self._next_seq(),
                                   "command": "pushall",
                                   "version": 1, "push_target": 1}})

    def pause(self, ack_timeout: float = 5.0) -> dict | None:
        return self._print_command("pause", ack_timeout)

    def resume(self, ack_timeout: float = 5.0) -> dict | None:
        return self._print_command("resume", ack_timeout)

    def stop(self, ack_timeout: float = 5.0) -> dict | None:
        return self._print_command("stop", ack_timeout)

    def light(self) -> str | None:
        """Current mode of the chamber light ("on"/"off"), from lights_report."""
        with self._lock:
            for item in self._state.get("lights_report") or []:
                if item.get("node") == "chamber_light":
                    return item.get("mode")
        return None

    def set_light(self, on: bool, confirm_s: float = 3.0) -> bool:
        """Switch the chamber light (the A1's small LED by the camera).
        Waits for lights_report to show the new mode; if it doesn't within
        confirm_s, asks for a full report and resends once (the printer's
        reports can lag many seconds while it is busy, e.g. serving FTP).
        Returns True once confirmed."""
        if not self._connected.is_set():
            raise RuntimeError("Not connected to printer")
        mode = "on" if on else "off"
        self.last_light_request = (mode, time.time())
        self.last_light_resent = False
        for attempt in (1, 2):
            self.last_light_resent = attempt == 2
            log.debug("ledctrl chamber_light %s (attempt %d)", mode, attempt)
            self._publish({"system": {"sequence_id": self._next_seq(), "command": "ledctrl",
                                      "led_node": "chamber_light", "led_mode": mode,
                                      "led_on_time": 500, "led_off_time": 500,
                                      "loop_times": 0, "interval_time": 0}})
            deadline = time.time() + confirm_s
            while time.time() < deadline:
                if self.light() == mode:
                    self.last_light_request = (mode, time.time())
                    return True
                time.sleep(0.2)
            self.pushall()
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if self.light() == mode:
                    self.last_light_request = (mode, time.time())
                    return True
                time.sleep(0.2)
        return False

    def _print_command(self, command: str, ack_timeout: float) -> dict | None:
        """Send a print command and wait briefly for the printer's reply.

        Returns the reply (or None if none arrived in time).
        Raises CommandRefused if the printer replied with a non-zero err_code.
        """
        if command not in PRINT_COMMANDS:
            raise ValueError(command)
        if not self._connected.is_set():
            raise RuntimeError("Not connected to printer")
        seq = self._next_seq()
        ev = threading.Event()
        self._pending[seq] = (ev, {})
        log.warning("Sending print command: %s", command)
        self._publish({"print": {"sequence_id": seq, "command": command, "param": ""}})
        try:
            if not ev.wait(ack_timeout):
                return None
            reply = self._pending[seq][1]
        finally:
            self._pending.pop(seq, None)
        err = reply.get("err_code") or 0
        if err or reply.get("result", "").lower() == "fail":
            hint = (" (printer is not accepting LAN control: enable LAN Only Mode and "
                    "Developer Mode on the printer)" if err == ERR_NOT_AUTHORIZED else "")
            raise CommandRefused(f"printer refused '{command}': err_code {err}{hint}")
        return reply

    def _next_seq(self) -> str:
        self._seq += 1
        return str(self._seq)

    def _publish(self, payload: dict[str, Any]) -> None:
        info = self._client.publish(self.request_topic, json.dumps(payload), qos=1)
        info.wait_for_publish(timeout=5)

    # ---------- paho callbacks ----------

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            # 'Not authorized' / 'Bad user name or password' usually means wrong access code.
            log.error("MQTT connect failed: %s", reason_code)
            return
        log.info("Connected to printer")
        client.subscribe(self.report_topic, qos=0)
        self._connected.set()
        self.pushall()

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self._connected.clear()
        if reason_code != 0:
            log.warning("Disconnected from printer (%s); will retry", reason_code)

    def _on_message(self, client, userdata, msg):
        try:
            data = json.loads(msg.payload)
        except (ValueError, UnicodeDecodeError):
            log.debug("Ignoring non-JSON message on %s", msg.topic)
            return
        delta = data.get("print")
        if not isinstance(delta, dict):
            return  # e.g. "info"/"system" responses; not needed yet
        if delta.get("command") in PRINT_COMMANDS:
            # Reply to one of our commands, not a state update.
            pending = self._pending.get(str(delta.get("sequence_id")))
            if pending:
                pending[1].update(delta)
                pending[0].set()
            log.info("Printer reply: %s", {k: delta.get(k) for k in ("command", "result", "err_code", "reason")})
            return
        with self._lock:
            _deep_merge(self._state, delta)
            self._state["_updated_at"] = time.time()
            snapshot = json.loads(json.dumps(self._state))
        self._got_report.set()
        for cb in self._callbacks:
            try:
                cb(delta, snapshot)
            except Exception:  # never let a callback kill the MQTT thread
                log.exception("State callback failed")


def _deep_merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
