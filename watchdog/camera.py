"""Read-only JPEG stream from the A1 / A1 mini / P1 built-in camera.

These printers have no RTSP. The camera is served on TCP 6000 over TLS
(self-signed cert). After connecting, the client sends an 80-byte auth packet:

    <I 0x40> <I 0x3000> <I 0> <I 0> username(32, NUL-padded) access_code(32)

and the printer then streams frames, each a 16-byte header (first 4 bytes:
little-endian payload size) followed by one JPEG (FFD8 ... FFD9).

Protocol as implemented by ha-bambulab (pybambu/bambu_client.py,
ChamberImageThread). The printer only allows a few concurrent viewers, so
always close the socket when done.
"""

from __future__ import annotations

import logging
import socket
import ssl
import struct
import threading
import time
from collections.abc import Iterator

from .config import PrinterConfig

log = logging.getLogger(__name__)

CAMERA_PORT = 6000
USERNAME = "bblp"
HEADER_SIZE = 16
MAX_FRAME_BYTES = 8 * 1024 * 1024  # sanity limit
JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"


def _tls_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # printer uses a self-signed cert
    # Some Bambu firmware never answers a TLS 1.3 ClientHello.
    ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _auth_packet(access_code: str) -> bytes:
    user = USERNAME.encode("ascii")
    code = access_code.encode("ascii")
    if len(user) > 32 or len(code) > 32:
        raise ValueError("username/access code too long for camera auth packet")
    return (
        struct.pack("<IIII", 0x40, 0x3000, 0, 0)
        + user.ljust(32, b"\0")
        + code.ljust(32, b"\0")
    )


class CameraClient:
    """Connects to the printer camera and yields JPEG frames.

    Usage:
        cam = CameraClient(cfg)
        ts, jpeg = cam.grab()
        for ts, jpeg in cam.frames(): ...

    Or keep the latest frame in a background thread:
        with CameraClient(cfg) as cam:
            cam.start()
            ts, jpeg = cam.latest(max_age=10)
    """

    def __init__(
        self,
        cfg: PrinterConfig,
        port: int = CAMERA_PORT,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
    ) -> None:
        self.cfg = cfg
        self.port = port
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._sock: ssl.SSLSocket | None = None
        self._lock = threading.Lock()
        self._latest: tuple[float, bytes] | None = None
        self._new_frame = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frame_count = 0

    # -- connection -------------------------------------------------------
    def _connect(self) -> ssl.SSLSocket:
        raw = socket.create_connection((self.cfg.host, self.port), timeout=self.connect_timeout)
        try:
            sock = _tls_context().wrap_socket(raw, server_hostname=self.cfg.host)
            sock.settimeout(self.read_timeout)
            sock.sendall(_auth_packet(self.cfg.access_code))
        except Exception:
            raw.close()
            raise
        log.debug("camera connected to %s:%d", self.cfg.host, self.port)
        return sock

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    @staticmethod
    def _recv_exact(sock: ssl.SSLSocket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("camera stream closed by printer")
            buf += chunk
        return bytes(buf)

    def _read_frame(self, sock: ssl.SSLSocket) -> bytes:
        header = self._recv_exact(sock, HEADER_SIZE)
        size = struct.unpack_from("<I", header, 0)[0]
        if size <= 0 or size > MAX_FRAME_BYTES:
            raise ConnectionError(f"bad camera frame size {size}")
        payload = self._recv_exact(sock, size)
        if not payload.startswith(JPEG_START) or not payload.endswith(JPEG_END):
            raise ConnectionError("camera frame is not a complete JPEG")
        return payload

    # -- public API ---------------------------------------------------------
    def frames(self, reconnect: bool = True, max_backoff: float = 60.0) -> Iterator[tuple[float, bytes]]:
        """Yield (unix_timestamp, jpeg_bytes) forever, reconnecting on errors.

        With reconnect=False, connection errors propagate to the caller.
        Stops when stop() is called.
        """
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self._sock = self._connect()
                while not self._stop.is_set():
                    jpeg = self._read_frame(self._sock)
                    backoff = 1.0
                    self.frame_count += 1
                    yield time.time(), jpeg
            except (OSError, ConnectionError, ssl.SSLError) as e:
                if self._stop.is_set():
                    return
                if not reconnect:
                    raise
                log.warning("camera error (%s); reconnecting in %.0fs", e, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, max_backoff)
            finally:
                self.close()

    def grab(self, timeout: float | None = None) -> tuple[float, bytes]:
        """Connect, return one frame, disconnect."""
        old = self.read_timeout
        if timeout is not None:
            self.read_timeout = timeout
        try:
            gen = self.frames(reconnect=False)
            try:
                return next(gen)
            finally:
                gen.close()
        finally:
            self.read_timeout = old

    # -- background thread --------------------------------------------------
    def start(self) -> None:
        """Run frames() in a daemon thread, keeping only the latest frame."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        for ts, jpeg in self.frames(reconnect=True):
            with self._new_frame:
                self._latest = (ts, jpeg)
                self._new_frame.notify_all()

    def latest(self, max_age: float | None = None) -> tuple[float, bytes] | None:
        """Most recent frame, or None if none yet / older than max_age seconds."""
        with self._lock:
            f = self._latest
        if f is None or (max_age is not None and time.time() - f[0] > max_age):
            return None
        return f

    def wait_for_frame(self, after: float = 0.0, timeout: float = 30.0) -> tuple[float, bytes] | None:
        """Block until a frame newer than `after` (unix ts) arrives."""
        deadline = time.time() + timeout
        with self._new_frame:
            while self._latest is None or self._latest[0] <= after:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._new_frame.wait(remaining)
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        self.close()  # unblocks a pending recv
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        self._thread = None

    def __enter__(self) -> "CameraClient":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
