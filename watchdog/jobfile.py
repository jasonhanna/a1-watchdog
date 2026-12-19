"""Read the print job itself: fetch it from the printer and parse the G-code.

The A1 (LAN/Developer Mode) serves its storage over implicit FTPS on port 990
(user bblp + LAN access code). Jobs sent from Studio/Handy land in cache/ as
"<name>_plate_N.gcode" (or a .gcode.3mf containing Metadata/plate_N.gcode).

From Bambu Studio G-code we get, per object (part):
  - its label id (the same id the printer uses for "skip object"),
  - max height, first-layer footprint (bbox, convex hull, extruded area),
  - which layers it's printed on,
and per layer: z height. That gives "what should be on the plate, where, how
tall" for every layer - used for a pre-print risk check and later for
footprint masks / camera calibration.

Read-only: this module never sends printer commands.
"""

from __future__ import annotations

import ftplib
import io
import re
import ssl
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PrinterConfig


# ------------------------------------------------------------------ FTPS fetch

class _ImplicitFTPS(ftplib.FTP_TLS):
    """Implicit FTPS (TLS from the first byte), reusing the TLS session on the
    data channel as the printer requires."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._sock = None

    @property
    def sock(self):
        return self._sock

    @sock.setter
    def sock(self, value):
        if value is not None and not isinstance(value, ssl.SSLSocket):
            value = self.context.wrap_socket(value)
        self._sock = value

    def ntransfercmd(self, cmd, rest=None):
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        return self.context.wrap_socket(conn, session=self.sock.session), size


def _connect(cfg: PrinterConfig, timeout: float = 30) -> _ImplicitFTPS:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE     # printer cert is self-signed
    f = _ImplicitFTPS(context=ctx, timeout=timeout)
    f.connect(cfg.host, 990)
    f.login("bblp", cfg.access_code)
    f.prot_p()
    return f


def fetch_job(cfg: PrinterConfig, subtask_name: str, dest_dir: Path, plate: int | None = None) -> Path:
    """Download the G-code for the job named like `subtask_name` ("X.3mf")
    from the printer's cache/ into dest_dir; returns the local .gcode path."""
    base = re.sub(r"\.(gcode\.)?3mf$", "", subtask_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    f = _connect(cfg)
    try:
        names = f.nlst("cache")
        names = [n.split("/")[-1] for n in names]
        gc = [n for n in names if n.startswith(base + "_plate_") and n.endswith(".gcode")]
        if plate is not None:
            gc = [n for n in gc if n == f"{base}_plate_{plate}.gcode"]
        if gc:
            name = sorted(gc)[-1]
            out = dest_dir / name
            with open(out, "wb") as fh:
                f.retrbinary(f"RETR cache/{name}", fh.write)
            return out
        # A job sent from Bambu Studio ("Print plate") lands in the SD card's
        # root as X.gcode.3mf (cache/ then only holds a small .bbl pointer).
        wanted = (base + ".gcode.3mf", base + ".3mf")
        three = [f"cache/{n}" for n in names if n in wanted]
        if not three:
            root = [n.split("/")[-1] for n in f.nlst("/")]
            three = [n for n in root if n in wanted]
        if not three:
            raise FileNotFoundError(f"no job file for {subtask_name!r} on the printer (cache/ or /)")
        buf = io.BytesIO()
        f.retrbinary(f"RETR {three[0]}", buf.write)
    finally:
        try:
            f.quit()
        except Exception:
            pass
    with zipfile.ZipFile(buf) as z:
        inner = sorted(n for n in z.namelist() if re.match(r"Metadata/plate_\d+\.gcode$", n))
        if plate is not None:
            inner = [n for n in inner if n == f"Metadata/plate_{plate}.gcode"]
        if not inner:
            raise FileNotFoundError(f"{three[0]} has no plate G-code")
        out = dest_dir / f"{base}_{Path(inner[-1]).stem}.gcode"
        out.write_bytes(z.read(inner[-1]))
    return out


# ------------------------------------------------------------------ G-code parse

@dataclass
class PartInfo:
    label_id: int
    max_height: float = 0.0
    first_layer_xy: list = field(default_factory=list, repr=False)   # extrusion endpoints on layer 1
    first_layer_area: float = 0.0     # mm^2, extruded length x line width on layer 1
    layers: int = 0

    @property
    def bbox(self):
        if not self.first_layer_xy:
            return None
        a = np.array(self.first_layer_xy)
        return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())

    def hull(self):
        """Convex hull of the first-layer footprint (mm, bed coordinates)."""
        if len(self.first_layer_xy) < 3:
            return None
        import cv2
        pts = np.array(self.first_layer_xy, np.float32)
        return cv2.convexHull(pts).reshape(-1, 2)


@dataclass
class JobInfo:
    path: Path
    total_layers: int
    layer_z: dict                      # layer number -> z (mm)
    parts: dict                        # label id -> PartInfo
    print_time: str = ""

    def height_at_layer(self, layer: int) -> float:
        return self.layer_z.get(layer, 0.0)


_G1 = re.compile(r"^G1\b(.*)")
_AX = re.compile(r"([XYZE])(-?\d*\.?\d+)")


def parse_gcode(path: str | Path) -> JobInfo:
    path = Path(path)
    parts: dict[int, PartInfo] = {}
    layer_z: dict[int, float] = {}
    total_layers = 0
    print_time = ""
    layer = 0
    z_height = 0.0
    obj: int | None = None
    x = y = 0.0
    width = 0.45
    absolute = True
    heights_hdr: list[float] = []
    unlabeled = PartInfo(0)
    unlabeled_last_layer = 0
    ids_hdr: list[int] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(";"):
                s = line[1:].strip()
                if s.startswith("Z_HEIGHT:"):
                    z_height = float(s.split(":")[1])
                elif s.startswith("layer num/total_layer_count:"):
                    a, b = s.split(":")[1].strip().split("/")
                    layer, total_layers = int(a), int(b)
                    layer_z[layer] = z_height
                elif s.startswith("start printing object, unique label id:"):
                    obj = int(s.rsplit(":", 1)[1])
                    p = parts.setdefault(obj, PartInfo(obj))
                    p.layers += 1
                    p.max_height = max(p.max_height, z_height)
                elif s.startswith("stop printing object"):
                    obj = None
                elif s.startswith("LINE_WIDTH:"):
                    try:
                        width = float(s.split(":")[1])
                    except ValueError:
                        pass
                elif s.startswith("model label id:"):
                    ids_hdr = [int(v) for v in s.split(":")[1].split(",") if v.strip()]
                elif s.startswith("object max height:"):
                    heights_hdr = [float(v) for v in s.split(":")[1].split(",") if v.strip()]
                elif s.startswith("model printing time:") or s.startswith("total estimated time"):
                    print_time = s
                continue
            if line.startswith("G90"):
                absolute = True
            elif line.startswith("G91"):
                absolute = False
            m = _G1.match(line)
            if not m:
                continue
            ax = dict((k, float(v)) for k, v in _AX.findall(m.group(1).split(";")[0]))
            nx, ny = x, y
            if absolute:
                nx, ny = ax.get("X", x), ax.get("Y", y)
            e = ax.get("E", 0.0)
            if layer >= 1 and e > 0 and ("X" in ax or "Y" in ax):
                # Files sliced without object labels: everything goes to pseudo-part 0
                # (dropped below if the file does label its objects).
                p = parts[obj] if obj is not None else unlabeled
                if obj is None:
                    unlabeled.max_height = max(unlabeled.max_height, z_height)
                    if layer != unlabeled_last_layer:
                        unlabeled.layers += 1
                        unlabeled_last_layer = layer
                if layer == 1:
                    p.first_layer_xy.append((nx, ny))
                    p.first_layer_area += float(np.hypot(nx - x, ny - y)) * width
            x, y = nx, ny
    if not parts and unlabeled.first_layer_xy:
        parts[0] = unlabeled                       # whole plate as one part
    for i, h in zip(ids_hdr, heights_hdr):        # slicer's own heights are exact
        if i in parts:
            parts[i].max_height = h
    return JobInfo(path, total_layers, layer_z, parts, print_time)


# ------------------------------------------------------------------ risk check

@dataclass
class Risk:
    level: str                 # "ok", "caution", "high"
    summary: str
    risky_parts: list          # (label_id, contact_mm2, height_mm, ratio)


def assess_risk(job: JobInfo, small_contact_mm2: float = 60.0, tall_ratio: float = 1.5) -> Risk:
    """Flag parts likely to break loose: small first-layer contact, tall for
    their base (height / sqrt(contact area)), and many such parts on one plate."""
    risky = []
    for p in job.parts.values():
        a = max(p.first_layer_area, 1e-6)
        ratio = p.max_height / np.sqrt(a)
        if a < small_contact_mm2 or ratio > tall_ratio:
            risky.append((p.label_id, round(a, 1), p.max_height, round(float(ratio), 2)))
    risky.sort(key=lambda r: -r[3])
    n, total = len(risky), len(job.parts)
    if n == 0:
        return Risk("ok", f"{total} part(s); none look likely to break loose.", [])
    level = "high" if n >= 5 or n / max(total, 1) >= 0.3 else "caution"
    smallest = min(r[1] for r in risky)
    summary = (f"{n} of {total} parts have a small contact area or are tall for their base "
               f"(smallest contact {smallest:.0f} mm²). They can break off the plate and get dragged "
               f"around - consider a brim, glue stick, a clean plate, or slower first layers.")
    return Risk(level, summary, risky)
