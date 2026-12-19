"""Load printer settings from config.toml (never committed)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


@dataclass(frozen=True)
class PrinterConfig:
    host: str
    serial: str
    # repr=False keeps the access code out of logs, tracebacks and print().
    access_code: str = field(repr=False)
    port: int = 8883


def load_config(path: str | Path | None = None) -> PrinterConfig:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config.example.toml to config.toml and fill it in."
        )
    with path.open("rb") as f:
        data = tomllib.load(f)
    p = data.get("printer", {})
    missing = [k for k in ("host", "serial", "access_code") if not p.get(k)]
    if missing:
        raise ValueError(f"config.toml [printer] is missing: {', '.join(missing)}")
    return PrinterConfig(
        host=str(p["host"]),
        serial=str(p["serial"]),
        access_code=str(p["access_code"]),
        port=int(p.get("port", 8883)),
    )


# Default region of interest for the A1 built-in camera (1536x1080): the bed
# and the space above it. Excludes the lower part of the frame (printer body
# and the purge-scrap area at the bottom-left), which caused false hits.
DEFAULT_ROI = (0, 0, 1536, 560)


# The A1's camera rides up with the gantry: as Z rises the plate (and printer
# base) move DOWN the image while the nozzle / top of the print stays put.
# Measured 2026-12-16 from the printer's fixed green LED over Z 0.3-22.6 mm:
# 7.52 px per mm (residual 3.8 px). The watched area keeps its top and extends
# its bottom edge by this much, capped above the purge-scrap area.
Z_PX_PER_MM = 7.52
ROI_MAX_Y = 1000


@dataclass(frozen=True)
class DetectorConfig:
    roi: tuple[int, int, int, int] | None = DEFAULT_ROI  # x1, y1, x2, y2 at Z=0; None = whole frame
    z_px_per_mm: float = Z_PX_PER_MM   # 0 = fixed area (old behaviour)
    roi_max_y: int = ROI_MAX_Y

    def roi_at(self, z_mm: float | None):
        """The watched area at print height z_mm (mm above the plate)."""
        if self.roi is None or not z_mm or self.z_px_per_mm <= 0:
            return self.roi
        x1, y1, x2, y2 = self.roi
        return (x1, y1, x2, int(min(max(y2, y2 + self.z_px_per_mm * z_mm), max(self.roi_max_y, y2))))


def load_detector_config(path: str | Path | None = None) -> DetectorConfig:
    """Read the optional [detector] section; missing file/section -> defaults."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return DetectorConfig()
    with path.open("rb") as f:
        d = tomllib.load(f).get("detector", {})
    roi = d.get("roi", list(DEFAULT_ROI))
    k = float(d.get("z_px_per_mm", Z_PX_PER_MM))
    ymax = int(d.get("roi_max_y", ROI_MAX_Y))
    if roi in ([], "full", "none"):
        return DetectorConfig(roi=None, z_px_per_mm=k, roi_max_y=ymax)
    if not (isinstance(roi, list) and len(roi) == 4 and roi[0] < roi[2] and roi[1] < roi[3]):
        raise ValueError("config.toml [detector] roi must be [x1, y1, x2, y2] with x1<x2, y1<y2")
    return DetectorConfig(roi=tuple(int(v) for v in roi), z_px_per_mm=k, roi_max_y=ymax)


def load_bed_plate(path: str | Path | None = None):
    """Optional [bed_check] plate = [[x, y], ...] polygon; None -> default."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return None
    with path.open("rb") as f:
        plate = tomllib.load(f).get("bed_check", {}).get("plate")
    if plate is None:
        return None
    if not (isinstance(plate, list) and len(plate) >= 3 and all(isinstance(p, list) and len(p) == 2 for p in plate)):
        raise ValueError("config.toml [bed_check] plate must be a list of [x, y] points")
    return tuple((int(x), int(y)) for x, y in plate)


@dataclass(frozen=True)
class GuardConfig:
    auto_pause: bool = False    # pause the print when the failure score reaches the pause level
    save_frames: bool = False   # save every camera frame while printing (dataset, ~170 MB/hour)
    slow_pause_level: float = 0.0  # 2-minute mean score that also counts as a failure (0 = off; tuned: 0.38)
    shadow_model: bool = True   # also score frames with our own model, watch only (logged + charted, never pauses)


def load_guard_config(path: str | Path | None = None) -> GuardConfig:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return GuardConfig()
    with path.open("rb") as f:
        g = tomllib.load(f).get("guard", {})
    return GuardConfig(auto_pause=bool(g.get("auto_pause", False)), save_frames=bool(g.get("save_frames", False)),
                       slow_pause_level=float(g.get("slow_pause_level", 0.0)),
                       shadow_model=bool(g.get("shadow_model", True)))


def data_dir(path: str | Path | None = None) -> Path:
    """Where captures, guard logs, evidence and the bed reference are kept.
    [paths] data_dir in config.toml; default: the repo's captures/ folder.
    Keep it outside OneDrive/Dropbox: it grows ~170 MB per printing hour."""
    default = Path(__file__).resolve().parent.parent / "captures"
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if path.exists():
        with path.open("rb") as f:
            d = tomllib.load(f).get("paths", {}).get("data_dir")
        if d:
            return Path(win_to_local(d)).expanduser()
    return default


def win_to_local(p: str) -> str:
    """On Linux/WSL, map a Windows path like C:/x or C:\\x to /mnt/c/x; else unchanged."""
    import os
    import re
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", p):
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p
