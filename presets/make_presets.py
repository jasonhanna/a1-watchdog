"""Build Jason's A1 user presets for Bambu Studio.

Writes one JSON per preset into ./json/ and bundles them all into
A1-reliable-presets.zip. Import the zip in Bambu Studio with
File > Import > Import Configs... (one step, no restart needed).

Every preset inherits an official Bambu A1 system preset and only stores the
settings it changes, so Bambu's own updates still flow through.

Run:  python make_presets.py
"""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "json"
ZIP = HERE / "A1-reliable-presets.zip"

# Same version stamp Jason's own Bambu Studio 2.7 presets use. Bambu Studio
# refuses user presets whose major version is newer than the app, so this
# needs Bambu Studio 2.x (he has 2.7.1).
VERSION = "2.7.0.8"


def lst(v):
    """Per-extruder settings are stored as lists of strings."""
    return [str(v)]


# Height-based slowdown (Bambu Studio 2.x, Process > Speed > "Slow down by
# height"): caps speed and acceleration as the print gets taller, so the
# A1's moving bed shakes tall, thin parts less.
def height_slowdown(start_h, start_speed, start_acc, end_h, end_speed, end_acc):
    return {
        "enable_height_slowdown": lst(1),
        "slowdown_start_height": lst(start_h),
        "slowdown_start_speed": lst(start_speed),
        "slowdown_start_acc": lst(start_acc),
        "slowdown_end_height": lst(end_h),
        "slowdown_end_speed": lst(end_speed),
        "slowdown_end_acc": lst(end_acc),
    }


# Gentler motion shared by the "Small Parts" and "Tall Parts" presets.
CAREFUL_MOTION = {
    "initial_layer_speed": lst(30),
    "initial_layer_infill_speed": lst(50),
    "initial_layer_travel_acceleration": lst(3000),
    "default_acceleration": lst(4000),
    "outer_wall_acceleration": lst(3000),
    "travel_acceleration": lst(5000),
    "outer_wall_speed": lst(120),
    "inner_wall_speed": lst(200),
    "sparse_infill_speed": lst(200),
    "internal_solid_infill_speed": lst(180),
    "gap_infill_speed": lst(180),
    "top_surface_speed": lst(150),
    "travel_speed": lst(500),
    "reduce_crossing_wall": "1",   # travel around parts, not over them
    **height_slowdown(15, 200, 4000, 100, 100, 2000),
}

PROCESSES = [
    {
        "name": "A1 Reliable 0.20mm - Everyday",
        "inherits": "0.20mm Standard @BBL A1",
        "description": "Bambu 0.20mm Standard with a slower first layer, travel that avoids "
                       "crossing printed walls, and a gentle slowdown as prints get tall.",
        "settings": {
            "initial_layer_speed": lst(40),
            "initial_layer_infill_speed": lst(70),
            "reduce_crossing_wall": "1",
            **height_slowdown(40, 300, 6000, 150, 150, 3000),
        },
    },
    {
        "name": "A1 Reliable 0.12mm - Small Parts & Figures",
        "inherits": "0.12mm Fine @BBL A1",
        "description": "For plates of many tiny parts (e.g. the Loftyo figure): 5 mm outer "
                       "brim touching each part, travel around parts instead of over them, "
                       "slower walls/infill and gentler acceleration.",
        "settings": {
            **CAREFUL_MOTION,
            "outer_wall_speed": lst(80),
            "inner_wall_speed": lst(150),
            "sparse_infill_speed": lst(150),
            "internal_solid_infill_speed": lst(150),
            "gap_infill_speed": lst(120),
            "top_surface_speed": lst(120),
            "brim_type": "outer_only",
            "brim_width": "5",
            "brim_object_gap": "0",
        },
    },
    {
        "name": "A1 Reliable 0.12mm - Small Parts (Slow)",
        "inherits": "0.12mm Fine @BBL A1",
        "description": "Small Parts & Figures with the slow speeds from Jason's own "
                       "'- Copy' presets: 40 mm/s, first layer 15/20 mm/s, accel 2000, "
                       "outer wall accel 500, travel 200 mm/s.",
        "settings": {
            "initial_layer_speed": lst(15),
            "initial_layer_infill_speed": lst(20),
            "initial_layer_acceleration": lst(250),
            "initial_layer_travel_acceleration": lst(2000),
            "default_acceleration": lst(2000),
            "outer_wall_acceleration": lst(500),
            "travel_acceleration": lst(2000),
            "travel_speed": lst(200),
            "outer_wall_speed": lst(40),
            "inner_wall_speed": lst(40),
            "sparse_infill_speed": lst(40),
            "internal_solid_infill_speed": lst(40),
            "gap_infill_speed": lst(40),
            "top_surface_speed": lst(40),
            "bridge_speed": lst(40),
            "support_speed": lst(40),
            "support_interface_speed": lst(40),
            "reduce_crossing_wall": "1",
            "brim_type": "outer_only",
            "brim_width": "5",
            "brim_object_gap": "0",
        },
    },
    {
        "name": "A1 Reliable 0.20mm - Tall Parts",
        "inherits": "0.20mm Standard @BBL A1",
        "description": "For tall or thin parts: 6 mm outer brim touching the part, 3 walls, "
                       "slower speeds and acceleration, more slowdown with height.",
        "settings": {
            **CAREFUL_MOTION,
            "brim_type": "outer_only",
            "brim_width": "6",
            "brim_object_gap": "0",
            "wall_loops": "3",
        },
    },
]

# Shared filament tweaks: hotter first layer for a stronger bond, fan fully
# off for 2 layers then ramped in, and a longer minimum layer time so small
# layers cool before the next pass (less curl for the nozzle to snag).
FILAMENTS = [
    {
        "name": "Bambu PETG Translucent - Reliable",
        "inherits": "Bambu PETG Translucent @BBL A1",
        "filament_id": "GFG01",
        "settings": {
            "textured_plate_temp_initial_layer": lst(75),
            "hot_plate_temp_initial_layer": lst(75),
            "slow_down_layer_time": lst(12),
        },
    },
    {
        "name": "Bambu PLA Basic - Reliable",
        "inherits": "Bambu PLA Basic @BBL A1",
        "filament_id": "GFA00",
        "settings": {
            "nozzle_temperature_initial_layer": lst(225),
            "close_fan_the_first_x_layers": lst(2),
            "full_fan_speed_layer": lst(4),
            "slow_down_layer_time": lst(8),
        },
    },
    {
        "name": "Generic PLA - Reliable",
        "inherits": "Generic PLA @BBL A1",
        "filament_id": "GFL99",
        "settings": {
            "nozzle_temperature_initial_layer": lst(225),
            "close_fan_the_first_x_layers": lst(2),
            "full_fan_speed_layer": lst(4),
            "slow_down_layer_time": lst(10),
        },
    },
    {
        "name": "Bambu PETG HF - Reliable",
        "inherits": "Bambu PETG HF @BBL A1",
        "filament_id": "GFG02",
        "settings": {
            "nozzle_temperature_initial_layer": lst(240),
            "textured_plate_temp_initial_layer": lst(75),
            "hot_plate_temp_initial_layer": lst(75),
            "full_fan_speed_layer": lst(5),
            "slow_down_layer_time": lst(10),
        },
    },
    {
        "name": "Generic PETG - Reliable",
        "inherits": "Generic PETG @BBL A1",
        "filament_id": "GFG99",
        "settings": {
            "full_fan_speed_layer": lst(5),
            "slow_down_layer_time": lst(14),
        },
    },
]


def build():
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    files = []
    for p in PROCESSES:
        doc = {
            "type": "process",
            "name": p["name"],
            "inherits": p["inherits"],
            "from": "User",
            "is_custom_defined": "0",
            "version": VERSION,
            "print_settings_id": p["name"],
            "print_extruder_id": ["1"],
            "print_extruder_variant": ["Direct Drive Standard"],
            "description": p["description"],
            **p["settings"],
        }
        files.append((p["name"], doc))
    for f in FILAMENTS:
        doc = {
            "type": "filament",
            "name": f["name"],
            "inherits": f["inherits"],
            "from": "User",
            "is_custom_defined": "0",
            "version": VERSION,
            "filament_id": f["filament_id"],
            "filament_settings_id": [f["name"]],
            "filament_extruder_variant": ["Direct Drive Standard"],
            **f["settings"],
        }
        files.append((f["name"], doc))

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name, doc in files:
            fname = name.replace("/", "-") + ".json"
            text = json.dumps(doc, indent=4) + "\n"
            (OUT / fname).write_text(text, encoding="utf-8")
            z.writestr(fname, text)
    print(f"Wrote {len(files)} presets to {OUT} and {ZIP}")
    return files


def single_zip(files, name, zip_name):
    """Zip one preset on its own, to add it without re-importing the rest."""
    for n, doc in files:
        if n == name:
            with zipfile.ZipFile(HERE / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(n + ".json", json.dumps(doc, indent=4) + "\n")
            print(f"Wrote {zip_name}")


if __name__ == "__main__":
    presets = build()
    single_zip(presets, "A1 Reliable 0.12mm - Small Parts (Slow)", "A1-small-parts-slow-only.zip")
