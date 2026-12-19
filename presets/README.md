# A1 "Reliable" presets for Bambu Studio

Nine user presets for the A1 (0.4 mm nozzle), aimed at the failures we've seen:
small parts coming loose a few millimetres up, and tall parts being shaken by the
moving bed. Each one inherits an official Bambu A1 preset and stores only the
settings it changes, so Bambu's own updates still apply underneath.

Needs Bambu Studio 2.x (this PC has 2.7.1).

## Import all of them at once

1. Bambu Studio: **File > Import > Import Configs...**
2. Pick `A1-reliable-presets.zip` and click Open.
3. It should report "There are 9 configs imported". No restart needed.

They show up under "User presets" in the process and filament drop-downs (printer
must be "Bambu Lab A1 0.4 nozzle"). Re-importing later asks whether to overwrite.

To add only the Slow preset after importing the others, import
`A1-small-parts-slow-only.zip` the same way.

## Process presets

| Preset | Use for | Changes vs Bambu's preset |
|---|---|---|
| A1 Reliable 0.20mm - Everyday | Normal prints | First layer 40 mm/s, avoid crossing walls on, gentle speed/accel cap above 40 mm |
| A1 Reliable 0.12mm - Small Parts & Figures | Plates of many small parts (Loftyo) | Based on 0.12mm Fine @BBL A1. 5 mm outer brim **touching** each part, first layer 30 mm/s, walls 80/150, infill 150, travel accel 5000 (was 10000), avoid crossing walls on, slowdown above 15 mm |
| A1 Reliable 0.12mm - Small Parts (Slow) | Same, at the slow speeds from your own "- Copy" presets | Touching 5 mm brim, avoid crossing walls, everything 40 mm/s, first layer 15/20, accel 2000, outer wall accel 500, travel 200 mm/s / 2000 accel |
| A1 Reliable 0.20mm - Tall Parts | Tall or thin parts | 6 mm touching brim, 3 walls, walls 120/200, same gentler accel and height slowdown |

The brim touches the part (gap 0) so it actually holds it down. Trim it with a
deburring tool or flush cutters; ball joints may need a quick clean-up.

## Filament presets

| Preset | Changes vs Bambu's preset |
|---|---|
| Bambu PETG Translucent - Reliable | First-layer bed 75 °C (was 70), min layer time 12 s (was 8) |
| Bambu PETG HF - Reliable | First layer 240 °C / bed 75 °C, fan ramps in by layer 5, min layer time 10 s |
| Generic PETG - Reliable | Fan ramps in by layer 5, min layer time 14 s |
| Bambu PLA Basic - Reliable | First layer 225 °C, fan off for 2 layers then ramps in by layer 4, min layer time 8 s |
| Generic PLA - Reliable | Same as above, min layer time 10 s |

No printer preset: the A1's own one is fine (Z-hop 0.4 mm already on).

## Re-slicing the Loftyo figure

The downloaded Loftyo project carries the designer's **"0.12mm Fine @BBL H2D"**
process (made for Bambu's enclosed H2D printer). Both failed runs printed with it.

1. Open the project, pick printer **Bambu Lab A1 0.4 nozzle**, plate **Textured PEI**.
2. Process: **A1 Reliable 0.12mm - Small Parts & Figures**. If Studio asks whether to
   keep the project's modified settings, choose **Don't keep / Discard** so the preset applies.
3. Filament: **Bambu PETG Translucent - Reliable** (or HF).
4. Spread the parts out (Arrange, or drag them apart) instead of packing them tightly.
5. Wash the plate with dish soap and water first; finger oil is the most common cause
   of PETG/PLA parts letting go.

## Changing them

Edit `make_presets.py` and run `python make_presets.py`; it rewrites `json/` and the zip.
