# A1 Print Watchdog

Local AI watchdog for Bambu Lab A1 printers. It watches the built-in camera,
spots spaghetti and parts breaking loose, and pauses the print automatically.
Runs on your own PC over your home network: no cloud, no subscription.

> Independent community project, not affiliated with or endorsed by Bambu Lab.

**Help train it:** if you own an A1 or A1 mini, you can share your printer's
camera clips (failed and good prints) at
https://a1-footage-upload.a1-footage-upload.workers.dev. The upload page's code
is in [`footage-upload/`](footage-upload/).

Local tooling to monitor a Bambu Lab A1 over LAN and auto-pause
on failed prints. Printer status + pause/resume/stop over the printer's
local MQTT broker, and snapshots/recording from the built-in camera.

## Setup (Windows, PowerShell)

Requires Python 3.11+ (developed on 3.14, installed with
`winget install Python.Python.3.14 --scope user`).

If the project folder is under OneDrive (or Dropbox), keep the virtual
environment **outside** it, e.g. `$HOME\.venvs\a1-watchdog`, so the sync app
doesn't upload hundreds of MB of packages.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" -m venv $HOME\.venvs\a1-watchdog
& $HOME\.venvs\a1-watchdog\Scripts\Activate.ps1
pip install -r requirements.txt
copy config.example.toml config.toml   # then edit: IP, serial, access code
```

Activate the venv (`& $HOME\.venvs\a1-watchdog\Scripts\Activate.ps1`) in each
new terminal before running the commands below, from the project folder.

### macOS / Linux

The watchdog is plain Python and should run on macOS and Linux (including a
Raspberry Pi 4/5) too. It was developed on Windows; macOS and Linux are only
lightly tested so far, so please open an issue if something doesn't work.

```bash
python3 -m venv ~/.venvs/a1-watchdog
source ~/.venvs/a1-watchdog/bin/activate
pip install -r requirements.txt
cp config.example.toml config.toml   # then edit: IP, serial, access code
python3 -m watchdog status
```

- The desktop app needs Tk. On Debian/Ubuntu/Raspberry Pi OS:
  `sudo apt install python3-tk`; on macOS the python.org installer includes it
  (with Homebrew: `brew install python-tk`).
- Desktop pop-up alerts use `osascript` on macOS (built in) and `notify-send`
  on Linux (`sudo apt install libnotify-bin`); without it alerts still show in
  the app and the log.
- `tools/make-shortcuts.ps1` (desktop/Start Menu shortcuts) is Windows-only;
  elsewhere start the app with `python3 -m watchdog app`.
- Commands in the rest of this README are written for PowerShell; on macOS/Linux
  use `python3` and `/` in paths.

### Printer

The printer must have LAN mode / Developer Mode enabled. `config.toml` holds
the access code and is gitignored; never commit it.

## Usage

```powershell
python -m watchdog status          # one-shot summary
python -m watchdog status --json   # full merged state
python -m watchdog watch           # stream changes
python -m watchdog pause
python -m watchdog resume
python -m watchdog stop            # asks for confirmation (-y to skip)

# Camera (read-only; does not open the MQTT control connection)
python -m watchdog snapshot                      # -> captures/<timestamp>.jpg
python -m watchdog snapshot -o bed.jpg
python -m watchdog record --interval 10 --duration 3600   # dataset frames -> captures/rec-<timestamp>/
```

### Camera notes

The A1 has no RTSP. Its camera is a JPEG stream on TCP 6000 over TLS
(self-signed cert, TLS 1.2), authenticated with user `bblp` and the LAN access
code (same protocol as ha-bambulab). Measured on this A1: **1536x1080 JPEG,
~100 KB each, one frame every ~2-2.5 s (~0.45 fps)**. The camera sits low at
the front-left looking across the bed, so the print is small in frame and
often motion-blurred as the bed moves. The printer allows only a few
concurrent camera viewers (Bambu Handy / Studio count too), so close clients
when done.

## Failure detector (step 3, warn-only so far)

`watchdog/detector.py` runs Obico's open-source failure model (ONNX, 202 MB)
on the CPU, about 45 ms per frame.

> **Licence note:** the model is **not part of this repo**. It is Obico's
> model, licensed AGPL-3.0, and the watchdog downloads it at runtime from
> Obico's GitHub release into `~/.watchdog-models/obico/` (checked by
> SHA-256) the first time it starts. The code in this repo is our own and
> only feeds the model images and reads its outputs; it contains none of
> Obico's code. Don't commit or redistribute the weights with this repo.

To fetch it ahead of time (outside OneDrive) instead:

```powershell
New-Item -ItemType Directory -Force $HOME\.watchdog-models\obico
curl.exe -L -o $HOME\.watchdog-models\obico\model-weights-5a6b1be1fa.onnx https://github.com/TheSpaghettiDetective/obico-server/releases/download/ml-models-2026-11-23/model-weights-5a6b1be1fa.onnx
# SHA-256 should be 0a6ebd8e30dbf6a450c50f9c0a5406f04ba7eb1c99fd5996e888c78bb383b9aa
```

```python
from watchdog.detector import FailureDetector, frame_score
det = FailureDetector()
dets = det.detect_jpeg(jpeg, roi=(0, 0, 1536, 560))   # boxes with conf > 0.08
score = frame_score(dets)      # sum of confidences
```

The detector only scores the region set by `[detector] roi` in config.toml
(default: the bed and the space above it, skipping the purge-scrap area at the
bottom). The region is split into overlapping square tiles so a small print is
not shrunk away (~4 tiles, ~175 ms per frame on CPU). Check the region with:

```powershell
python -m watchdog crop-preview                  # live frame -> captures/crop-preview.jpg
python -m watchdog crop-preview some-frame.jpg   # or an existing frame
```

## Where data goes

Camera captures, guard logs, evidence frames and the empty-bed reference go to
`[paths] data_dir` in config.toml (default: the project's `captures/` folder).
Point it somewhere outside OneDrive/Dropbox (e.g. `C:\a1-watchdog-data`), because
frame saving uses ~170 MB per printing hour. Paths below written as
`captures\...` mean that folder.

## Desktop app

Double-click **A1 Watchdog** on the Desktop or in the Start Menu (or run
`python -m watchdog app`). It shows printer status, the live camera, the
smoothed failure score with warn/pause lines, the bed check result, recent
alerts (double-click to open the evidence image) and a log. The big button
starts/stops the warn-only watchdog (it starts automatically when the app
opens). Also: Snapshot, Bed check now, Retake empty-bed reference, and manual
Pause/Resume (each asks first). There is deliberately no Stop button, and the
app never pauses a print on its own.

On Windows, shortcuts are created by `tools\make-shortcuts.ps1` (re-run to recreate;
delete the two "A1 Watchdog.lnk" files to remove). Closing the window while
watching asks first. Only one copy should run at a time (the printer allows
few camera viewers).

## Auto-pause

With `[guard] auto_pause = true` in config.toml (or `guard --auto-pause`, or the
app's checkbox), the watchdog **pauses the print** when the smoothed failure
score reaches the pause level (0.78) with 5 of the last 6 frames hitting. It
then checks the printer really reports PAUSE (retrying once), saves evidence and
notifies. It never cancels a print, and it stays quiet until the print is
resumed (or a new one starts). `--warn-only` forces alerts-only.

Validated on 2026-12-16 ("The Loftyo Figure", parts broke off the plate at
layer 7-8): the live scores would have auto-paused at 19:28:33, ~40 s before the
manual pause, while 14 minutes of busy-but-normal printing before it peaked at
0.50 (several 0.38-0.50 warnings, no pause).

`[guard] save_frames = true` saves every frame while printing to
`captures/guard/<run>/frames/` (~0.45 frames/s, ~160 MB per printing hour).

## Guard

```powershell
python -m watchdog guard                             # live; pauses if auto_pause is on
python -m watchdog guard --warn-only --no-notify     # log only, no desktop popups
python -m watchdog guard --warn-only --replay captures\rec-...   # score saved frames
```

The guard never sends stop/resume; it only pauses when auto-pause is on. It reads printer status and only
scores frames while `gcode_state` is RUNNING and `layer_num >= 1`, resetting
when a print pauses, finishes or changes.

Each frame's score (sum of box confidences in the region) is smoothed two ways
and both must agree, so one odd frame can't raise an alert:
- exponentially weighted mean over ~12 frames (~25 s) >= 0.38 (warn) / 0.78 (pause level), and
- at least 4 (warn) / 5 (pause) of the last 6 frames scoring >= 0.2.

A sustained failure warns after ~4 frames (~9 s) and reaches the pause level after ~5. Alerts show a desktop notification (rate-limited to one per
2 minutes per level) and save the raw + annotated frame under
`captures/guard/<run>/events/`; every scored frame is logged to `scores.csv`
and every alert to `events.jsonl`. A camera outage while printing is reported
but never treated as a failure.

## Bed-clear check (warn-only)

Leftover parts on the plate can wreck the next print or the nozzle. When a
print finishes or is stopped the A1 parks the bed forward, in the same place in
the camera image every time, so we compare that view to a photo of the empty
plate.

```powershell
python -m watchdog bed-reference              # printer idle, bed parked, plate EMPTY -> captures\bed-reference.jpg
python -m watchdog bed-reference --preview    # just check the plate outline (green) fits
python -m watchdog bed-check                  # is the bed clear right now? -> captures\bed-check.jpg
```

The guard runs it automatically when a print starts: it checks the last frame
of the parked bed from just before the start (or the next few frames while the
printer prepares) and, if objects are found, shows a "bed not clear!"
notification and saves annotated evidence. Warn-only: it doesn't stop the print.

How it works: align the frame to the reference (it refuses to judge if the bed
isn't parked or the view is blocked), match brightness, colour-difference
inside the plate outline and report blobs over ~250 px. The plate outline
defaults to the parked bed's position; adjust with `[bed_check] plate` in
config.toml. Retake the reference if the camera, plate or lighting changes a lot.

## Using from code

```python
from watchdog import PrinterClient, load_config

with PrinterClient(load_config()) as p:
    p.wait_for_state()
    print(p.summary())
    p.pause()

from watchdog.camera import CameraClient

with CameraClient(load_config()) as cam:
    cam.start()                      # background thread keeps the latest frame
    ts, jpeg = cam.wait_for_frame()  # or cam.latest(max_age=10), cam.grab(), cam.frames()
```

## Roadmap

1. Printer control (this)
2. Camera capture from the A1's built-in camera (done)
3. GPU spaghetti / failure detector (plan: docs/detector-plan.md)
4. Guard loop with alerts, warn-only (done), incl. bed-clear check at print start
5. Auto-pause when a failure is detected (done; validated on a real failure)

## License

MIT, see [LICENSE](LICENSE). The Obico failure model that the watchdog
downloads at runtime is not part of this repo and is licensed separately
(AGPL-3.0) by its authors. Footage shared through the upload page is
collected under CC0.
