# Failure detector plan

Status: proposal, December 2026. Nothing below has been installed or downloaded
yet. Every download listed needs the owner's approval first.

## 0. What the camera actually gives us

Measured from this A1 with `python -m watchdog record` (see README):

- 1536x1080 JPEG, ~100 KB, **one frame every ~2.0-2.5 s (~0.45 fps)**.
- The camera is mounted **low at the front-left, looking across the bed almost
  edge-on**, with a wide-angle lens. The print occupies a thin strip near the
  top of the frame; most of the image is the printer's own body.
- The A1 is a bed-slinger: the bed moves along Y, so the part is often
  motion-blurred and changes position between frames.
- The toolhead and nozzle are visible at the top of the frame, which is where a
  "blob of death" (filament wrapping the hotend) would show up.

Consequences:

- Compute is a non-issue: at 0.45 fps even CPU inference keeps up. The GPU
  matters for **training**, not for running the detector.
- Public datasets are mostly **external webcams** (front-facing at bed level,
  or top-down/oblique on enclosed CoreXY printers). None we found is labeled as
  coming from the A1's built-in camera. Expect a domain gap, so own-camera data
  is essential.
- A naive frame-difference against a reference is dominated by bed motion and
  is not a reliable spaghetti signal on its own.

## 1. Existing models and datasets

### Obico (formerly The Spaghetti Detective)

- Repo: https://github.com/TheSpaghettiDetective/obico-server (`ml_api/`).
  License **AGPL-3.0** (server and model).
- Model: Darknet **YOLOv2-style, single class ("failure"), 416x416 input**
  (`ml_api/model/model.cfg`: `[region]` + `[reorg3d]` layers, `classes=1`).
  Shipped as both Darknet weights and **ONNX** run through ONNX Runtime with
  CUDA/CPU providers (`ml_api/lib/onnx.py`).
- Weights: downloadable from GitHub releases. URLs are in
  `ml_api/model/model-weights.onnx.url` (currently
  `.../releases/download/ml-models-2026-11-23/model-weights-5a6b1be1fa.onnx`,
  **202 MB**, SHA-256 in the matching `.sha256` file) and
  `model-weights.darknet.url` (similar size).
- Per-box threshold used by the ML API: `THRESH = 0.08` (`ml_api/server.py`).
  The real decision happens server-side on a smoothed score (see section 3).
- Training data: Obico's own users' webcams, external cameras (they recommend a
  Logitech C920-class webcam with a clear view of the print). Obico states the
  A1/P1P have no built-in AI detection and suggests an external camera for them.
  Detects spaghetti, detachment and nozzle blobs, per their blog.
- Verdict: **best available pretrained candidate**, robust and battle-tested,
  but trained on a different viewpoint. Worth a zero-cost evaluation on our own
  frames before training anything.

Sources:
https://github.com/TheSpaghettiDetective/obico-server/tree/release/ml_api ,
https://www.obico.io/blog/how-obico-ai-failure-detection-works/ ,
https://www.obico.io/blog/ai-failure-detection-remote-control-bambu-lab-3d-printers/ ,
https://developer.nvidia.com/embedded/community/jetson-projects/spaghetti_detective

### Hugging Face

- `Javiai/3dprintfails-yolo5vs`: YOLOv5 (PyTorch), classes error / extrusor /
  part / spaghetti, card says Apache-2.0, no metrics reported. Trained on
  `Javiai/failures-3D-print`: **only 73 images**, license "unknown", viewpoint
  not documented. Too small to rely on; possibly useful as extra examples.
  https://huggingface.co/Javiai/3dprintfails-yolo5vs ,
  https://huggingface.co/datasets/Javiai/failures-3D-print
- No other substantial print-failure model surfaced on Hugging Face.

### Roboflow Universe (datasets, some with hosted models)

Roboflow pages block automated fetching, so the figures below come from search
listings and must be checked by hand (license, image count, sample viewpoint)
before use. Roboflow exports YOLO-format labels directly. Licenses are per
project; many are CC BY 4.0, which permits use with attribution.

| Project | Classes | Size / license (as listed) |
|---|---|---|
| purvi-rathore-5amqh/3d-print-failure-detection-efvsh | spaghetti, stringing, warping | ~8.6k images |
| isilcala/spaghetti-segmentation | spaghetti (segmentation) | ~2.6k images |
| nopaghetticv/3dprinting-eq9yd | spaghetti | 276 images, public domain, pretrained model |
| biplob004-hdmnz/3d-printer-fail-detection | spaghetti | CC BY 4.0 |
| 3d-printing-failure/spaghetti-3d | spaghetti, stringing | n/a |
| bu-engme500-vision-project/fdm-failures-spaghetti | fail_spaghetti | n/a |
| minedorothy/3dprintfail | crack, blobs, spaghetti | n/a |
| mosch/spaghetti_new_cam | spaghetti | n/a, camera unknown |

URLs: https://universe.roboflow.com/ followed by the project path above.
None was identified as Bambu built-in-camera footage. Most sample images in this
space are external webcams; a few are close-ups. Pick sets whose samples look
like our view (low, side-on, toolhead visible) and weight them accordingly.

### Related work

- University of Twente student project comparing a YOLO11 spaghetti detector
  against Obico's model, proposing a "print failure stopping" metric (judge the
  detector on whether it stops a real failed print in time, not per-frame mAP).
  https://fip.utwente.nl/article/fifteenth-issue/fifteenth-issue-detecting-3d-printing-failures
- YOLO11-nano trained on spaghetti/stringing/warping/adhesion classes:
  https://web.tecnico.ulisboa.pt/~ist1110017/blog/blog-post---yolov11-nano-training-and-initial-testing/

## 2. Recommended approach

### Phase 1: evaluate Obico's model on our camera (no PyTorch)

1. Keep collecting frames now (free): run
   `python -m watchdog record --interval 10` during every print. A day of
   printing yields thousands of "normal" frames; these are the negatives and
   the false-positive test set.
2. Install the small CPU stack and the Obico ONNX weights; port its pre/post
   processing (416x416 letterbox, YOLOv2 region decoding, `THRESH=0.08`) into
   `watchdog/detector.py`. Run it over recorded frames and a handful of
   staged/collected failure images. CPU inference is fast enough at 0.45 fps.
3. Measure: false positives per hour of normal printing, and whether it fires on
   real failures. If it is usable, wire it into the decision logic (section 3)
   in **alert-only** mode first.

### Phase 2: fine-tune a small detector (GPU)

If Phase 1 has too many false positives or misses (likely, given the
viewpoint):

- Model: a small YOLO-family detector (Ultralytics nano/small, AGPL-3.0, fine
  for private local use) or **RF-DETR** (`rfdetr`, Apache-2.0) if a permissive
  license matters. Start from COCO-pretrained weights (a few MB to ~100 MB).
- Classes: `spaghetti`, `nozzle_blob`, optionally `detached` and `part`
  (labeling the normal part helps the model learn what is fine).
- Data: public spaghetti sets (a few thousand images) + **our own frames**.
  Rough targets: 300-500 own-camera positives over the classes we care about,
  plus 1,000+ own-camera negatives (unlabeled background frames are fine in
  YOLO training). Positives are rare, so stage failures deliberately under
  supervision: e.g. a tall thin part with a brim removed or bed adhesion
  disabled so it gets knocked off, or a print that starts mid-air. Record those
  prints at `--interval 2`.
- Labeling: Label Studio (Apache-2.0, local, pip install) or Roboflow's free
  web tool (convenient for merging with Universe sets, but uploads images).
  Use the Phase 1 model to pre-label to save time.
- Training on a 12 GB RTX 5070: nano/small at 640-960 px, batch 16-32, ~100
  epochs on a few thousand images is minutes to an hour. Train at a higher
  resolution than usual (e.g. 960) because the print is a small strip of the
  1536x1080 frame; or crop a fixed ROI around the bed/toolhead first.
- Export to ONNX and run with ONNX Runtime at runtime, so the watchdog itself
  does not need PyTorch.

### Cheap non-ML baseline (for comparison and as a sanity check)

- Fixed ROI around the toolhead/nozzle. Compare against a reference crop taken
  in the first layers (same toolhead, so bed motion matters less): a growing
  blob of filament around the hotend changes color/edge-density there.
- Optionally an "expected silhouette" check: part height in the ROI vs
  `layer_num`. Treat this as a weak signal only; bed motion and lighting make
  it noisy. Useful mostly to detect "bed is empty but layer_num keeps rising"
  (print detached).

### Zero-shot options (for comparison, no training)

- CLIP-style scoring (`open-clip-torch`, MIT; a ViT-B/32 checkpoint is ~600 MB):
  compare the frame (or ROI) against prompts like "a 3D print failed into a
  tangled mess of spaghetti filament" vs "a 3D printer printing normally".
  Cheap, but coarse; good as a second opinion.
- Small local vision-language model (e.g. a 3-8B VLM served by Ollama, 3-6 GB
  of weights, fits in 12 GB VRAM): ask "Is this print failing? Answer yes/no".
  Slow (seconds per frame) but at 0.45 fps that is affordable; can be used as a
  confirmation step before pausing, and to help pre-label data.

### Software stack on Python 3.14 + RTX 5070 (Blackwell, sm_120)

Checked against the package indexes on 2026-12-16:

- PyTorch: Blackwell needs a build with CUDA 12.8+. The PyTorch index has
  **`torch 2.14.1+cu130` for cp314 / win_amd64** (wheel 2.0 GB) and
  `torchvision 0.29.1+cu130` (6.6 MB). Driver 610.88 reports CUDA 13.3, so
  cu130 is supported. (Also available: `torch 2.11.0+cu128`, 2.8 GB.) After
  install, confirm `torch.cuda.get_arch_list()` contains `sm_120`.
  https://download.pytorch.org/whl/cu130/torch/ ,
  https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099
- `ultralytics 8.4.244`: pure-Python wheel (1.5 MB), AGPL-3.0, requires
  Python >= 3.8; pulls torch/opencv/etc. as dependencies.
- `onnxruntime 1.32.0`: cp314 Windows wheel, 17 MB, MIT (CPU).
- `onnxruntime-gpu 1.32.0`: cp314 Windows wheel, 159 MB, MIT; needs CUDA/cuDNN
  DLLs at runtime (not needed at 0.45 fps; CPU is enough).
- `opencv-python 5.1.0.95`: abi3 wheel, 48 MB, Apache-2.0.
- `rfdetr 1.13.2` (Apache-2.0), `open-clip-torch 4.3.0` (MIT),
  `label-studio 1.23.2` (Apache-2.0, 74 MB wheel plus dependencies).

Proposed install commands (each step needs approval):

```powershell
# Phase 1 (~80 MB of packages + 202 MB AGPL-3.0 weights)
pip install onnxruntime opencv-python numpy
# Obico ONNX weights: URL from obico-server ml_api/model/model-weights.onnx.url,
# verify against model-weights.onnx.sha256, store outside OneDrive (e.g. ~\.cache\a1-watchdog\)

# Phase 2 (~2.1 GB)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install ultralytics          # or: pip install rfdetr
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"

# Labeling (optional)
pip install label-studio         # better in its own venv; large dependency tree
```

## 3. Auto-pause decision logic

Obico's server smooths per-frame scores rather than reacting to one frame
(`backend/lib/prediction.py`): per-frame score = sum of box confidences; an
exponentially weighted mean (`EWM_SPAN=12`) minus a long-run baseline, compared
with `THRESHOLD_LOW=0.38` / `THRESHOLD_HIGH=0.78`, ignoring the first 30
frames of a print (`INIT_SAFE_FRAME_NUM`), and a higher bar for pausing than
for alerting. Their frame rate is similar to ours, so these are a sensible
starting point. Source:
https://github.com/TheSpaghettiDetective/obico-server/blob/release/backend/lib/prediction.py

Proposed rules for this project:

1. **Gate on printer state** (from MQTT): only score frames while
   `gcode_state == "RUNNING"` and `layer_num >= 1` (skip calibration, homing,
   first-layer purge line). Skip a frame if the camera frame is older than
   ~10 s.
2. **Score** each frame: max (or sum) of failure-class confidences, optionally
   restricted to the bed/toolhead ROI.
3. **Smooth**: EWM with span ~10-12 frames (20-30 s at 0.45 fps), plus the
   simple rule "at least N of the last M frames above threshold" (start with
   N=4 of M=6, per-frame threshold tuned on our own data for < 1 false alarm
   per ~50 print-hours).
4. **Two levels**: `warn` (lower threshold: log, save evidence, notify) and
   `pause` (higher threshold, or warn sustained for ~60 s). Start in
   warn-only mode for a few weeks of prints, then enable pause.
5. **Pause action**: send pause via `PrinterClient.pause()`, then verify that
   `gcode_state` becomes `PAUSE`; retry once; if it does not change, alert
   loudly. Never auto-stop (cancel); pausing is recoverable.
6. **Cooldown / latch**: after a pause, do not act again until the state has
   been `RUNNING` (resumed by a human) for at least ~2 minutes, and reset the
   smoothing state on resume so a human override is respected. Reset all state
   at the start of each new job.
7. **Evidence**: for every warn/pause, save the triggering frames plus the
   previous ~10 frames to `captures/events/<timestamp>/` with a JSON sidecar
   (scores, thresholds, `layer_num`, `mc_percent`, job name). These frames are
   also the best future training data (true and false positives).
8. **Health checks**: if the camera stream is down for > 60 s during a print,
   alert (no silent failure); never pause just because the camera is down.


## 4. Bed-clear check at print start (added)

Prompted by a real case: a previous print's parts were left on the plate. The
spaghetti model mistook them for a failure; the real hazard is starting a print
on top of them. Implemented in `watchdog/bedcheck.py` without ML:

- Reference: one frame of the empty plate with the bed parked (the A1 parks it
  forward after a print, always at the same image position).
- Check: translation-only ECC alignment on the plate area (gate: correlation
  >= 0.65 and shift <= 30 px; on today's frames parked >= 0.80 / <= 2 px, moving
  <= 0.58 or >= 59 px), brightness matching, Lab colour difference > 28 inside a
  fixed plate polygon, blobs >= 250 px.
- Result on 2026-12-16 frames (reference 17:41:56): 9/9 clear parked frames
  "clear", the frame with leftover scraps "objects" (all scraps boxed), all 105
  printing/moving frames and the hand-in-view frame "not comparable". Also
  robust to +25% / -30% brightness and a colour cast in synthetic tests.
- Guard: on the transition into printing, check the last parked frame
  (<= 3 min old), else the next 10 frames during layer 0.

## 5. Findings from three real failures (2026-12-16 evening)

The same print ("The Loftyo Figure", many small parts) failed three times, each
by parts breaking off the plate around layers 7-11:

- Run 1 (19:12-19:29): failure visible from ~19:26:40; the EWM reached the pause
  level at 19:28:33 (~30 s before a manual pause). Busy-but-normal printing
  before it gave several false warnings (EWM 0.38-0.50).
- Run 0 (21:00-21:41): **room was dark**, the camera saw nothing, every score
  was 0; scattered parts only visible when the light came on at 21:41. The A1
  has no light on the bed, so the guard now alerts "too dark to watch" after
  60 s of dark frames while printing (1094/1098 dark frames flagged in replay,
  0 lit frames).
- Run 2 (22:25-22:53): failure visible ~22:36-22:44; the detector saw it only
  intermittently (bed motion/blur: 0.8, 0, 0.9, 0.2 ...), so the EWM stayed at
  0.3-0.6 and reached the pause level only at 22:53:22, seconds after a manual
  stop. ~10 minutes late.

Fix (implemented, off by default: `[guard] slow_pause_level = 0.38`): a second
pause trigger on the plain mean of the last 50 frame scores (~2 min). Replay of
the live score logs: run 1 pauses 19:28:31 (same as before), run 2 at 22:43:53
(9.5 min earlier); 0 pauses during either normal stretch (normal peaks 0.31 /
0.14). Tuned on two failures of one model, so the margin is not proven.

Tried and set aside: a no-ML "stray parts on bare plate" signal
(`watchdog/strays.py`). From this edge-on camera the whole printed area is a
~20 px tall strip and the plate mask picks up the toolhead, plate rim and bed
clips, so it didn't separate normal from failing frames. A trained model (see
training-proposal.md) is the better route for that signal.
