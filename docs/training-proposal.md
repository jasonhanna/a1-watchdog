# Proposal: train our own failure model on the A1's camera

Status: approved 2026-12-17; PyTorch + torchvision installed, first model being trained
(`tools/build_dataset.py`, `tools/train_classifier.py`).

## Licensing guardrails

- The model is a torchvision architecture (ResNet-18) initialised from
  **torchvision's own ImageNet weights** (BSD). No timm, no third-party weights.
- **Nothing comes from Obico's model** (AGPL-3.0): we don't fine-tune it,
  distil from it, or use its scores as labels or inputs. Labels come only from
  when each failure was seen to start, plus manual review of contact sheets.
- Our trained weights and frames stay local (outside the repo).

## Why

Obico's model was trained on webcams looking down at the bed. Our camera sits
low and sees the bed almost edge-on, so the print is a thin, often blurred strip.
On 2026-12-16 that showed up as:

- false warnings (score 0.38-0.50) on a plate of many small, normal parts;
- intermittent detection of a real failure (scores like 0.8, 0, 0.9, 0.2 as the
  bed moves), which delayed the pause by ~10 minutes on the second run. A slower
  2-minute-average trigger fixes that case, but it's tuned on just two failures.

A small model trained on our own frames should separate "busy but normal" from
"parts knocked loose / spaghetti" much better.

## Data we already have (in C:\Users\jason\a1-watchdog-data)

| Source | Frames | What |
|---|---|---|
| print-20261216-1905-the-loftyo-figure | 372 | Loftyo run 1: normal, then parts break off from ~19:26:40 (layer 7-8) |
| guard/20261216-193722/frames | 1,578 | Loftyo run 0 (room dark until 21:41, parts scattered at the end) + start of run 2 |
| guard/20261216-222533/frames | 752 | Loftyo run 2: normal until ~22:36, failing from ~22:36-22:44 (layer 7-11) |
| rec-20261216-173915 | 158 | normal small-cube prints, bed cleared by hand, idle |

About 240 MB. Every frame has a timestamp (and layer, in the guard frames),
and we know when each failure started, so most frames can be **labelled
automatically by time**: "normal" before the onset, "failure" after it, with a
short "unsure" gap around the onset that we leave out. Frames too dark to see
are dropped (the new darkness check finds them).

What's missing: **more failures, and more variety**. Three failures of one
model (one in the dark) is enough to start, not enough to trust. Every print
from now on adds data automatically (save_frames is on). Staged failures help
most: knock a test part loose mid-print, start on an unclean plate, or let a
thin tall part snap. Aim for 10-20 failure episodes across different models and
filament colours, plus plenty of normal prints.

## Approach

1. **Image classifier, not a box detector.** Labels are just "normal" /
   "failure" per frame (from the time ranges above), so no drawing boxes.
   Input: the band of the frame where the plate and print are visible (rows
   60-420 of 1536x1080), resized to 896x210, with random sideways crops and
   brightness/blur jitter (the bed slides sideways in this view).
2. **Fine-tune a small pretrained network** (torchvision ResNet-18) on the RTX
   5070. Hold out one whole print for testing, never random frames, so the score
   reflects a print it hasn't seen. Training takes minutes.
3. **Export to ONNX** and run it with the onnxruntime already installed, on the
   CPU (a few ms per frame). It slots in beside the Obico score in the guard;
   both feed the same smoothing and auto-pause rules, compared on recordings
   before going live.
4. I'll generate contact sheets of the auto-labels so you can glance over them
   and flag anything mislabelled before training.

## Downloads needed (approval required)

| What | Size | Licence |
|---|---|---|
| PyTorch + torchvision, CUDA 13.0 build for Python 3.14 (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`) | ~2.0 GB | BSD |
| torchvision's pretrained ResNet-18 ImageNet weights (downloaded by torchvision on first use) | ~45 MB | BSD |

All into the existing venv at C:\Users\jason\.venvs\a1-watchdog (outside
OneDrive). Nothing else changes until the trained model has been compared
against tonight's recordings and you say to switch it on.

## First result (2026-12-17) - not usable yet

Trained in WSL2 (Ubuntu 24.04, PyTorch 2.14 + CUDA 13.0 on the RTX 5070;
Windows PyTorch is blocked by Smart App Control). 8 epochs, ~40-90 s per fold.
Leave-one-run-out:

| Held-out run | Failure frames caught | Normal frames flagged | 10-frame mean >= 0.7 |
|---|---|---|---|
| run 2 (failure ~L10-15) | 245 / 245 | 6 / 372 | 22:43:00 (vs 22:53:22 Obico EWM), normal max 0.48 |
| run 1 (failure L7-8) | 0 / 37 | 0 / 176 | never |

Mean failure probability by layer on run 2: ~0.05 up to L9, 0.56 at L10, 0.99
from L11. So the model mostly learned **"taller print = failure"**: every
failure frame we have comes from later layers than every normal frame of the
same print, so the data can't separate height from breakage. Not wired into
anything; the exported ONNX in <data_dir>/models is experimental only.

What fixes it: **normal frames at all heights** (complete, successful prints,
several different models) and failures at different heights. save_frames is
on, so every print now adds data; re-run tools/build_dataset.py (add the runs)
and tools/train_classifier.py in WSL:

    wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/c/Users/jason/OneDrive/Documents/bambu-a1-watchdog && /opt/a1train/bin/python tools/train_classifier.py --save"

## Second result (2026-12-17 afternoon) - height shortcut gone, but too few failures

Added run 3: this morning's complete, successful print of the same figures
(re-sliced with a brim; 6,215 lit frames, layers 1-171, all "normal"). Same
recipe, 8 epochs of 3,000 balanced samples, leave-one-run-out over all four:

| Held-out run | Failure frames caught (p >= 0.5) | Normal frames flagged | Mean of last 5 >= 0.5 |
|---|---|---|---|
| run 0 (lit end only, 4 frames) | 3 / 4 | - | 21:41:46 (failure visible 21:41:40) |
| run 1 (parts loose L7-8) | 0 / 37 (max p 0.08) | 0 / 176 | never |
| run 2 (failure ~L10-15) | 20 / 245 | 0 / 372 | 22:48:59 (Obico EWM 22:53:22, slow trigger 22:43:53) |
| run 3 (good print), trained on runs 0-2 only | - | **4,947 / 6,215** | false alarm at 07:10:50 |

The last row proves the first model's problem: without a full good print in
training, it calls 80% of a perfect print a failure and would have paused it
about 40 minutes in. With run 3 in training it no longer does that (0 false
alarms on every held-out run), but it now misses most failure frames: three
failed prints of one model are not enough to learn what breakage looks like.

Status: still experimental, not wired into anything. The Obico detector plus
the slow trigger remains what pauses. Final model (all four runs) saved to
<data_dir>/models/a1-failure-resnet18.{pt,onnx}; the first model is kept in
<data_dir>/models/v1-20261216/. Needs more failures, ideally of different
models and heights, and more good prints.

WSL reads /mnt/c very slowly (~0.5 MB/s here), but Windows writes into WSL
fast: pack the frames with tar on Windows, Copy-Item the tar to
\\wsl.localhost\Ubuntu-24.04\opt\a1data\ (seconds for 350 MB) and unpack it
there. /opt/a1data belongs to the WSL user "jason", so File Explorer can open
it; the trainer reads from it by default (A1_FRAME_CACHE overrides):

    wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/c/Users/jason/OneDrive/Documents/bambu-a1-watchdog && /opt/a1train/bin/python tools/train_classifier.py --save"

## Third result (2026-12-18) - printer's own videos: 3x the failure frames

The A1 records every print to its SD card (/ipcam, MJPEG AVI, 1.5-2 fps,
~10-minute files). In LAN-only mode its clock runs 13 h fast; matching video
frames against our own frames fixed the offset to within ~5 s, and FTP MDTM
gives each file's real end time (the frame rate varies, so frames are spread
over start..end). tools/extract_ipcam.py writes one frame in two (~0.8/s),
keeps only frames our logs show as RUNNING at layer >= 1 and not dark.
Copied the failure night's 9 lit videos (1.06 GB; skipped one all-dark one)
to <data_dir>/ipcam. Failure frames: run 1 37 -> 167, run 2 245 -> 799.

| Held-out run | Caught (p >= 0.5) | Normal flagged | Ranking (AUC) | Failure frames above the run's highest normal score |
|---|---|---|---|---|
| run 0 (8 lit frames) | 1 / 8 | - | - | - |
| run 1 | 0 / 167 | 0 / 795 | 0.87 | 95 / 167, first at 19:26:46 (visible 19:26:40) |
| run 2 | 1 / 799 | 0 / 1227 | 1.00 | 405 / 799, first at 22:44:00 (visible 22:44:00) |
| run 3 (good print, trained on runs 0-2) | - | 1914 / 6215 (was 4947) | - | - |

The model now *ranks* failures above normal frames of the same print, and the
first frames it ranks highest are within seconds of the failure becoming
visible. But its scores on unseen failures are tiny (run 1 max 0.26, median
0.002), so no alarm level can be set yet: the last column picks the level
from the held-out run's own normal frames, which a live watchdog can't do.
Setting a level needs good prints of other objects. Still experimental, not
wired in. Models: <data_dir>/models (v1-20261216, v2-20261217 kept).

## Fourth result (2026-12-18 evening) - 21 prints, but it learned the object

Data: the printer's own recordings of older prints, marked by Jason (#6, #16,
#21 failed with confirmed start times; the rest good). Old prints have no
logs, so tools/extract_ipcam.py --no-log reads the print height from the
printer's green LED in each frame (it sits still while the camera rides up:
y = 7.60 z + 545.2 px, sd 0.22 mm against this morning's G-code). Good prints
sampled 1-2 ten-minute videos each, grouped into goodA/B/C. 27,104 labelled
frames, 4,398 failures. #16 and #21 only partly copied so far.

Leave-one-run-out, smoothed over 20 s, pause level 0.7:

| Held-out run | Result |
|---|---|
| good prints A / B / C (15 prints) | no false pause (C peaks at 0.58) |
| run 2, #16 (Loftyo failures) | caught at the moment the failure was visible |
| #21 (Loftyo) | caught 142 s after |
| run 1 (subtle, few parts loose) | caught 161 s after |
| #6 (different object, textured plate) | **missed** (max 0.00) |
| this morning's good Loftyo print | **false pause at every level** (70% of frames flagged) |

Every failure but #6 is the Loftyo plate. Held out, a *good* Loftyo plate
looks like a failure to the model and a failure on a new object goes unseen:
it has learned "this object" more than "parts breaking loose". No pause level
separates failures from good prints cleanly, so none is proposed. Not wired in.
What would fix it: failures of other objects (the community footage idea),
and good prints of the objects that failed.
