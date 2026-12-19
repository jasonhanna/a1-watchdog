"""Train a small "normal vs failure" classifier on our own A1 frames.

Model: torchvision ResNet-18 with torchvision's ImageNet weights (BSD), fine-tuned.
Labels: <data_dir>/dataset/labels.csv from tools/build_dataset.py (time-based;
nothing from Obico's model). Evaluation holds out one whole print run.

    python tools/train_classifier.py              # leave-one-run-out over every run
    python tools/train_classifier.py --save       # also train on everything and save

Saves to <data_dir>/models/ (outside the repo). Uses the GPU if available.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from watchdog.config import Z_PX_PER_MM, ROI_MAX_Y, data_dir, win_to_local  # noqa: E402
import build_dataset as bd  # noqa: E402

D = data_dir()
# Rows of the 1536x1080 frame where plate + print are visible at Z=0. The camera
# rides up with Z, so the plate drops down the image: the band's bottom grows by
# Z_PX_PER_MM per mm of print height (same rule as the watchdog's watched area).
BAND = (60, 420)
# Reading thousands of JPEGs from /mnt/c in WSL is slow: keep a copy of the data
# folder on the Linux disk (same layout) and read from there. Default /opt/a1data
# (owned by the WSL user, so it's browsable at \\wsl.localhost\Ubuntu-24.04\opt\a1data);
# A1_FRAME_CACHE overrides it.
FRAME_CACHE = os.environ.get("A1_FRAME_CACHE") or ("/opt/a1data" if os.path.isdir("/opt/a1data") else None)
DATA_LOCAL = win_to_local(str(D)).replace("\\", "/")


def frame_path(p: str) -> str:
    q = win_to_local(p)
    if FRAME_CACHE and q.startswith(DATA_LOCAL):
        return FRAME_CACHE.rstrip("/") + q[len(DATA_LOCAL):]
    return q


_bd_is_dark = bd.is_dark
bd.is_dark = lambda path: _bd_is_dark(Path(frame_path(str(path))))


SIZE = (896, 336)           # network input (w, h); the band is letterboxed into it
SCALE = 896 / 1536          # constant scale until the band gets taller than SIZE allows
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def band_rows(z_mm: float) -> tuple[int, int]:
    return BAND[0], int(min(BAND[1] + Z_PX_PER_MM * max(z_mm, 0.0), ROI_MAX_Y))


def letterbox(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(SCALE, SIZE[0] / w, SIZE[1] / h)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    out[: img.shape[0], : img.shape[1]] = img
    return out


def load_img(path: str, train: bool, z_mm: float = 0.0) -> np.ndarray:
    y0, y1 = band_rows(z_mm)
    img = cv2.imread(frame_path(path))[y0:y1]
    if train:
        # bed moves sideways in this view: random horizontal shift/crop + light jitter
        h, w = img.shape[:2]
        cw = int(w * random.uniform(0.85, 1.0))
        x0 = random.randint(0, w - cw)
        img = img[:, x0:x0 + cw]
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.75, 1.25), beta=random.uniform(-15, 15))
        if random.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
    img = letterbox(cv2.resize(img, (1536, img.shape[0])) if train else img)
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


WORKERS = 6


class Frames(Dataset):
    def __init__(self, rows, train):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        z = float(r.get("z") or 0.2 * int(r.get("layer") or 0))
        return torch.from_numpy(load_img(r["path"], self.train, z)), torch.tensor(float(r["label"] == "failure"))


class Paths(Dataset):
    def __init__(self, paths, zs):
        self.paths, self.zs = paths, zs

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(load_img(self.paths[i], False, self.zs[i]))


def make_model():
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def train(rows, dev, epochs=8, log=print, per_epoch=3000):
    model = make_model().to(dev)
    pos = sum(r["label"] == "failure" for r in rows)
    neg = len(rows) - pos
    # balance classes by sampling
    weights = [0.5 / pos if r["label"] == "failure" else 0.5 / neg for r in rows]
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=min(len(rows), per_epoch),
                                                     replacement=True)
    dl = DataLoader(Frames(rows, True), batch_size=16, sampler=sampler, num_workers=WORKERS,
                    persistent_workers=WORKERS > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(x).squeeze(1).float()
            loss = lossf(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        log(f"    epoch {ep + 1}/{epochs} loss {tot / n:.3f}")
    return model


@torch.no_grad()
def predict(model, paths, dev, bs=32, zs=None):
    model.eval()
    out = []
    zs = zs or [0.0] * len(paths)
    for x in DataLoader(Paths(paths, zs), batch_size=bs, num_workers=WORKERS):
        x = x.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out += torch.sigmoid(model(x).squeeze(1).float()).cpu().tolist()
    return out


def all_frames(run):
    """Every printing frame of a run in time order (incl. the unsure window)."""
    spec = bd.RUNS[run]
    fr = []
    for src in spec["sources"]:
        for path, t, layer in bd.frames_for(src):
            if layer >= 1 and not bd.is_dark(path):
                fr.append((t, str(path), layer))
    return sorted(fr)


def roll(xs, w):
    return [float(np.mean(xs[max(0, i - w + 1):i + 1])) for i in range(len(xs))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--folds", nargs="*", help="runs to hold out (default: every run)")
    args = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    rows = list(csv.DictReader(open(D / "dataset" / "labels.csv", encoding="utf-8")))
    report = []
    for test_run in args.folds or sorted({r["run"] for r in rows}):
        tr = [r for r in rows if r["run"] != test_run]
        te = [r for r in rows if r["run"] == test_run]
        print(f"\n== fold: test on {test_run} (train {len(tr)} frames, test {len(te)})")
        t0 = time.time()
        model = train(tr, dev, args.epochs)
        print(f"    trained in {time.time() - t0:.0f}s")
        # per-frame on labelled test frames
        p = predict(model, [r["path"] for r in te], dev, zs=[float(r.get("z") or 0) for r in te])
        y = np.array([r["label"] == "failure" for r in te])
        p = np.array(p)
        for thr in (0.5,):
            tp = int(((p >= thr) & y).sum()); fn = int(((p < thr) & y).sum())
            fp = int(((p >= thr) & ~y).sum()); tn = int(((p < thr) & ~y).sum())
            print(f"    per-frame @{thr}: failure frames caught {tp}/{tp + fn}, normal frames flagged {fp}/{fp + tn}")
        # timeline on the whole run, smoothed like the guard (mean of last N frames)
        fr = all_frames(test_run)
        g = bd.RUNS[test_run].get("gcode", bd.LOFTYO)
        job = bd.parse_gcode(g) if g is not None else None
        probs = predict(model, [f for _, f, _ in fr], dev,
                        zs=[job.height_at_layer(L) if job else 0.2 * L for _, _, L in fr])
        spec = bd.RUNS[test_run]
        for w in (5, 10):
            sm = roll(probs, w)
            nmax = max((s for (t, _, _), s in zip(fr, sm) if t < spec["normal_until"]), default=0)
            for thr in (0.5, 0.7):
                first = next((t for (t, _, _), s in zip(fr, sm) if s >= thr), None)
                print(f"    smoothed mean of last {w:2d} frames >= {thr}: first trigger {first} "
                      f"(normal until {spec['normal_until']}, failure visible from {spec['failure_from']}); "
                      f"max during normal {nmax:.2f}")
                report.append((test_run, w, thr, first, nmax))
        with open(D / "dataset" / f"timeline-{test_run}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("time", "prob")] + [(t, f"{q:.3f}") for (t, _, _), q in zip(fr, probs)])
    if args.save:
        print("\n== training final model on all runs")
        model = train(rows, dev, args.epochs)
        out = D / "models"; out.mkdir(exist_ok=True)
        torch.save(model.state_dict(), out / "a1-failure-resnet18.pt")
        model.eval().float().cpu()
        dummy = torch.zeros(1, 3, SIZE[1], SIZE[0])
        torch.onnx.export(model, dummy, str(out / "a1-failure-resnet18.onnx"), input_names=["image"],
                          output_names=["logit"], opset_version=17, dynamo=False)
        # keep every version: models/versions/<date-time>/ (the watchdog uses the top-level copy)
        import shutil
        ver = out / "versions" / time.strftime("%Y%m%d-%H%M")
        ver.mkdir(parents=True, exist_ok=True)
        for f in ("a1-failure-resnet18.pt", "a1-failure-resnet18.onnx"):
            shutil.copy2(out / f, ver / f)
        print("saved", out / "a1-failure-resnet18.pt", "and .onnx (input 1x3x%dx%d, RGB, ImageNet-normalised; "
              "rows %d-%d of the frame)" % (SIZE[1], SIZE[0], BAND[0], BAND[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
