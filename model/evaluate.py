"""
Measure the trained model honestly.

1) Pick a decision threshold on the VALIDATION split (never on test):
       python model/evaluate.py --split valid
2) Report final numbers once on the held-out TEST split:
       python model/evaluate.py --split test
3) Check generalisation on your OWN photos (folders  my_photos/real  and  my_photos/fake):
       python model/evaluate.py --ood_dir my_photos

4) Check VIDEOS (folders  my_videos/real  and  my_videos/fake):
       python model/evaluate.py --video_dir my_videos --frames 24

Quick check on a laptop: add  --limit 500  (images per class).
Results are written to reports/ (JSON + PNG charts) and shown in the app.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "model" / "model.py").exists():
            return p
    return here.parent


ROOT = _find_root()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import datasets

from model.data import balanced_subset, find_split_root
from model.metrics import roc_points, summarize, threshold_for_fpr, youden_threshold
from model.predict import build_eval_transform, load_detector, predict_image
from utils.preprocess import extract_face
from utils.video import analyze_video

REPORTS = ROOT / "reports"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def show(title, m):
    print(f"\n{title}  (threshold {m['threshold']:.3f}, n={m['n']})")
    print(f"  accuracy {m['accuracy']:.3f} | precision {m['precision']:.3f} | recall {m['recall']:.3f} "
          f"| F1 {m['f1']:.3f} | AUC {m['auc']:.3f}")
    print(f"  real samples wrongly flagged fake: {m['fp']}/{m['fp'] + m['tn']} ({m['fpr']:.1%})   "
          f"fakes missed: {m['fn']}/{m['fn'] + m['tp']} ({m['fnr']:.1%})")


def save_plots(y_fake, p_fake, m, tag):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping PNG charts; pip install matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="black", fontsize=14)
    ax.set_xticks([0, 1], ["pred real", "pred fake"])
    ax.set_yticks([0, 1], ["actually real", "actually fake"])
    ax.set_title(f"Confusion matrix ({tag})")
    fig.tight_layout(); fig.savefig(REPORTS / f"confusion_{tag}.png", dpi=150); plt.close(fig)

    fpr, tpr, _ = roc_points(y_fake, p_fake)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC = {m['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve ({tag})"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(REPORTS / f"roc_{tag}.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bins = np.linspace(0, 1, 26)
    ax.hist(p_fake[y_fake == 0], bins=bins, alpha=0.6, label="real")
    ax.hist(p_fake[y_fake == 1], bins=bins, alpha=0.6, label="fake")
    ax.axvline(m["threshold"], color="k", ls="--", lw=1)
    ax.set_xlabel("predicted P(fake)"); ax.set_ylabel("images"); ax.legend()
    ax.set_title(f"Score distribution ({tag})")
    fig.tight_layout(); fig.savefig(REPORTS / f"scores_{tag}.png", dpi=150); plt.close(fig)
    print(f"Charts saved to {REPORTS}")


@torch.no_grad()
def score_split(model, meta, split, limit, batch_size, tta):
    root = find_split_root(ARGS.data_dir)
    ds = datasets.ImageFolder(root / split, build_eval_transform(int(meta["img_size"])))
    fake_idx = ds.class_to_idx["fake"]
    sub = balanced_subset(ds, limit)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=0)
    p_fake, y_fake = [], []
    for i, (x, labels) in enumerate(loader):
        p_real = model(x)
        if tta:
            p_real = (p_real + model(torch.flip(x, dims=[3]))) / 2
        p_fake.append(1 - p_real.numpy())
        y_fake.append((labels == fake_idx).numpy().astype(int))
        if (i + 1) % 20 == 0:
            print(f"  scored {(i + 1) * batch_size} images...", flush=True)
    return np.concatenate(y_fake), np.concatenate(p_fake)


def run_dataset(model, meta):
    y, p = score_split(model, meta, ARGS.split, ARGS.limit, ARGS.batch_size, not ARGS.no_tta)
    REPORTS.mkdir(exist_ok=True)
    thr_file = REPORTS / "threshold.json"

    if ARGS.split == "valid":
        thresholds = {
            "recommended": youden_threshold(y, p),            # balances false alarms and misses
            "fpr_5pct": threshold_for_fpr(y, p, 0.05),         # stricter: <=5% real photos flagged
            "chosen_on": "valid",
        }
        thr_file.write_text(json.dumps(thresholds, indent=2))
        print(f"\nThresholds chosen on the validation split -> {thr_file}\n  {thresholds}")
        threshold = thresholds["recommended"]
    elif ARGS.threshold is not None:
        threshold = ARGS.threshold
    elif thr_file.exists():
        threshold = json.loads(thr_file.read_text())["recommended"]
        print(f"Using the validation-chosen threshold {threshold:.3f} from {thr_file}")
    else:
        threshold = 0.5
        print("No threshold.json found - using 0.5. Run with --split valid first for a tuned threshold.")

    at_half, at_thr = summarize(y, p, 0.5), summarize(y, p, threshold)
    show("At the default threshold 0.5", at_half)
    show("At the chosen threshold", at_thr)
    out = {"split": ARGS.split, "tta": not ARGS.no_tta, "img_size": int(meta["img_size"]),
           "at_0.5": at_half, "at_chosen": at_thr}
    (REPORTS / f"metrics_{ARGS.split}.json").write_text(json.dumps(out, indent=2))
    save_plots(y, p, at_thr, ARGS.split)


def run_ood(model, meta):
    root = Path(ARGS.ood_dir)
    y, p, n_total, n_noface = [], [], 0, 0
    for label, name in [(0, "real"), (1, "fake")]:
        files = sorted(f for f in (root / name).glob("*") if f.suffix.lower() in IMG_EXT)
        if not files:
            print(f"Warning: no images in {root / name}")
        for f in files:
            n_total += 1
            try:
                img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            except Exception:
                n_total -= 1
                continue
            face = extract_face(img, ARGS.margin)
            if face.crop is None:
                n_noface += 1
                continue
            r = predict_image(model, meta, face.crop, tta=not ARGS.no_tta)
            if r["ok"]:
                y.append(label)
                p.append(r["prob_fake"])
    if not y:
        raise SystemExit("No usable images found. Expected folders: <ood_dir>/real and <ood_dir>/fake")
    y, p = np.array(y), np.array(p)
    thr_file = REPORTS / "threshold.json"
    threshold = ARGS.threshold if ARGS.threshold is not None else (
        json.loads(thr_file.read_text())["recommended"] if thr_file.exists() else 0.5)
    m = summarize(y, p, threshold)
    print(f"\nOwn photos: {n_total} images, face found in {n_total - n_noface} "
          f"({(n_total - n_noface) / max(n_total, 1):.0%}); scored {len(y)}")
    show("Own-photo results", m)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics_ood.json").write_text(json.dumps(
        {"images": n_total, "no_face": n_noface, "metrics": m, "margin": ARGS.margin}, indent=2))
    save_plots(y, p, m, "ood")


def run_video(model, meta):
    """One score per video = mean P(fake) over the sampled frames that contain a face."""
    root = Path(ARGS.video_dir)
    y, scores, skipped = [], [], []
    for label, name in [(0, "real"), (1, "fake")]:
        files = sorted(f for f in (root / name).glob("*") if f.suffix.lower() in VIDEO_EXT)
        if not files:
            print(f"Warning: no videos in {root / name}")
        for f in files:
            r = analyze_video(f, model, meta, ARGS.frames, ARGS.margin, tta=not ARGS.no_tta)
            if not r["ok"]:
                skipped.append({"file": f.name, "reason": r["error"]})
                print(f"  skipped {name}/{f.name}: {r['error']}")
                continue
            p = [fr.p_fake for fr in r["frames"] if fr.p_fake is not None]
            y.append(label)
            scores.append(float(np.mean(p)))
            print(f"  {name}/{f.name}: mean P(fake) {scores[-1]:.3f}  ({r['n_with_face']}/{r['n_sampled']} frames with a face)")
    if not y:
        raise SystemExit("No usable videos. Expected folders: <video_dir>/real and <video_dir>/fake")
    y, p = np.array(y), np.array(scores)
    thr_file = REPORTS / "threshold.json"
    threshold = ARGS.threshold if ARGS.threshold is not None else (
        json.loads(thr_file.read_text())["recommended"] if thr_file.exists() else 0.5)
    m = summarize(y, p, threshold)
    print(f"\nVideos scored: {len(y)} ({int((y == 0).sum())} real, {int((y == 1).sum())} fake); skipped: {len(skipped)}")
    show("Video-level results", m)
    if len(y) < 20:
        print("  Note: with fewer than ~20 videos these numbers are very noisy.")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics_video.json").write_text(json.dumps(
        {"videos": int(len(y)), "skipped": skipped, "frames_per_video": ARGS.frames, "margin": ARGS.margin,
         "aggregation": "mean P(fake) over sampled frames with a face", "metrics": m}, indent=2))
    save_plots(y, p, m, "video")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate the trained detector")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--limit", type=int, default=0, help="images per class (0 = all)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no_tta", action="store_true", help="disable horizontal-flip averaging")
    ap.add_argument("--ood_dir", default=None, help="folder with real/ and fake/ of your own photos")
    ap.add_argument("--margin", type=float, default=0.4, help="face-crop margin for --ood_dir / --video_dir")
    ap.add_argument("--video_dir", default=None, help="folder with real/ and fake/ videos")
    ap.add_argument("--frames", type=int, default=24, help="frames sampled per video for --video_dir")
    ARGS = ap.parse_args()

    net, info = load_detector(ARGS.weights) if ARGS.weights else load_detector()
    if net is None:
        raise SystemExit(info["error"])
    print(f"Loaded weights (img_size={info['img_size']}"
          f"{', legacy checkpoint' if info.get('legacy') else ''})")
    if ARGS.video_dir:
        run_video(net, info)
    elif ARGS.ood_dir:
        run_ood(net, info)
    else:
        run_dataset(net, info)
