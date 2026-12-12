"""
Train the deepfake detector.

Laptop / CPU (quick, lower accuracy):
    python model/train.py

Kaggle / Colab GPU (recommended for the real run):
    python model/train.py --data_dir /kaggle/input/140k-real-and-fake-faces \
        --subset 20000 --val_subset 0 --epochs 8

Everything not given on the command line is chosen automatically:
GPU -> 224 px, batch 64, 2 workers.   CPU -> 128 px, batch 16, 0 workers.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "model" / "model.py").exists():
            return p
    return here.parent


ROOT = _find_root()
os.chdir(ROOT)                    # relative paths always start at the project root
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torchvision import datasets

from model.data import balanced_subset, build_train_transform, find_split_root
from model.metrics import summarize
from model.model import DeepfakeDetector
from model.predict import build_eval_transform


@torch.no_grad()
def collect(model, loader, device, real_idx):
    """Run the model over a loader -> (loss, p_real, is_real) as NumPy values."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total, logits_all, real_all = 0.0, [], []
    for x, labels in loader:
        is_real = (labels == real_idx).float()
        z = model.logits(x.to(device)).cpu()
        total += criterion(z, is_real).item()
        logits_all.append(z)
        real_all.append(is_real)
    z, is_real = torch.cat(logits_all), torch.cat(real_all)
    return total / len(is_real), torch.sigmoid(z).numpy(), is_real.numpy().astype(int)


def main(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_gpu = device.type == "cuda"
    img_size = args.img_size or (224 if on_gpu else 128)
    batch_size = args.batch_size or (64 if on_gpu else 16)
    workers = args.workers if args.workers >= 0 else (2 if on_gpu else 0)
    if not on_gpu:
        torch.set_num_threads(os.cpu_count() or 1)

    print(f"Device: {device} | img_size={img_size} | batch={batch_size} | workers={workers}")

    split_root = find_split_root(args.data_dir)
    train_full = datasets.ImageFolder(split_root / "train", build_train_transform(img_size, args.degrade_p))
    val_full = datasets.ImageFolder(split_root / "valid", build_eval_transform(img_size))
    if set(train_full.class_to_idx) != {"fake", "real"}:
        raise SystemExit(f"Expected folders 'fake' and 'real', found {train_full.class_to_idx}")
    real_idx = train_full.class_to_idx["real"]
    print(f"Classes: {train_full.class_to_idx}  (model output = P(real))")

    train_ds = balanced_subset(train_full, args.subset)
    val_ds = balanced_subset(val_full, args.val_subset)
    print(f"Train images: {len(train_ds)} | Validation images: {len(val_ds)}")

    loader_kw = dict(num_workers=workers, pin_memory=on_gpu, persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    model = DeepfakeDetector(pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()   # balanced classes -> plain BCE is enough

    def new_optimizer(lr, epochs_left):
        opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        sched = OneCycleLR(opt, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs_left)
        return opt, sched

    warm_epochs = max(1, args.epochs // 2)          # phase 1: head only
    optimizer, scheduler = new_optimizer(args.lr, warm_epochs if args.epochs > 1 else 1)

    weights_path = ROOT / "model" / "weights" / "deepfake_detector.pth"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    log, best_auc = [], -1.0

    print("\n epoch | train loss | val loss | val acc | val AUC | val F1 |  time")
    print("-" * 70)
    for epoch in range(1, args.epochs + 1):
        if epoch == warm_epochs + 1:                 # phase 2: fine-tune the last blocks
            model.unfreeze_last_n(3)
            optimizer, scheduler = new_optimizer(args.lr * 0.2, args.epochs - warm_epochs)
            print(f" -> epoch {epoch}: unfroze the last 3 backbone blocks")

        t0 = time.time()
        model.train()
        running, seen = 0.0, 0
        for x, t in train_loader:
            x, t = x.to(device), (t == real_idx).float().to(device)
            optimizer.zero_grad()
            loss = criterion(model.logits(x), t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(t)
            seen += len(t)

        val_loss, p_real, is_real = collect(model, val_loader, device, real_idx)
        m = summarize(1 - is_real, 1 - p_real, threshold=0.5)   # fake = positive class
        row = {"epoch": epoch, "train_loss": running / max(seen, 1), "val_loss": val_loss,
               "val_acc": m["accuracy"], "val_auc": m["auc"], "val_f1": m["f1"], "seconds": time.time() - t0}
        log.append(row)
        print(f" {epoch:5d} | {row['train_loss']:10.4f} | {val_loss:8.4f} | {m['accuracy']:7.3f} | "
              f"{m['auc']:7.3f} | {m['f1']:6.3f} | {row['seconds']:4.0f}s", flush=True)

        if m["auc"] > best_auc:
            best_auc = m["auc"]
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "img_size": int(img_size),
                "class_to_idx": {k: int(v) for k, v in train_full.class_to_idx.items()},
                "output": "p_real",
                "epoch": int(epoch),
                "val": {k: float(v) for k, v in m.items()},
                "train_images": int(len(train_ds)),
                "epochs": int(args.epochs),
            }, weights_path)
            print(f"         saved best checkpoint (val AUC {best_auc:.4f})")

    (ROOT / "reports" / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nDone. Best validation AUC: {best_auc:.4f}\nWeights: {weights_path}\n"
          f"Next: python model/evaluate.py --split valid   then   python model/evaluate.py --split test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the deepfake detector")
    ap.add_argument("--data_dir", default="data", help="folder that contains real_vs_fake/real-vs-fake/")
    ap.add_argument("--subset", type=int, default=2500, help="train images per class (0 = all)")
    ap.add_argument("--val_subset", type=int, default=1000, help="validation images per class (0 = all)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img_size", type=int, default=0, help="0 = auto (224 on GPU, 128 on CPU)")
    ap.add_argument("--batch_size", type=int, default=0, help="0 = auto")
    ap.add_argument("--workers", type=int, default=-1, help="-1 = auto")
    ap.add_argument("--degrade_p", type=float, default=0.3, help="chance of JPEG/blur/rescale augmentation")
    ap.add_argument("--no_pretrained", action="store_true", help="skip ImageNet weights (debugging only)")
    main(ap.parse_args())
