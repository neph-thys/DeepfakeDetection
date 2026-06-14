"""
Training script for DeepfakeDetector — CPU-optimized for laptops.

Dataset: "140k Real and Fake Faces" on Kaggle
  https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

We use only a small balanced subset (~2500 real + 2500 fake) so training
completes in 20-40 minutes on a CPU laptop.

Usage:
    python model/train.py

    # Or with custom options:
    python model/train.py --data_dir data/ --epochs 10 --subset 2500

Dataset folder structure expected (matches Kaggle download):
    data/
        real_vs_fake/
            real-vs-fake/
                train/
                    real/
                    fake/
                valid/
                    real/
                    fake/
                test/
                    real/
                    fake/
"""

import argparse
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from model import DeepfakeDetector, FocalLoss

torch.manual_seed(42)
random.seed(42)


# ─── Transforms ────────────────────────────────────────────────────────────────
# Small input size (128) for speed on CPU — still good accuracy
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((144, 144)),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ─── Balanced Subset ───────────────────────────────────────────────────────────
def balanced_subset(dataset, n_per_class: int):
    """
    Pick n_per_class samples from each class, return a Subset.
    Keeps real/fake perfectly balanced.
    """
    class_indices = {}
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices.setdefault(label, []).append(idx)

    chosen = []
    for label, indices in class_indices.items():
        random.shuffle(indices)
        chosen.extend(indices[:n_per_class])

    random.shuffle(chosen)
    return Subset(dataset, chosen)


# ─── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(preds, targets, threshold=0.5):
    pred_labels = (preds > threshold).float()
    tp = ((pred_labels == 1) & (targets == 1)).sum().float()
    tn = ((pred_labels == 0) & (targets == 0)).sum().float()
    fp = ((pred_labels == 1) & (targets == 0)).sum().float()
    fn = ((pred_labels == 0) & (targets == 1)).sum().float()

    accuracy  = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    return dict(accuracy=accuracy.item(), precision=precision.item(),
                recall=recall.item(), f1=f1.item())


# ─── Training Loop ─────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cpu")
    print("🖥️  Training on: CPU (Intel UHD optimized)")
    torch.set_num_threads(os.cpu_count())  # use all CPU cores

    # ── Paths ──
    base = Path(args.data_dir) / "real_vs_fake" / "real-vs-fake"
    train_path = base / "train"
    val_path   = base / "valid"

    if not train_path.exists():
        print(f"\n❌ Data not found at {train_path}")
        print("   Please follow the setup steps in README.md to download the dataset.")
        return

    # ── Datasets ──
    full_train = datasets.ImageFolder(train_path, TRAIN_TRANSFORMS)
    full_val   = datasets.ImageFolder(val_path,   VAL_TRANSFORMS)

    train_ds = balanced_subset(full_train, args.subset)
    val_ds   = balanced_subset(full_val,   args.subset // 5)  # 20% of train size for val

    print(f"📂 Train subset: {len(train_ds)} | Val subset: {len(val_ds)}")
    print(f"   Classes: {full_train.class_to_idx}")
    print(f"   Input size: 128×128  |  Batch: {args.batch_size}")
    print(f"   Epochs: {args.epochs}  |  Threads: {torch.get_num_threads()}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)  # num_workers=0 for Windows/CPU stability
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    # ── Model ──
    model = DeepfakeDetector(pretrained=True, dropout=0.3).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"🧠 MobileNetV3-Small | Trainable: {trainable:,} / {total:,} params")

    criterion = FocalLoss(alpha=0.25, gamma=2.0)

    # Phase 1: Train head only (fast)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr,
                           steps_per_epoch=len(train_loader),
                           epochs=args.epochs)

    weights_dir = Path("model/weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = 0.0

    print("\n" + "─"*70)
    print(f"{'Epoch':>6} {'TrLoss':>8} {'TrAcc':>7} {'TrF1':>7} │ {'VlLoss':>8} {'VlAcc':>7} {'VlF1':>7} {'Time':>6}")
    print("─"*70)

    for epoch in range(1, args.epochs + 1):

        # ── Unfreeze last 3 blocks at halfway point ──
        if epoch == args.epochs // 2 + 1:
            model.unfreeze_last_n(3)
            new_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n🔓 Epoch {epoch}: Unfroze last 3 blocks ({new_trainable:,} trainable params)\n")
            optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=args.lr * 0.2, weight_decay=1e-4)
            scheduler = OneCycleLR(optimizer, max_lr=args.lr * 0.2,
                                   steps_per_epoch=len(train_loader),
                                   epochs=args.epochs - epoch + 1)

        # ── Train ──
        model.train()
        t_loss, all_p, all_t = 0.0, [], []
        t0 = time.time()

        for imgs, labels in train_loader:
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = criterion(preds, labels.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            t_loss += loss.item()
            all_p.extend(preds.detach().tolist())
            all_t.extend(labels.tolist())

        tm = compute_metrics(torch.tensor(all_p), torch.tensor(all_t))

        # ── Validate ──
        model.eval()
        v_loss, val_p, val_t = 0.0, [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                preds = model(imgs)
                v_loss += criterion(preds, labels.float()).item()
                val_p.extend(preds.tolist())
                val_t.extend(labels.tolist())

        vm = compute_metrics(torch.tensor(val_p), torch.tensor(val_t))
        elapsed = time.time() - t0

        print(f"{epoch:>6} {t_loss/len(train_loader):>8.4f} {tm['accuracy']:>7.3f} {tm['f1']:>7.3f} │ "
              f"{v_loss/len(val_loader):>8.4f} {vm['accuracy']:>7.3f} {vm['f1']:>7.3f} {elapsed:>5.0f}s")

        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            save_path = weights_dir / "deepfake_detector.pth"
            torch.save(model.state_dict(), save_path)
            print(f"         💾 Saved best model (Val F1={best_val_f1:.4f})")

    print("─"*70)
    print(f"\n✅ Done! Best Val F1: {best_val_f1:.4f}")
    print(f"   Weights saved → model/weights/deepfake_detector.pth")
    print(f"\n▶  Now run:  streamlit run app.py")


# ─── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepfakeDetector (CPU-optimized)")
    parser.add_argument("--data_dir", type=str,   default="data/",
                        help="Root folder containing real_vs_fake/real-vs-fake/")
    parser.add_argument("--epochs",   type=int,   default=10,
                        help="Number of epochs (10 ≈ 30min on Intel UHD)")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size (keep ≤16 for CPU RAM)")
    parser.add_argument("--lr",       type=float, default=3e-4)
    parser.add_argument("--subset",   type=int,   default=2500,
                        help="Samples per class for training (2500 ≈ 150MB)")
    args = parser.parse_args()
    train(args)