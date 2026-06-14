"""
diagnose.py — Run this to find out why the model overpredicts fake.
Place in project root and run: python diagnose.py
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import random
from torchvision import datasets, transforms
from torch.utils.data import Subset
from PIL import Image

from model import DeepfakeDetector

# ── 1. Check class label mapping ───────────────────────────────────────────────
print("=" * 60)
print("STEP 1 — Class label mapping (ImageFolder sorts alphabetically)")
print("=" * 60)

data_path = Path("data/real_vs_fake/real-vs-fake/train")
if not data_path.exists():
    print(f"❌ Data not found at {data_path}")
    sys.exit(1)

ds = datasets.ImageFolder(data_path, transforms.ToTensor())
print(f"class_to_idx = {ds.class_to_idx}")
print()

# IMPORTANT: fake=0 means label 0 = fake, label 1 = real
# The model outputs P(fake), so we need to confirm which index is which
fake_idx = ds.class_to_idx.get("fake", "NOT FOUND")
real_idx = ds.class_to_idx.get("real", "NOT FOUND")
print(f"  'fake' folder → label {fake_idx}")
print(f"  'real' folder → label {real_idx}")
print()

if fake_idx == 1 and real_idx == 0:
    print("⚠️  LABEL FLIP DETECTED!")
    print("   ImageFolder assigned fake=1, real=0")
    print("   But the model was trained treating label=1 as fake.")
    print("   → Fix: invert predictions in predict.py (prob_fake = 1 - output)")
elif fake_idx == 0 and real_idx == 1:
    print("✅ Labels look correct: fake=0, real=1")
    print("   Model output = P(label=1) = P(real)")
    print("   → In predict.py, prob_fake should be = 1 - model_output")
else:
    print(f"⚠️  Unexpected mapping: fake={fake_idx}, real={real_idx}")

# ── 2. Check if weights exist ──────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 2 — Model weights")
print("=" * 60)

weights_path = Path("model/weights/deepfake_detector.pth")
if not weights_path.exists():
    print("❌ No weights found — model is untrained (random predictions)")
    print("   Run: python model/train.py")
    sys.exit(0)
else:
    print(f"✅ Weights found: {weights_path}")
    size_mb = weights_path.stat().st_size / 1e6
    print(f"   File size: {size_mb:.1f} MB")

# ── 3. Run predictions on known real and fake images ──────────────────────────
print()
print("=" * 60)
print("STEP 3 — Sample predictions on real vs fake images")
print("=" * 60)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = DeepfakeDetector(pretrained=False)
state = torch.load(weights_path, map_location="cpu")
model.load_state_dict(state)
model.eval()

def predict_raw(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        return model(tensor).item()

real_folder = data_path / "real"
fake_folder = data_path / "fake"

real_imgs = list(real_folder.glob("*.jpg"))[:10]
fake_imgs = list(fake_folder.glob("*.jpg"))[:10]

random.shuffle(real_imgs)
random.shuffle(fake_imgs)

print(f"\nRaw model output on 5 REAL images (should be LOW if output = P(fake)):")
real_outputs = []
for p in real_imgs[:5]:
    out = predict_raw(p)
    real_outputs.append(out)
    label = "✅ low (good)" if out < 0.5 else "❌ high (bad - overpredicting fake)"
    print(f"  {p.name}: {out:.4f}  {label}")

print(f"\nRaw model output on 5 FAKE images (should be HIGH if output = P(fake)):")
fake_outputs = []
for p in fake_imgs[:5]:
    out = predict_raw(p)
    fake_outputs.append(out)
    label = "✅ high (good)" if out > 0.5 else "❌ low (bad - labels flipped?)"
    print(f"  {p.name}: {out:.4f}  {label}")

avg_real = sum(real_outputs) / len(real_outputs)
avg_fake = sum(fake_outputs) / len(fake_outputs)

print()
print(f"Average output on REAL images: {avg_real:.4f}")
print(f"Average output on FAKE images: {avg_fake:.4f}")
print()

# ── 4. Diagnosis ───────────────────────────────────────────────────────────────
print("=" * 60)
print("DIAGNOSIS")
print("=" * 60)

if avg_real > 0.5 and avg_fake > 0.5:
    print("🔴 Model outputs HIGH for both real and fake.")
    print("   Most likely cause: LABELS WERE FLIPPED during training.")
    print("   Fix → in model/predict.py, change:")
    print('     prob_fake = model_output')
    print('   to:')
    print('     prob_fake = 1 - model_output')
    print()
    print("   OR retrain after fixing the label order in train.py.")

elif avg_real < 0.3 and avg_fake > 0.7:
    print("✅ Model is working correctly!")
    print("   Low output for real, high output for fake.")
    print("   If app still overpredicts, lower the confidence threshold slider.")

elif avg_real > avg_fake:
    print("🔴 Model outputs HIGHER for real than fake — labels are definitely flipped.")
    print("   Fix → in model/predict.py:")
    print('     prob_fake = 1 - model_output')

elif avg_fake > avg_real and avg_real > 0.4:
    print("🟡 Model direction is correct but confidence is low.")
    print("   The model hasn't converged well enough.")
    print("   Fix → retrain with more epochs or more data:")
    print("     python model/train.py --subset 5000 --epochs 15")

else:
    print("🟡 Results are mixed. Try retraining with more data.")
    print("   python model/train.py --subset 5000 --epochs 15")