"""Loading the trained detector and running inference on ONE (face) image."""

from pathlib import Path

import torch
from torchvision import transforms

from model.model import DeepfakeDetector

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = ROOT / "model" / "weights" / "deepfake_detector.pth"

LEGACY_IMG_SIZE = 128            # checkpoints saved by the first version of train.py
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_eval_transform(img_size: int):
    """The ONE preprocessing used for validation, evaluation and the app."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_detector(weights_path=WEIGHTS_PATH):
    """Return (model, meta). On failure model is None and meta['error'] explains why.

    Understands both the new checkpoint format (a dict with 'state_dict' and
    metadata such as img_size) and the old plain state_dict (assumed 128 px).
    """
    path = Path(weights_path)
    if not path.exists():
        return None, {"error": f"No weights found at {path}. Train a model first (see README)."}
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
            meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        else:
            state, meta = ckpt, {"legacy": True}
        meta.setdefault("img_size", LEGACY_IMG_SIZE)
        model = DeepfakeDetector(pretrained=False)   # no ImageNet download at app start
        model.load_state_dict(state)
        model.eval()
        meta["error"] = None
        return model, meta
    except Exception as e:  # corrupted file, wrong architecture, ...
        return None, {"error": f"Could not load weights: {e}"}


@torch.no_grad()
def predict_image(model, meta, image, tta: bool = True) -> dict:
    """Score one PIL image (should already be a face crop).

    tta=True averages the prediction for the image and its horizontal mirror.
    Returns a dict; check result['ok'] before using the numbers.
    """
    if model is None:
        return {"ok": False, "error": (meta or {}).get("error") or "Model not loaded."}
    try:
        x = build_eval_transform(int(meta["img_size"]))(image.convert("RGB")).unsqueeze(0)
        if tta:
            x = torch.cat([x, torch.flip(x, dims=[3])], dim=0)
        p_real = float(model(x).mean())
        return {"ok": True, "error": None, "tta": tta,
                "raw_output": p_real, "prob_real": p_real, "prob_fake": 1.0 - p_real}
    except Exception as e:
        return {"ok": False, "error": f"Prediction failed: {e}"}


@torch.no_grad()
def predict_batch(model, meta, images, tta: bool = True, chunk: int = 32):
    """P(fake) for a list of PIL face crops - same preprocessing as predict_image, but batched."""
    tf = build_eval_transform(int(meta["img_size"]))
    out = []
    for i in range(0, len(images), chunk):
        x = torch.stack([tf(im.convert("RGB")) for im in images[i:i + chunk]])
        p_real = model(x)
        if tta:
            p_real = (p_real + model(torch.flip(x, dims=[3]))) / 2
        out.extend((1.0 - p_real).tolist())
    return out
