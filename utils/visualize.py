"""Grad-CAM: which image regions pushed the score toward FAKE."""

import cv2
import numpy as np
import torch
from PIL import Image

from model.predict import build_eval_transform


def generate_gradcam(model, meta, face_img: Image.Image, target: str = "fake"):
    """Return (overlay PIL image | None, error message | None).

    The network outputs P(real), so the 'fake' evidence is the NEGATIVE logit.
    Nothing is faked: if this fails, the caller gets an error, not a made-up heatmap.
    """
    if model is None:
        return None, "Model not loaded."
    handle = None
    try:
        size = int(meta.get("img_size", 128))
        x = build_eval_transform(size)(face_img.convert("RGB")).unsqueeze(0).requires_grad_(True)
        store = {}

        def fwd_hook(_module, _inp, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        handle = model.features[-1].register_forward_hook(fwd_hook)
        model.eval()
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            z = model.logits(x).sum()                 # > 0 means 'real'
            (-z if target == "fake" else z).backward()

        act = store["act"].detach()[0]                # (C, h, w)
        grad = store["grad"].detach()[0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        if float(cam.max()) <= 0:
            return None, f"No region increased the '{target}' score for this image."
        cam = (cam / cam.max()).numpy()

        base = np.asarray(face_img.convert("RGB").resize((256, 256)))
        cam_up = np.clip(cv2.resize(cam, (256, 256), interpolation=cv2.INTER_CUBIC), 0, 1)
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return Image.fromarray(cv2.addWeighted(base, 0.55, heat, 0.45, 0)), None
    except Exception as e:
        return None, f"Grad-CAM unavailable: {e}"
    finally:
        if handle is not None:
            handle.remove()
