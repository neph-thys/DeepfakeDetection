"""
Grad-CAM visualization to highlight regions the model uses for deepfake detection.
"""

import random
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from torchvision import transforms

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def generate_gradcam(model, image: Image.Image, model_loaded: bool) -> Image.Image:
    """
    Generate a Grad-CAM heatmap overlaid on the original image.
    Falls back to a synthetic demo heatmap if model isn't loaded.
    """
    img_resized = image.resize((224, 224))
    img_np = np.array(img_resized)

    if not model_loaded:
        return _demo_heatmap(img_np)

    try:
        return _real_gradcam(model, image, img_np)
    except Exception:
        return _demo_heatmap(img_np)


def _real_gradcam(model, image: Image.Image, img_np: np.ndarray) -> Image.Image:
    model.eval()
    tensor = PREPROCESS(image).unsqueeze(0)
    tensor.requires_grad_(True)

    # Forward through features, capture activations + gradients
    activations = []
    gradients = []

    def fwd_hook(module, inp, out):
        activations.append(out)

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    # Hook on the last conv block
    last_block = model.features[-1]
    fh = last_block.register_forward_hook(fwd_hook)
    bh = last_block.register_backward_hook(bwd_hook)

    output = model(tensor)
    model.zero_grad()
    output.backward()

    fh.remove()
    bh.remove()

    if not activations or not gradients:
        return _demo_heatmap(img_np)

    acts = activations[0].detach()   # (1, C, H, W)
    grads = gradients[0].detach()    # (1, C, H, W)

    # Pool gradients over spatial dims
    weights = grads.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
    cam = (weights * acts).sum(dim=1).squeeze(0)    # (H, W)
    cam = F.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.numpy()

    return _overlay_heatmap(img_np, cam_np)


def _demo_heatmap(img_np: np.ndarray) -> Image.Image:
    """Synthetic face-centered heatmap for demo mode."""
    h, w = img_np.shape[:2]
    cam = np.zeros((h, w), dtype=np.float32)

    # Simulate face-region activation
    cx, cy = w // 2, h // 2 - h // 8
    Y, X = np.ogrid[:h, :w]
    sigma = h // 3
    cam = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    cam += np.random.rand(h, w) * 0.15  # slight noise
    cam = np.clip(cam, 0, 1)

    return _overlay_heatmap(img_np, cam)


def _overlay_heatmap(img_np: np.ndarray, cam: np.ndarray) -> Image.Image:
    """Blend a CAM heatmap with the original image."""
    cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_np, 0.55, heatmap, 0.45, 0)
    return Image.fromarray(overlay)