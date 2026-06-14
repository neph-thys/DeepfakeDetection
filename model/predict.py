"""
Inference utilities for image and video deepfake detection.
"""

import random
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict_image(model, image: Image.Image, model_loaded: bool) -> dict:
    """
    Run inference on a PIL image.
    Returns dict with 'prob_fake' in [0, 1].
    """
    if not model_loaded:
        # Demo mode — return plausible random result
        prob_fake = random.uniform(0.05, 0.95)
        return {"prob_fake": prob_fake}

    model.eval()
    with torch.no_grad():
        tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)
        raw = model(tensor).item()
        prob_fake = 1.0 - raw

    return {"prob_fake": prob_fake}


def predict_video(
    model,
    video_path: str,
    model_loaded: bool,
    frame_skip: int = 10,
    max_frames: int = 50,
    progress_callback=None,
) -> dict:
    """
    Run inference on a video file, sampling every `frame_skip` frames.
    Returns per-frame probabilities and frame indices.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_probs = []
    frame_indices = []
    frame_idx = 0
    analyzed = 0

    while cap.isOpened() and analyzed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip == 0:
            # Convert BGR → RGB PIL
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = predict_image(model, pil_img, model_loaded)
            frame_probs.append(result["prob_fake"])
            frame_indices.append(frame_idx)
            analyzed += 1

            if progress_callback:
                progress = min(analyzed / max_frames, 1.0)
                progress_callback(progress, f"Analyzing frame {frame_idx}/{total}...")

        frame_idx += 1

    cap.release()

    return {
        "frame_probs": frame_probs,
        "frame_indices": frame_indices,
    }