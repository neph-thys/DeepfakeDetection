"""
Face detection and preprocessing using MTCNN.
Falls back to OpenCV Haar if MTCNN is not available.
"""

import numpy as np
import cv2
from PIL import Image

try:
    from facenet_pytorch import MTCNN

    _MTCNN = MTCNN(keep_all=False, post_process=False, device="cpu")
    USE_MTCNN = True
except ImportError:
    USE_MTCNN = False
    _MTCNN = None

# OpenCV fallback
_HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def extract_face(img_np: np.ndarray, margin: float = 0.2):
    """
    Detect the primary face in an image and return a cropped PIL image.

    Args:
        img_np: HxWx3 uint8 numpy array (RGB).
        margin: fractional padding around the detected bounding box.

    Returns:
        (face_pil, bbox) where face_pil is a PIL Image or None if no face found.
        bbox is (x1, y1, x2, y2) or None.
    """
    h, w = img_np.shape[:2]

    # ── MTCNN ──────────────────────────────────────────────────────────────────
    if USE_MTCNN and _MTCNN is not None:
        try:
            pil_img = Image.fromarray(img_np)
            boxes, _ = _MTCNN.detect(pil_img)
            if boxes is not None and len(boxes) > 0:
                x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                return _crop_with_margin(img_np, x1, y1, x2, y2, margin, h, w)
        except Exception:
            pass  # fallthrough to Haar

    # ── Haar Cascade fallback ──────────────────────────────────────────────────
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    faces = _HAAR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        x, y, fw, fh = faces[0]
        return _crop_with_margin(img_np, x, y, x + fw, y + fh, margin, h, w)

    # No face detected — return the full image as fallback
    return Image.fromarray(img_np), None


def _crop_with_margin(img, x1, y1, x2, y2, margin, h, w):
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)
    crop = img[y1:y2, x1:x2]
    return Image.fromarray(crop), (x1, y1, x2, y2)


def preprocess_for_model(face_pil: Image.Image, size: int = 224) -> np.ndarray:
    """Resize and normalize a face PIL image to a numpy float32 array."""
    face_resized = face_pil.resize((size, size))
    arr = np.array(face_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    return (arr - mean) / std