"""Face detection (OpenCV only) + square cropping.

Detector: OpenCV's YuNet (cv2.FaceDetectorYN), a small DNN face detector that ships with
OpenCV's model zoo. If YuNet cannot be used for any reason, OpenCV's Haar cascade is the
fallback - and the app says which one is active, so a fallback is never silent.

The classifier was trained on faces that fill most of a 256x256 frame, so at inference we
hand it a face crop too - not the whole uploaded photo.
"""

import hashlib
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

DEFAULT_MARGIN = 0.4          # extra context around the detected box (fraction of box size)
SCORE_THRESHOLD = 0.7         # YuNet confidence needed to count as a face
MAX_DETECT_SIDE = 1024        # larger images are downscaled for detection only

ROOT = Path(__file__).resolve().parent.parent
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"   # official OpenCV Zoo file
YUNET_URLS = [   # tried in order; every download is verified against YUNET_SHA256
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_NAME,
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET_NAME,
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/" + YUNET_NAME,
]
YUNET_CACHE = [ROOT / "model" / "weights" / YUNET_NAME, Path(tempfile.gettempdir()) / "deepshield" / YUNET_NAME]

_init_lock = threading.Lock()
_detect_lock = threading.Lock()      # one detector instance is shared, so serialise calls
_state = {"yunet": None, "tried": False, "error": "", "haar": None, "haar_tried": False}


@dataclass
class FaceResult:
    crop: Optional[Image.Image]      # square face crop, or None if no face was found
    box: Optional[tuple]             # (x1, y1, x2, y2) of that crop in the original image
    n_faces: int                     # faces found (the largest one is used)
    method: str                      # which detector produced this result


# ── YuNet ──────────────────────────────────────────────────────────────────────
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _opencv_hint() -> str:
    if cv2.__version__.startswith("5"):
        return ' OpenCV 5.x detected - try: pip install "opencv-python-headless>=4.9,<5"'
    return ""


def _ensure_yunet_model() -> Optional[Path]:
    """Return a verified local copy of the YuNet model, downloading it once if needed."""
    for p in YUNET_CACHE:
        try:
            if p.exists() and _sha256(p) == YUNET_SHA256:
                return p
        except OSError:
            pass
    last = "download failed"
    for url in YUNET_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeepShield"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != YUNET_SHA256:
                last = f"checksum mismatch from {url.split('/')[2]}"
                continue
            for dest in YUNET_CACHE:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    return dest
                except OSError:
                    continue
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    _state["error"] = f"could not get the YuNet model ({last})"
    return None


def _get_yunet():
    with _init_lock:
        if _state["yunet"] is not None or _state["tried"]:
            return _state["yunet"]
        _state["tried"] = True
        if not hasattr(cv2, "FaceDetectorYN"):
            _state["error"] = "this OpenCV build has no FaceDetectorYN (need OpenCV >= 4.5.4)"
            return None
        path = _ensure_yunet_model()
        if path is None:
            return None
        try:
            _state["yunet"] = cv2.FaceDetectorYN.create(str(path), "", (320, 320), SCORE_THRESHOLD, 0.3, 5000)
        except Exception as e:
            _state["error"] = f"could not start YuNet: {e}.{_opencv_hint()}"
        return _state["yunet"]


def _scaled_rgb(pil: Image.Image):
    arr = np.asarray(pil)
    h, w = arr.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return arr, scale


def _detect_yunet(pil: Image.Image):
    """Boxes (x1, y1, x2, y2) in original-image pixels; None means YuNet is unavailable."""
    det = _get_yunet()
    if det is None:
        return None
    arr, scale = _scaled_rgb(pil)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    bh, bw = bgr.shape[:2]
    try:
        with _detect_lock:
            det.setInputSize((bw, bh))
            _, faces = det.detect(bgr)
    except Exception as e:
        _state["yunet"] = None                       # stop using it; fall back to Haar from now on
        _state["error"] = f"YuNet failed while detecting: {e}.{_opencv_hint()}"
        return None
    if faces is None:
        return []
    # each row: x, y, w, h, 5 landmarks (x, y), score
    return [(float(f[0]) / scale, float(f[1]) / scale, float(f[0] + f[2]) / scale, float(f[1] + f[3]) / scale)
            for f in faces]


# ── Haar cascade fallback ──────────────────────────────────────────────────────
def _get_haar():
    if _state["haar_tried"]:
        return _state["haar"]
    _state["haar_tried"] = True
    name = "haarcascade_frontalface_default.xml"
    candidates = []
    try:
        candidates.append(cv2.data.haarcascades + name)
    except AttributeError:
        pass
    candidates.append(str(Path(cv2.__file__).parent / "data" / name))
    for path in candidates:
        if Path(path).exists():
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                _state["haar"] = clf
                break
    return _state["haar"]


def _detect_haar(pil: Image.Image):
    clf = _get_haar()
    if clf is None:
        return []
    arr, scale = _scaled_rgb(pil)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    found = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [(x / scale, y / scale, (x + w) / scale, (y + h) / scale) for x, y, w, h in found]


# ── public API ─────────────────────────────────────────────────────────────────
def detector_info() -> dict:
    """Which detector is active. Initialises YuNet (one-time model download) if needed."""
    if _get_yunet() is not None:
        return {"name": "OpenCV YuNet (DNN)", "fallback": False, "note": ""}
    return {"name": "OpenCV Haar cascade", "fallback": True,
            "note": _state["error"] or "YuNet unavailable"}


def _square_crop(pil: Image.Image, box, margin: float):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    W, H = pil.size
    half = max(8.0, min(half, cx, cy, W - cx, H - cy))     # stay inside the image, stay square
    sq = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return pil.crop(sq), sq


def extract_face(image, margin: float = DEFAULT_MARGIN) -> FaceResult:
    """Find the largest face and return it as a square crop."""
    pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
    boxes = _detect_yunet(pil)
    method = "OpenCV YuNet"
    if boxes is None:                                  # YuNet unavailable -> Haar cascade
        boxes, method = _detect_haar(pil), "OpenCV Haar cascade"
    if not boxes:
        return FaceResult(None, None, 0, method)
    largest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    crop, sq = _square_crop(pil, largest, margin)
    return FaceResult(crop, sq, len(boxes), method)
