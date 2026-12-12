"""Video analysis.

Pipeline: sample frames evenly -> OpenCV face detection in each -> score every face crop with the
image model (batched) -> combine the per-frame scores into one video score.

The model looks at single frames only. It does not look at motion, lip-sync or audio.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

from model.predict import predict_batch
from utils.preprocess import DEFAULT_MARGIN, extract_face


@dataclass
class FrameResult:
    index: int                        # frame number in the video
    time_s: Optional[float]           # position in seconds (None if the file has no valid frame rate)
    p_fake: Optional[float]           # None = no face found in this frame
    crop: Optional[Image.Image]       # the face crop that was scored


def sample_indices(n_frames: int, n_samples: int):
    """Frame numbers at the centres of n equal segments (skips black first/last frames)."""
    if n_frames <= 0 or n_samples <= 0:
        return []
    n = min(n_samples, n_frames)
    return sorted({int((i + 0.5) * n_frames / n) for i in range(n)})


def _frame_count(cap, path) -> int:
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n > 0:
        return n
    c = cv2.VideoCapture(str(path))           # some containers (webm/mkv) do not report a count
    n = 0
    while n < 60000 and c.grab():
        n += 1
    c.release()
    return n


def _iter_seek(path, indices):
    cap = cv2.VideoCapture(str(path))
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                yield idx, frame
    finally:
        cap.release()


def _iter_sequential(path, indices):
    wanted, last = set(indices), max(indices)
    cap = cv2.VideoCapture(str(path))
    try:
        i = 0
        while i <= last and cap.grab():
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield i, frame
            i += 1
    finally:
        cap.release()


def video_stats(p_fake_list, threshold: float) -> dict:
    """Summary of the per-frame P(fake) values. The video score is their mean."""
    p = np.asarray(p_fake_list, dtype=float)
    if p.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "std": float("nan"),
                "max": float("nan"), "flagged": 0, "flagged_frac": 0.0}
    flagged = int((p >= threshold).sum())
    return {"n": int(p.size), "mean": float(p.mean()), "median": float(np.median(p)), "std": float(p.std()),
            "max": float(p.max()), "flagged": flagged, "flagged_frac": flagged / p.size}


def analyze_video(path, model, meta, num_frames: int = 24, margin: float = DEFAULT_MARGIN, tta: bool = True,
                  progress: Optional[Callable[[float, str], None]] = None, min_faces: int = 3) -> dict:
    """Returns a dict with ok / error and, on success, per-frame results and timings."""
    def report(frac, text):
        if progress:
            progress(float(frac), text)

    if model is None:
        return {"ok": False, "error": (meta or {}).get("error") or "Model not loaded."}
    path = Path(path)
    t0 = time.perf_counter()
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return {"ok": False, "error": "Could not open the video (unsupported format or damaged file)."}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps if 1.0 <= fps <= 240.0 else 0.0
        n_frames = _frame_count(cap, path)
        cap.release()
        indices = sample_indices(n_frames, num_frames)
        if not indices:
            return {"ok": False, "error": "The video appears to contain no frames."}

        t_read = t_detect = 0.0
        found = []                                 # (index, crop) for frames with a face
        seen = 0

        def handle(idx, frame):
            nonlocal t_detect, seen
            seen += 1
            t = time.perf_counter()
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            face = extract_face(rgb, margin)
            t_detect += time.perf_counter() - t
            if face.crop is not None:
                found.append((idx, face.crop, face.method))
            report(0.8 * seen / len(indices), f"Finding faces... frame {seen}/{len(indices)}")

        t_loop = time.perf_counter()
        got_any = False
        for idx, frame in _iter_seek(path, indices):
            got_any = True
            handle(idx, frame)
        if not got_any:                            # seeking unsupported -> one sequential pass
            for idx, frame in _iter_sequential(path, indices):
                got_any = True
                handle(idx, frame)
        t_read = time.perf_counter() - t_loop - t_detect
        if not got_any:
            return {"ok": False, "error": "Could not read any frames from the video."}
        if len(found) < min_faces:
            return {"ok": False, "n_sampled": seen, "n_with_face": len(found),
                    "error": f"A face was found in only {len(found)} of {seen} sampled frames - not enough for "
                             f"a reliable verdict. Try a clip where the face is clearly visible."}

        report(0.85, "Scoring faces...")
        t = time.perf_counter()
        probs = predict_batch(model, meta, [c for _, c, _ in found], tta=tta)
        t_score = time.perf_counter() - t

        scored = {idx: (p, crop) for (idx, crop, _), p in zip(found, probs)}
        frames = []
        for idx in indices:
            p, crop = scored.get(idx, (None, None))
            if crop is not None:
                crop = crop.copy()
                crop.thumbnail((256, 256))          # smaller copy for display only
            frames.append(FrameResult(idx, (idx / fps) if fps else None, p, crop))
        report(1.0, "Done")
        return {"ok": True, "error": None, "frames": frames, "n_sampled": seen, "n_with_face": len(found),
                "n_frames": n_frames, "fps": fps, "duration_s": (n_frames / fps) if fps else None,
                "detector": found[0][2],
                "timing": {"read": t_read, "detect": t_detect, "score": t_score,
                           "total": time.perf_counter() - t0}}
    except Exception as e:
        return {"ok": False, "error": f"Video analysis failed: {e}"}
