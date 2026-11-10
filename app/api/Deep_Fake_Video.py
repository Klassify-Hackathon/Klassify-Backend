"""
Deepfake VIDEO section (MLTest.ipynb model).

Route: POST /deepfake_video

Splits the uploaded video into sampled frame "chunks" (one frame every
`sample_interval_seconds`, default 1s — never every frame), classifies each
chunk with the shared deepfake engine in Deep_Fake_model.py, and aggregates
the per-frame probabilities into a single video verdict.

Runs the model side-by-side with the image section in Deep_Fake_img.py —
separate routes for separate clients, one lazily-loaded model.

Privacy: uploads are hashed in memory and the temp decode file is always
deleted inside a `finally` block (zero-retention).
"""

import hashlib
import math
import os
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from starlette.concurrency import run_in_threadpool

from app.api import Deep_Fake_model as model_engine
from app.api.Deep_Fake_model import UnusableMediaError
from app.api.routes import _read_upload_bounded
from app.config import settings
from app.schemas import DeepfakeVideoResponse

router = APIRouter(prefix="/deepfake_video", tags=["deepfake_video"])

DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.0
MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024


@contextmanager
def _temp_video_file(video_bytes: bytes) -> Iterator[Path]:
    """
    Stage uploaded video bytes in the process temp dir so OpenCV can decode
    them, and guarantee deletion (zero-retention) even on exceptions.
    """
    settings.temp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_path = settings.temp_dir / f"deepfake_video_{uuid.uuid4().hex}.bin"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(video_bytes)
        os.chmod(temp_path, 0o600)
        yield temp_path
    finally:
        try:
            temp_path.unlink()
        except OSError:
            pass


def _decode_sampled_frames(
    video_path: Path,
    sample_interval_seconds: float,
    max_frames: Optional[int],
) -> Tuple[float, List[Tuple[int, float, Image.Image]]]:
    """
    Notebook-equivalent frame "chunk" splitter: one sample every
    `sample_interval_seconds` (stride derived from the video FPS).

    Returns (fps, [(frame_index, timestamp_seconds, RGB PIL image), ...]).
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnusableMediaError("Could not decode the uploaded video; the container may be corrupt or unsupported.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise UnusableMediaError(f"Invalid video frame rate ({fps}); the file may be corrupt.")

        stride = max(1, round(fps * sample_interval_seconds))
        frame_limit = settings.max_video_frames
        if max_frames is not None:
            frame_limit = min(frame_limit, max_frames)
        sampled: List[Tuple[int, float, Image.Image]] = []
        frame_index = 0
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break
            if frame_index % stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                sampled.append((frame_index, frame_index / fps, Image.fromarray(frame_rgb).convert("RGB")))
                if len(sampled) >= frame_limit:
                    break
            frame_index += 1
        if not sampled:
            raise UnusableMediaError("Could not sample any video frames for analysis.")
        return fps, sampled
    finally:
        capture.release()


def analyze_video_bytes(
    video_bytes: bytes,
    sample_interval_seconds: float = 1.0,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Split the video into sampled frame chunks, classify each chunk with the
    deepfake model, and aggregate into a video-level verdict.
    """
    started = time.perf_counter()
    if not video_bytes:
        raise UnusableMediaError("Uploaded video is empty.")
    if sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be greater than zero.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be greater than zero when provided.")

    digest = hashlib.sha256(video_bytes).hexdigest()

    with _temp_video_file(video_bytes) as temp_path:
        fps, sampled = _decode_sampled_frames(temp_path, sample_interval_seconds, max_frames)
        images = [image for _, _, image in sampled]
        predictions = model_engine.get_classifier().classify(images, batch_size=model_engine.DEFAULT_BATCH_SIZE)

    frames: List[Dict[str, Any]] = []
    fake_probabilities: List[float] = []
    counts: Counter = Counter()
    for (frame_index, timestamp_seconds, _), scores in zip(sampled, predictions):
        best = model_engine._best(scores)
        label = best["label"].capitalize()
        fake_probability = model_engine._fake_probability(scores)
        counts[best["label"]] += 1
        fake_probabilities.append(fake_probability)
        frames.append(
            {
                "frame_index": frame_index,
                "timestamp_seconds": round(timestamp_seconds, 3),
                "prediction": label,
                "confidence": best["score"],
                "fake_probability": fake_probability,
            }
        )

    total = len(frames)
    mean_fake = sum(fake_probabilities) / total
    max_fake = max(fake_probabilities)
    prediction = "Fake" if mean_fake >= 0.5 else "Real"

    return {
        "prediction": prediction,
        "verdict": model_engine._verdict_from_probability(mean_fake),
        "mean_fake_probability": round(mean_fake, 4),
        "max_fake_probability": round(max_fake, 4),
        "fake_frames": counts["fake"],
        "real_frames": counts["real"],
        "total_frames": total,
        "video_fps": round(fps, 3),
        "sample_interval_seconds": sample_interval_seconds,
        "frames": frames,
        "model": model_engine.MODEL_ID,
        "compute_device": model_engine.registry.device,
        "processing_time_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "privacy": model_engine._privacy_attestation(digest),
    }


@router.post("", response_model=DeepfakeVideoResponse)
async def deepfake_video_endpoint(
    file: UploadFile = File(...),
    sample_interval_seconds: float = Form(default=DEFAULT_SAMPLE_INTERVAL_SECONDS),
    max_frames: Optional[int] = Form(default=None),
):
    if not math.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise HTTPException(status_code=422, detail="sample_interval_seconds must be greater than zero.")
    if max_frames is not None and max_frames <= 0:
        raise HTTPException(status_code=422, detail="max_frames must be greater than zero when provided.")

    data = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    try:
        return await run_in_threadpool(
            analyze_video_bytes,
            video_bytes=data,
            sample_interval_seconds=sample_interval_seconds,
            max_frames=max_frames,
        )
    except UnusableMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Deepfake model is unavailable; download model weights and retry (see scripts/download_models.py).",
        )
