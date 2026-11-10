"""
Deepfake IMAGE section (MLTest.ipynb model).

Route: POST /deepfake_img

Classifies a single uploaded image as Fake or Real using the shared deepfake
engine in Deep_Fake_model.py (`dima806/deepfake_vs_real_image_detection`).

Runs the model side-by-side with the video section in Deep_Fake_Video.py —
the image and video sections are separate routes for separate clients, but
share one lazily-loaded model so weights are never loaded twice per process.

Privacy: uploads are hashed in memory, classified, and discarded
(zero-retention, matching the rest of the KLASSIFY backend).
"""

import hashlib
import io
import time
from typing import Any, Dict

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.api import Deep_Fake_model as model_engine
from app.api.Deep_Fake_model import ImageTooLargeError, UnusableMediaError
from app.api.routes import _read_upload_bounded
from app.config import settings
from app.schemas import DeepfakeImageResponse

router = APIRouter(prefix="/deepfake_img", tags=["deepfake_img"])

MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024


def _load_image(data: bytes) -> Image.Image:
    if not data:
        raise UnusableMediaError("Uploaded image is empty.")
    try:
        image = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            f"Image exceeds the {settings.max_image_pixels} pixel limit."
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise UnusableMediaError("Uploaded file is not a decodable image.") from exc
    if image.width * image.height > settings.max_image_pixels:
        raise ImageTooLargeError(
            f"Image exceeds the {settings.max_image_pixels} pixel limit."
        )
    try:
        image.load()
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            f"Image exceeds the {settings.max_image_pixels} pixel limit."
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise UnusableMediaError("Uploaded file is not a decodable image.") from exc
    return image.convert("RGB")


def analyze_image_bytes(image_bytes: bytes) -> Dict[str, Any]:
    """Classify one uploaded image and return an API-ready result dict."""
    started = time.perf_counter()
    digest = hashlib.sha256(image_bytes).hexdigest()
    image = _load_image(image_bytes)

    scores_list = model_engine.get_classifier().classify([image])
    scores = scores_list[0]
    best = model_engine._best(scores)
    fake_probability = model_engine._fake_probability(scores)

    return {
        "prediction": best["label"].capitalize(),
        "confidence": best["score"],
        "fake_probability": fake_probability,
        "verdict": model_engine._verdict_from_probability(fake_probability),
        "model": model_engine.MODEL_ID,
        "compute_device": model_engine.registry.device,
        "processing_time_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "privacy": model_engine._privacy_attestation(digest),
    }


@router.post("", response_model=DeepfakeImageResponse)
async def deepfake_image_endpoint(file: UploadFile = File(...)):
    data = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    try:
        return await run_in_threadpool(analyze_image_bytes, data)
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except UnusableMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Deepfake model is unavailable; download model weights and retry (see scripts/download_models.py).",
        )
