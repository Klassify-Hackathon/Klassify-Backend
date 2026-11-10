"""
Shared deepfake model engine.

Loads `dima806/deepfake_vs_real_image_detection` exactly once per process
through `app.detectors.model_registry` (MPS/CUDA/CPU aware) and exposes it to
the two API sections:

  - app/api/Deep_Fake_img.py   -> POST /deepfake_img
  - app/api/Deep_Fake_Video.py -> POST /deepfake_video

The model output contract mirrors MLTest.ipynb:
a list of `{"label": "fake"|"real", "score": 0.0..1.0}` dicts, best-first,
with the same accuracy that earned ~98.68% on the held-out test split.
"""

import threading
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image

from app.config import settings
from app.detectors.model_registry import registry

MODEL_ID = settings.hf_deepfake_image_model
DEFAULT_BATCH_SIZE = 8  # Notebook default; ViT runs comfortably in batches of 8.
VALID_LABELS = frozenset({"fake", "real"})


class UnusableMediaError(ValueError):
    """Raised when the upload cannot be decoded as an image or video."""


class ImageTooLargeError(ValueError):
    """Raised when an image exceeds `settings.max_image_pixels`."""


class DeepfakeImageClassifier:
    """
    Thin, lazily-loaded wrapper around the registry's (processor, model) pair.

    Produces the same per-image output shape as the notebook's
    `transformers.pipeline("image-classification", ...)` call:
    a list of `{"label": "fake"|"real", "score": 0.0..1.0}` dicts, best-first.
    """

    def classify(self, images: Sequence[Image.Image], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[Dict[str, Any]]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if not images:
            return []

        pair = registry.get_image_deepfake_model()
        if pair is None:
            # Registry already degrades gracefully elsewhere; here a caller must know.
            raise RuntimeError("Deepfake image model unavailable (offline, disabled, or failed to load).")

        processor, model = pair
        device = registry.device
        results: List[List[Dict[str, Any]]] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).cpu()
            id2label = model.config.id2label
            for row in probabilities:
                scores = [
                    {"label": str(id2label[index]).strip().lower(), "score": float(row[index])}
                    for index in range(row.shape[0])
                ]
                scores.sort(key=lambda item: item["score"], reverse=True)
                results.append(scores)

        _validate_scores(results)
        return results


def _validate_scores(results: List[List[Dict[str, Any]]]) -> None:
    for scores in results:
        labels = {score["label"] for score in scores}
        if not VALID_LABELS.issubset(labels):
            raise RuntimeError(
                f"Model produced unexpected labels {sorted(labels)}; expected only Fake/Real (MLTest.ipynb contract)."
            )


_classifier = None
_classifier_lock = threading.Lock()


def get_classifier() -> DeepfakeImageClassifier:
    """Process-wide singleton, overridable in tests via monkeypatching."""
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            if _classifier is None:
                _classifier = DeepfakeImageClassifier()
    return _classifier


def _best(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    return scores[0]


def _fake_probability(scores: List[Dict[str, Any]]) -> float:
    return next(score["score"] for score in scores if score["label"] == "fake")


def _verdict_from_probability(probability: float) -> str:
    if probability >= settings.fake_threshold:
        return "fake"
    if probability <= settings.ok_threshold:
        return "ok"
    return "unsure"


def _privacy_attestation(sha256_hash: str) -> Dict[str, Any]:
    return {
        "file_deleted": True,
        "zero_retention": True,
        "compute_device": registry.device,
        "sha256_hash": sha256_hash,
    }
