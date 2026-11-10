"""
Deepfake AUDIO section (AudioModeTest.ipynb model).

Route: POST /deep_fake_audio (registered in app/api/routes.py).

Classifies an uploaded voice note as real (HumanVoice) vs AI/clone (AIVoice)
using `Hemgg/Deepfake-audio-detection`, loaded lazily exactly once per
process on the global registry device (MPS/CUDA/CPU).

Runs side-by-side with the image section (Deep_Fake_img.py) and video section
(Deep_Fake_Video.py) — one section per modality, no shared state.

Pipeline (mirrors how /deepfake_video splits video into frame chunks):
  1. Stage upload bytes to a temp file, deleted in a `finally` block
     (zero-retention); the bytes are SHA-256 hashed for the response.
  2. Decode any container (wav/mp3/m4a/flac/ogg) to 16 kHz mono PCM with the
     same ffmpeg helper used by the main /analyze audio pipeline.
  3. Split into fixed-time chunks (`segment_seconds`, default 10s), capped at
     `max_audio_seconds` (default 60s).
  4. Classify each chunk in batches and aggregate: the simple yes/no rule the
     API returns is `is_real_voice` — mean AI probability <= 0.50 -> real,
     otherwise fake.

Privacy: uploads are never written outside the process temp store and the
staged file is always deleted, matching the rest of the KLASSIFY backend.
"""

import hashlib
import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from app.config import settings
from app.detectors.audio_detector import SAMPLE_RATE, _extract_16k_mono_wav
from app.detectors.model_registry import registry

MODEL_ID = settings.hf_deepfake_audio_section_model

AI_LABEL = "aivoice"
HUMAN_LABEL = "humanvoice"
VALID_LABELS = frozenset({AI_LABEL, HUMAN_LABEL})
LABEL_TITLES = {AI_LABEL: "AIVoice", HUMAN_LABEL: "HumanVoice"}
DEFAULT_BATCH_SIZE = 8
DEFAULT_SEGMENT_SECONDS = 10.0
DEFAULT_MAX_AUDIO_SECONDS = 60.0


class UnusableAudioError(ValueError):
    """Raised when the upload cannot be decoded as audio, or is too short."""


class ModelUnavailableError(RuntimeError):
    """Raised when the audio classifier cannot be loaded for inference."""


def validate_audio_parameters(segment_seconds: float, max_audio_seconds: float) -> None:
    minimum_seconds = 1.0 / SAMPLE_RATE
    if not math.isfinite(segment_seconds) or segment_seconds < minimum_seconds:
        raise ValueError(f"segment_seconds must be finite and at least {minimum_seconds} seconds.")
    if not math.isfinite(max_audio_seconds) or max_audio_seconds < minimum_seconds:
        raise ValueError(f"max_audio_seconds must be finite and at least {minimum_seconds} seconds.")


class DeepfakeAudioClassifier:
    """
    Lazily-loaded classifier for `Hemgg/Deepfake-audio-detection`.

    Produces the same per-clip output shape as the notebook's
    `transformers.pipeline("audio-classification", ...)` call:
    a list of `{"label": "aivoice"|"humanvoice", "score": 0.0..1.0}` dicts,
    best-first.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pair = None
        self._failed = False

    def _load(self) -> Tuple[Any, Any]:
        if self._pair is not None:
            return self._pair
        if self._failed:
            raise ModelUnavailableError(
                "Deepfake audio model is unavailable (offline, disabled, or failed to load)."
            )
        with self._lock:
            if self._pair is not None:
                return self._pair
            try:
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

                model_id = settings.hf_deepfake_audio_section_model
                local_only = registry._local_only_flag()  # same offline guard as the registry
                extractor = AutoFeatureExtractor.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model = AutoModelForAudioClassification.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model.to(registry.device)
                model.eval()
                self._pair = (extractor, model)
                return self._pair
            except Exception as exc:
                self._failed = True
                raise ModelUnavailableError(
                    "Deepfake audio model is unavailable (offline, disabled, or failed to load)."
                ) from exc

    def classify(
        self, waveforms: Sequence[np.ndarray], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> List[List[Dict[str, Any]]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if not waveforms:
            return []

        extractor, model = self._load()
        device = registry.device
        results: List[List[Dict[str, Any]]] = []
        for start in range(0, len(waveforms), batch_size):
            batch = list(waveforms[start : start + batch_size])
            inputs = extractor(batch, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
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

        for scores in results:
            labels = {score["label"] for score in scores}
            if not VALID_LABELS.issubset(labels):
                raise RuntimeError(
                    f"Model produced unexpected labels {sorted(labels)}; "
                    f"expected only HumanVoice/AIVoice (AudioModeTest.ipynb contract)."
                )
        return results


_classifier: Optional[DeepfakeAudioClassifier] = None
_classifier_lock = threading.Lock()


def get_classifier() -> DeepfakeAudioClassifier:
    """Process-wide singleton, overridable in tests via monkeypatching."""
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            if _classifier is None:
                _classifier = DeepfakeAudioClassifier()
    return _classifier


def _ai_probability(scores: List[Dict[str, Any]]) -> float:
    return next(score["score"] for score in scores if score["label"] == AI_LABEL)


def _split_segments(
    waveform: np.ndarray, segment_seconds: float
) -> List[Tuple[float, np.ndarray]]:
    """
    Fixed-time chunk splitter (the audio counterpart of the video frame
    sampling): every `segment_seconds`, skipping a negligible trailing sliver
    (< 0.5s). Always returns at least the first chunk. Honors
    `segment_seconds` exactly — no silent minimum.
    """
    if segment_seconds >= len(waveform) / float(SAMPLE_RATE):
        return [(0.0, waveform)]
    segment_length = max(1, int(segment_seconds * SAMPLE_RATE))
    segments: List[Tuple[float, np.ndarray]] = []
    start = 0
    while start < len(waveform):
        end = min(start + segment_length, len(waveform))
        if end - start < SAMPLE_RATE // 2 and start > 0:
            break  # ignore a tiny trailing sliver
        segments.append((start / float(SAMPLE_RATE), waveform[start:end]))
        start = end
    if not segments:
        segments.append((0.0, waveform[:segment_length]))
    return segments


@contextmanager
def _temp_audio_file(audio_bytes: bytes) -> Generator[Path, None, None]:
    """Splits the uploader's bytes to disk temporarily; deleted in finally."""
    settings.temp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_path = settings.temp_dir / f"deepfake_audio_{uuid.uuid4().hex}.bin"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(audio_bytes)
        os.chmod(temp_path, 0o600)
        yield temp_path
    finally:
        try:
            temp_path.unlink()
        except OSError:
            pass


def _privacy_attestation(sha256_hash: str) -> Dict[str, Any]:
    return {
        "file_deleted": True,
        "zero_retention": True,
        "compute_device": registry.device,
        "sha256_hash": sha256_hash,
    }


def analyze_audio_bytes(
    audio_bytes: bytes,
    segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
) -> Dict[str, Any]:
    """
    Decode the uploaded audio, split into fixed-time chunks, classify every
    chunk with the deepfake model, and aggregate into a single yes/no verdict:
    mean AI probability <= 0.50 -> real voice, otherwise fake.
    """
    started = time.perf_counter()
    if not audio_bytes:
        raise UnusableAudioError("Uploaded audio is empty.")
    validate_audio_parameters(segment_seconds, max_audio_seconds)

    digest = hashlib.sha256(audio_bytes).hexdigest()

    with _temp_audio_file(audio_bytes) as temp_path:
        waveform = _extract_16k_mono_wav(temp_path)
    if waveform is None:
        raise UnusableAudioError("Audio is too short or could not be decoded; it may be corrupt or unsupported.")

    if max_audio_seconds < len(waveform) / float(SAMPLE_RATE):
        sample_count = max(1, int(max_audio_seconds * SAMPLE_RATE))
        waveform = waveform[:sample_count]
    duration_seconds = round(len(waveform) / float(SAMPLE_RATE), 2)

    chunks = _split_segments(waveform, segment_seconds)
    chunk_waveforms = [chunk for _, chunk in chunks]
    predictions = get_classifier().classify(chunk_waveforms, batch_size=DEFAULT_BATCH_SIZE)

    segments: List[Dict[str, Any]] = []
    ai_probabilities: List[float] = []
    ai_segments = 0
    human_segments = 0
    for (start_seconds, _), scores in zip(chunks, predictions):
        best = scores[0]
        ai_probability = _ai_probability(scores)
        ai_probabilities.append(ai_probability)
        if best["label"] == AI_LABEL:
            ai_segments += 1
        else:
            human_segments += 1
        segments.append(
            {
                "segment_index": len(segments),
                "start_seconds": round(start_seconds, 2),
                "prediction": LABEL_TITLES[best["label"]],
                "ai_probability": round(ai_probability, 4),
                "confidence": best["score"],
            }
        )

    total_segments = len(segments)
    mean_ai = float(sum(ai_probabilities) / total_segments)
    max_ai = float(max(ai_probabilities))
    # The simple yes/no rule: above ~50% AI -> fake; otherwise real voice.
    is_real_voice = mean_ai <= 0.5

    return {
        "prediction": "Real" if is_real_voice else "Fake",
        "is_real_voice": is_real_voice,
        "mean_ai_probability": round(mean_ai, 4),
        "max_ai_probability": round(max_ai, 4),
        "ai_segments": ai_segments,
        "human_segments": human_segments,
        "total_segments": total_segments,
        "duration_seconds": duration_seconds,
        "segment_seconds": segment_seconds,
        "segments": segments,
        "model": MODEL_ID,
        "compute_device": registry.device,
        "processing_time_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "privacy": _privacy_attestation(digest),
    }
