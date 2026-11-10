"""
Unit + API tests for the /deep_fake_audio endpoint (AudioModeTest model).

The Hugging Face model is stubbed (no weights download, no GPU) and the
ffmpeg decoder is swapped for a pure-Python WAV reader, so the whole suite
runs anywhere. One integration test exercises the real ffmpeg path and
skips gracefully where ffmpeg is not installed.
"""

import io
import wave
from typing import Any, List, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.api.Deep_Fake_Audio as deepfake_audio
from app.api.Deep_Fake_Audio import (
    DeepfakeAudioClassifier,
    ModelUnavailableError,
    UnusableAudioError,
    analyze_audio_bytes,
)
from app.config import settings
from app.detectors.audio_detector import _extract_16k_mono_wav as audio_detector_real_decode
from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Classifier stub (replicates the notebook pipeline output contract)
# ---------------------------------------------------------------------------

class StubAudioClassifier:
    """Returns deterministic HumanVoice/AIVoice scores like the HF pipeline."""

    def __init__(self, ai_scores: Sequence[float]):
        self.ai_scores = list(ai_scores)
        self.batches: List[int] = []

    def classify(self, waveforms: Sequence[Any], batch_size: int = deepfake_audio.DEFAULT_BATCH_SIZE):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self.batches.append(len(waveforms))
        results = []
        for _ in waveforms:
            ai_score = float(self.ai_scores[len(results) % len(self.ai_scores)])
            scores = [
                {"label": "aivoice", "score": ai_score},
                {"label": "humanvoice", "score": 1.0 - ai_score},
            ]
            results.append(sorted(scores, key=lambda item: item["score"], reverse=True))
        return results


def _pcm_wav_bytes(seconds: float = 4.0, sr: int = 8000, freq: float = 220.0) -> bytes:
    """Builds a simple mono 16-bit WAV entirely in Python."""
    total = int(sr * seconds)
    t = np.arange(total, dtype=np.float64) / sr
    pcm = (0.4 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buffer.getvalue()


@pytest.fixture
def audio_stub(monkeypatch):
    """
    Stubs the HF classifier and swaps the ffmpeg decoder for a pure-Python
    WAV reader, so tests run on machines without ffmpeg.
    """
    stub = StubAudioClassifier(ai_scores=[0.93, 0.41, 0.07, 0.88])
    monkeypatch.setattr(deepfake_audio, "get_classifier", lambda: stub)

    def fake_decode(path) -> Any:
        try:
            with wave.open(str(path), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            return None

    monkeypatch.setattr(deepfake_audio, "_extract_16k_mono_wav", fake_decode)
    return stub


# ---------------------------------------------------------------------------
# Unit tests: engine logic
# ---------------------------------------------------------------------------

def test_classify_returns_empty_for_no_waveforms():
    classifier = StubAudioClassifier(ai_scores=[0.5])
    assert classifier.classify([]) == []
    with pytest.raises(ValueError):
        classifier.classify([np.zeros(16000, dtype=np.float32)], batch_size=0)


def test_analyze_audio_bytes_fake_voice(audio_stub):
    result = analyze_audio_bytes(_pcm_wav_bytes(seconds=4.0))
    # 4s @ 8 kHz decodes to 2.0s at 16 kHz -> one default 10s chunk; stub score 0.93
    assert result["total_segments"] == 1
    assert result["prediction"] == "Fake"
    assert result["is_real_voice"] is False
    assert result["mean_ai_probability"] == pytest.approx(0.93)
    assert result["max_ai_probability"] == pytest.approx(0.93)
    assert result["ai_segments"] == 1
    assert result["human_segments"] == 0
    assert result["duration_seconds"] == pytest.approx(2.0)
    assert result["model"] == settings.hf_deepfake_audio_section_model
    assert result["privacy"]["file_deleted"] is True
    assert len(result["privacy"]["sha256_hash"]) == 64


def test_analyze_audio_bytes_real_voice(audio_stub):
    audio_stub.ai_scores = [0.07]
    result = analyze_audio_bytes(_pcm_wav_bytes())
    assert result["prediction"] == "Real"
    assert result["is_real_voice"] is True
    assert result["human_segments"] == result["total_segments"]


def test_analyze_audio_bytes_fifty_percent_boundary(audio_stub):
    # Exactly the rule from the spec: > 0.50 -> fake, <= 0.50 -> real
    audio_stub.ai_scores = [0.5002]
    above = analyze_audio_bytes(_pcm_wav_bytes())
    assert above["prediction"] == "Fake" and above["is_real_voice"] is False

    audio_stub.ai_scores = [0.4999]
    below = analyze_audio_bytes(_pcm_wav_bytes())
    assert below["prediction"] == "Real" and below["is_real_voice"] is True


def test_analyze_audio_bytes_segment_chunking(audio_stub):
    # 4s @ 8kHz -> 2.0s decoded at 16 kHz; 0.5s chunks -> 4 segments
    result = analyze_audio_bytes(_pcm_wav_bytes(seconds=4.0), segment_seconds=0.5)
    assert result["total_segments"] == 4
    assert audio_stub.batches == [4]
    assert result["segments"][0]["start_seconds"] == 0.0
    assert result["segments"][3]["start_seconds"] == pytest.approx(1.5)


def test_split_segments_always_advances_for_subsample_duration():
    waveform = np.arange(3, dtype=np.float32)

    segments = deepfake_audio._split_segments(waveform, segment_seconds=1e-10)

    assert len(segments) == 1
    assert segments[0][1].tolist() == [0.0]


def test_analyze_audio_bytes_max_audio_seconds_cap(audio_stub):
    # 8s of input capped to 1.0s -> only 2 segments at 0.5s chunking
    result = analyze_audio_bytes(
        _pcm_wav_bytes(seconds=8.0), segment_seconds=0.5, max_audio_seconds=1.0
    )
    assert result["total_segments"] == 2
    assert result["duration_seconds"] == pytest.approx(1.0)


def test_analyze_audio_bytes_keeps_at_least_one_sample_when_capped(audio_stub):
    result = analyze_audio_bytes(
        _pcm_wav_bytes(seconds=2.0),
        max_audio_seconds=1.0 / deepfake_audio.SAMPLE_RATE,
    )

    assert result["total_segments"] == 1
    assert result["duration_seconds"] == 0.0
    assert result["segments"][0]["start_seconds"] == 0.0


def test_analyze_audio_bytes_rejects_bad_params(audio_stub):
    wav = _pcm_wav_bytes()
    with pytest.raises(UnusableAudioError):
        analyze_audio_bytes(b"")
    with pytest.raises(UnusableAudioError):
        analyze_audio_bytes(b"definitely-not-audio")  # decoder returns None
    with pytest.raises(ValueError):
        analyze_audio_bytes(wav, segment_seconds=0)
    with pytest.raises(ValueError):
        analyze_audio_bytes(wav, max_audio_seconds=0)
    with pytest.raises(ValueError):
        analyze_audio_bytes(wav, segment_seconds=0.00001)
    with pytest.raises(ValueError):
        analyze_audio_bytes(wav, max_audio_seconds=float("inf"))


def test_analyze_audio_bytes_temp_file_deleted(audio_stub, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    analyze_audio_bytes(_pcm_wav_bytes())
    leftovers = [
        p for p in tmp_path.iterdir() if p.name.startswith("deepfake_audio_")
    ]
    assert leftovers == []


def test_real_ffmpeg_decode_integration(audio_stub):
    """Uses the real ffmpeg decoder; skipped automatically if ffmpeg is absent."""
    wav = _pcm_wav_bytes(seconds=1.5)
    with deepfake_audio._temp_audio_file(wav) as tmp:
        # Target the real decoder directly — audio_stub has monkeypatched the
        # module attribute with the pure-Python reader.
        waveform = audio_detector_real_decode(tmp)
    if waveform is None:
        pytest.skip("ffmpeg is not installed in this environment")
    assert len(waveform) == pytest.approx(1.5 * deepfake_audio.SAMPLE_RATE, rel=0.02)


def test_classifier_raises_when_model_unavailable(monkeypatch):
    def broken_offline_guard():
        raise RuntimeError("no huggingface hub")

    monkeypatch.setattr(deepfake_audio.registry, "_local_only_flag", broken_offline_guard)
    classifier = DeepfakeAudioClassifier()
    with pytest.raises(ModelUnavailableError):
        classifier.classify([np.zeros(16000, dtype=np.float32)])


# ---------------------------------------------------------------------------
# API tests: POST /deep_fake_audio
# ---------------------------------------------------------------------------

def test_api_deep_fake_audio_ok(audio_stub):
    res = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "Fake"
    assert body["is_real_voice"] is False
    assert body["privacy"]["zero_retention"] is True
    assert len(body["segments"]) == body["total_segments"]


def test_api_deep_fake_audio_rejects_empty_and_garbage(audio_stub):
    empty = client.post("/deep_fake_audio", files={"file": ("empty.wav", b"", "audio/wav")})
    assert empty.status_code == 400

    garbage = client.post("/deep_fake_audio", files={"file": ("bad.wav", b"garbage-bytes", "audio/wav")})
    assert garbage.status_code == 415


def test_api_deep_fake_audio_bad_params(audio_stub):
    bad_segment = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
        data={"segment_seconds": "0"},
    )
    assert bad_segment.status_code == 422

    bad_max = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
        data={"max_audio_seconds": "0"},
    )
    assert bad_max.status_code == 422

    non_finite = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
        data={"segment_seconds": "nan"},
    )
    assert non_finite.status_code == 422

    too_small = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
        data={"segment_seconds": "0.00001"},
    )
    assert too_small.status_code == 422


def test_api_deep_fake_audio_model_unavailable_returns_503(monkeypatch):
    def broken_classifier():
        raise ModelUnavailableError("offline")

    monkeypatch.setattr(deepfake_audio, "get_classifier", broken_classifier)
    res = client.post(
        "/deep_fake_audio", files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")}
    )
    assert res.status_code == 503


def test_api_deep_fake_audio_inference_runtime_error_is_logged_and_returns_500(
    monkeypatch, caplog
):
    class BrokenInferenceClassifier:
        def classify(self, waveforms, batch_size=deepfake_audio.DEFAULT_BATCH_SIZE):
            raise RuntimeError("invalid model output")

    monkeypatch.setattr(
        deepfake_audio, "get_classifier", lambda: BrokenInferenceClassifier()
    )
    res = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
    )

    assert res.status_code == 500
    assert "model is unavailable" not in res.json()["detail"]
    assert "invalid model output" in caplog.text


def test_api_deep_fake_audio_requires_api_key(monkeypatch, audio_stub):
    monkeypatch.setattr(settings, "api_key", "super-secret-hackathon-key")
    unauth = client.post(
        "/deep_fake_audio", files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")}
    )
    assert unauth.status_code == 401

    auth_ok = client.post(
        "/deep_fake_audio",
        files={"file": ("voice.wav", _pcm_wav_bytes(), "audio/wav")},
        headers={"X-API-Key": "super-secret-hackathon-key"},
    )
    assert auth_ok.status_code == 200
