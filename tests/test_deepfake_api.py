"""
Unit + API tests for the MLTest.ipynb deepfake model endpoints.

The Hugging Face model itself is stubbed (tests never download weights or
touch the GPU); the real inference path is covered by the notebook's own
98.68% evaluation run on the held-out test split.
"""

import io
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.api.Deep_Fake_img as image_api
import app.api.Deep_Fake_model as model_engine
from app.api.Deep_Fake_model import ImageTooLargeError, UnusableMediaError
from app.api.Deep_Fake_img import analyze_image_bytes
from app.api.Deep_Fake_Video import analyze_video_bytes
from app.config import settings
from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Classifier stub (replicates the notebook pipeline output contract)
# ---------------------------------------------------------------------------

class StubClassifier:
    """Returns deterministic Fake/Real scores like the HF pipeline."""

    def __init__(self, fake_scores: Sequence[float]):
        self.fake_scores = list(fake_scores)
        self.batches: List[int] = []
        self.batch_size_used: List[int] = []

    def classify(self, images, batch_size=model_engine.DEFAULT_BATCH_SIZE):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self.batches.append(len(images))
        self.batch_size_used.append(batch_size)
        results = []
        for offset, _ in enumerate(images):
            fake_score = float(self.fake_scores[(len(results)) % len(self.fake_scores)])
            scores = [{"label": "fake", "score": fake_score}, {"label": "real", "score": 1.0 - fake_score}]
            results.append(sorted(scores, key=lambda item: item["score"], reverse=True))
        return results


@pytest.fixture
def stub_classifier(monkeypatch):
    stub = StubClassifier(fake_scores=[0.93, 0.41, 0.07, 0.88])
    monkeypatch.setattr(model_engine, "get_classifier", lambda: stub)
    return stub


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _jpeg_bytes(color=(120, 130, 140), size=(32, 32), fmt="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def _png_bytes(color=(10, 200, 30), size=(48, 48)) -> bytes:
    return _jpeg_bytes(color=color, size=size, fmt="PNG")


def _build_test_mp4(tmp_path: Path, frames: int = 16, fps: float = 8.0, size=(64, 48)):
    """Builds a tiny deterministic MP4 with OpenCV, mirroring samples.py style."""
    out_path = tmp_path / "test_video.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v codec unavailable in this environment")
    for index in range(frames):
        value = (index * 16) % 256
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:, :] = (value % 256, 100, (200 - value) % 256)
        writer.write(frame)
    writer.release()

    check = cv2.VideoCapture(str(out_path))
    readable, _ = check.read()
    check.release()
    if not readable:
        pytest.skip("Could not encode a readable mp4 in this environment")
    return out_path


# ---------------------------------------------------------------------------
# Unit tests: detector logic
# ---------------------------------------------------------------------------

def test_classify_returns_empty_for_no_images():
    classifier = StubClassifier(fake_scores=[0.5])
    assert classifier.classify([]) == []
    with pytest.raises(ValueError):
        classifier.classify([Image.new("RGB", (8, 8))], batch_size=0)


def test_analyze_image_bytes_returns_prediction(stub_classifier):
    result = analyze_image_bytes(_jpeg_bytes())
    # First stub score (0.93) wins the best label -> Fake
    assert result["prediction"] == "Fake"
    assert result["confidence"] == pytest.approx(0.93)
    assert result["fake_probability"] == pytest.approx(0.93)
    assert result["verdict"] == "fake"
    assert result["model"] == settings.hf_deepfake_image_model
    assert result["privacy"]["file_deleted"] is True
    assert len(result["privacy"]["sha256_hash"]) == 64


def test_analyze_image_bytes_rejects_garbage(stub_classifier):
    with pytest.raises(UnusableMediaError):
        analyze_image_bytes(b"this-is-not-an-image-at-all")
    with pytest.raises(UnusableMediaError):
        analyze_image_bytes(b"")


def test_analyze_image_bytes_rejects_oversized_image(monkeypatch, stub_classifier):
    monkeypatch.setattr(settings, "max_image_pixels", 4)
    with pytest.raises(ImageTooLargeError):
        analyze_image_bytes(_jpeg_bytes(size=(10, 10)))


def test_load_image_checks_dimensions_before_decoding(monkeypatch):
    class ImageStub:
        width = 10
        height = 10

        def load(self):
            pytest.fail("oversized image should be rejected before decoding")

    monkeypatch.setattr(settings, "max_image_pixels", 4)
    monkeypatch.setattr(image_api.Image, "open", lambda _: ImageStub())

    with pytest.raises(ImageTooLargeError, match="4 pixel limit"):
        image_api._load_image(b"image-bytes")


def test_load_image_maps_decompression_bomb_to_too_large(monkeypatch):
    monkeypatch.setattr(
        image_api.Image,
        "open",
        lambda _: (_ for _ in ()).throw(Image.DecompressionBombError("too large")),
    )

    with pytest.raises(ImageTooLargeError, match="pixel limit"):
        image_api._load_image(b"image-bytes")


def test_verdict_threshold_mapping(monkeypatch, stub_classifier):
    # mean fake 0.41 -> between ok (0.25) and fake (0.75) thresholds -> unsure
    monkeypatch.setattr(stub_classifier, "fake_scores", [0.41])
    result = analyze_image_bytes(_jpeg_bytes())
    assert result["fake_probability"] == pytest.approx(0.41)
    assert result["verdict"] == "unsure"
    # low score -> ok
    monkeypatch.setattr(stub_classifier, "fake_scores", [0.10])
    assert analyze_image_bytes(_jpeg_bytes())["verdict"] == "ok"


def test_analyze_video_bytes_samples_frames_and_aggregates(stub_classifier, tmp_path):
    # 16 frames at 8 fps = 2.0s; 1fps sampling -> 2 samples
    video_path = _build_test_mp4(tmp_path, frames=16, fps=8.0)
    result = analyze_video_bytes(video_path.read_bytes(), sample_interval_seconds=1.0)

    assert stub_classifier.batches == [2]
    assert result["total_frames"] == 2
    assert result["sample_interval_seconds"] == 1.0
    assert result["video_fps"] == pytest.approx(8.0)

    mean_fake = sum(f["fake_probability"] for f in result["frames"]) / 2  # stub: 0.93, 0.41
    assert result["mean_fake_probability"] == pytest.approx(round(mean_fake, 4))
    assert result["max_fake_probability"] == pytest.approx(0.93)
    assert result["prediction"] == "Fake"
    # mean of stub scores 0.93 and 0.41 = 0.67 -> between ok (0.25) and fake (0.75) thresholds
    assert result["verdict"] == "unsure"
    assert len(result["frames"]) == 2
    assert result["frames"][0]["frame_index"] == 0
    assert result["frames"][1]["timestamp_seconds"] == pytest.approx(1.0, abs=0.1)
    assert result["privacy"]["file_deleted"] is True


def test_analyze_video_bytes_max_frames_cap(stub_classifier, tmp_path):
    video_path = _build_test_mp4(tmp_path, frames=16, fps=8.0)
    result = analyze_video_bytes(video_path.read_bytes(), sample_interval_seconds=1.0, max_frames=1)
    # max_frames caps the sample list at 1 -> only 1 frame is classified
    assert result["total_frames"] == 1
    assert stub_classifier.batches == [1]


def test_analyze_video_bytes_enforces_server_frame_cap(stub_classifier, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_video_frames", 2)
    video_path = _build_test_mp4(tmp_path, frames=16, fps=8.0)

    result = analyze_video_bytes(video_path.read_bytes(), sample_interval_seconds=0.1)

    assert result["total_frames"] == 2
    assert stub_classifier.batches == [2]


def test_analyze_video_bytes_real_video(stub_classifier, tmp_path):
    video_path = _build_test_mp4(tmp_path)
    # Force clearly-real scores across every sampled frame
    stub_classifier.fake_scores = [0.07]
    result = analyze_video_bytes(video_path.read_bytes(), sample_interval_seconds=0.5)
    assert result["prediction"] == "Real"
    assert result["verdict"] == "ok"
    assert result["fake_frames"] == 0
    assert result["real_frames"] == result["total_frames"]


def test_analyze_video_bytes_rejects_garbage_and_bad_params(stub_classifier):
    with pytest.raises(UnusableMediaError):
        analyze_video_bytes(b"definitely-not-a-video-container")
    with pytest.raises(ValueError):
        analyze_video_bytes(_jpeg_bytes(), sample_interval_seconds=0)
    with pytest.raises(ValueError):
        analyze_video_bytes(_jpeg_bytes(), max_frames=0)


def test_analyze_video_bytes_temp_file_deleted(stub_classifier, tmp_path):
    video_path = _build_test_mp4(tmp_path)
    analyze_video_bytes(video_path.read_bytes())
    leftovers = [p for p in settings.temp_dir.iterdir() if p.name.startswith("deepfake_video_")]
    assert leftovers == []


def test_classifier_raises_when_model_unavailable(monkeypatch):
    monkeypatch.setattr(model_engine.registry, "get_image_deepfake_model", lambda: None)
    classifier = model_engine.DeepfakeImageClassifier()
    with pytest.raises(RuntimeError):
        classifier.classify([Image.new("RGB", (8, 8))])


# ---------------------------------------------------------------------------
# API tests: /deepfake_img and /deepfake_video
# ---------------------------------------------------------------------------

def test_api_deepfake_image_ok(stub_classifier):
    res = client.post(
        "/deepfake_img",
        files={"file": ("photo.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "Fake"
    assert body["verdict"] == "fake"
    assert body["privacy"]["zero_retention"] is True


def test_deepfake_routes_publish_response_schemas():
    schemas = app.openapi()["components"]["schemas"]
    assert app.openapi()["paths"]["/deepfake_img"]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/DeepfakeImageResponse")
    assert app.openapi()["paths"]["/deepfake_video"]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/DeepfakeVideoResponse")
    assert "DeepfakeImageResponse" in schemas
    assert "DeepfakeVideoResponse" in schemas


def test_api_deepfake_image_rejects_empty_and_garbage(stub_classifier):
    empty = client.post("/deepfake_img", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400

    garbage = client.post("/deepfake_img", files={"file": ("fake.jpg", b"garbage-bytes", "image/jpeg")})
    assert garbage.status_code == 415


def test_api_deepfake_video_ok(stub_classifier, tmp_path):
    video_path = _build_test_mp4(tmp_path)
    res = client.post(
        "/deepfake_video",
        files={"file": ("clip.mp4", video_path.read_bytes(), "video/mp4")},
        data={"sample_interval_seconds": "1.0"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_frames"] >= 1
    assert body["prediction"] in ("Fake", "Real")
    assert body["privacy"]["file_deleted"] is True
    assert len(body["frames"]) == body["total_frames"]


def test_api_deepfake_video_bad_size_params(stub_classifier, tmp_path):
    video_path = _build_test_mp4(tmp_path)
    bad_interval = client.post(
        "/deepfake_video",
        files={"file": ("clip.mp4", video_path.read_bytes(), "video/mp4")},
        data={"sample_interval_seconds": "0"},
    )
    assert bad_interval.status_code == 422

    non_finite_interval = client.post(
        "/deepfake_video",
        files={"file": ("clip.mp4", video_path.read_bytes(), "video/mp4")},
        data={"sample_interval_seconds": "nan"},
    )
    assert non_finite_interval.status_code == 422

    bad_max = client.post(
        "/deepfake_video",
        files={"file": ("clip.mp4", video_path.read_bytes(), "video/mp4")},
        data={"max_frames": "0"},
    )
    assert bad_max.status_code == 422


def test_api_deepfake_video_clamps_max_frames_to_server_cap(stub_classifier, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_video_frames", 2)
    video_path = _build_test_mp4(tmp_path, frames=16, fps=8.0)
    res = client.post(
        "/deepfake_video",
        files={"file": ("clip.mp4", video_path.read_bytes(), "video/mp4")},
        data={"sample_interval_seconds": "0.1", "max_frames": "100"},
    )

    assert res.status_code == 200
    assert res.json()["total_frames"] == 2
    assert stub_classifier.batches == [2]


def test_api_deepfake_model_unavailable_returns_503(monkeypatch):
    def broken_classifier():
        raise RuntimeError("offline")

    monkeypatch.setattr(model_engine, "get_classifier", broken_classifier)
    res = client.post("/deepfake_img", files={"file": ("photo.jpg", _jpeg_bytes(), "image/jpeg")})
    assert res.status_code == 503


def test_api_deepfake_requires_api_key(monkeypatch, stub_classifier):
    monkeypatch.setattr(settings, "api_key", "super-secret-hackathon-key")
    unauth = client.post(
        "/deepfake_img",
        files={"file": ("photo.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert unauth.status_code == 401

    auth_ok = client.post(
        "/deepfake_img",
        files={"file": ("photo.jpg", _jpeg_bytes(), "image/jpeg")},
        headers={"X-API-Key": "super-secret-hackathon-key"},
    )
    assert auth_ok.status_code == 200
