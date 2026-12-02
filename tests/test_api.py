from fastapi.testclient import TestClient
from main import app
from app.config import settings
from app.services.orchestrator import sanitize_filename
from app.services.samples import (
    _build_authentic_camera_image,
    _build_cloned_voice_wav,
    _build_deepfake_video,
    _build_natural_voice_wav,
    _build_synthetic_ai_image,
)

client = TestClient(app)


def test_api_image_endpoint():
    data, fname, mime = _build_synthetic_ai_image()
    res = client.post(
        "/api/image",
        files={"file": (fname, data, mime)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "image"
    assert body["verdict"] == "fake"
    assert body["fake_probability"] >= 0.75
    assert body["privacy"]["file_deleted"] is True
    assert any(s["key"] == "meta" and s["status"] == "flag" for s in body["signals"])
    assert any(s["key"] == "visual" for s in body["signals"])


def test_api_video_endpoint():
    data, fname, mime = _build_deepfake_video()
    res = client.post(
        "/api/video",
        files={"file": (fname, data, mime)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "video"
    assert body["verdict"] == "fake"
    assert body["fake_probability"] >= 0.75
    assert body["privacy"]["file_deleted"] is True
    assert "mean_frame_score" in body["forensics"]["visual"]
    assert body["forensics"]["visual"]["frames_analyzed"] <= 8


def test_api_audio_endpoint():
    data, fname, mime = _build_cloned_voice_wav()
    res = client.post(
        "/api/audio",
        files={"file": (fname, data, mime)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "audio"
    assert body["verdict"] == "fake"
    assert any(s["key"] == "voice" and s["status"] == "flag" for s in body["signals"])
    assert body["privacy"]["file_deleted"] is True


def test_health_and_models():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["zero_retention_privacy"] is True

    m_res = client.get("/models")
    assert m_res.status_code == 200
    m_body = m_res.json()
    assert "compute_device" in m_body
    assert m_body["trust_remote_code"] is False


def test_security_headers_and_cors():
    res = client.get("/health", headers={"Origin": "http://192.168.1.45:8081"})
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "no-referrer"
    assert res.headers.get("Cache-Control") == "no-store"
    assert "max-age=" in res.headers.get("Strict-Transport-Security", "")
    assert "default-src 'none'" in res.headers.get("Content-Security-Policy", "")
    assert "camera=()" in res.headers.get("Permissions-Policy", "")
    assert res.headers.get("access-control-allow-origin") == "http://192.168.1.45:8081"


def test_forbidden_executable_magic_bytes_rejected():
    elf_res = client.post(
        "/api/image",
        files={"file": ("photo.jpg", b"\x7fELF\x02\x01\x01\x00fake-binary-payload", "image/jpeg")},
    )
    assert elf_res.status_code == 415

    sh_res = client.post(
        "/api/audio",
        files={"file": ("voice.wav", bytes.fromhex("2321") + b"/bin/sh\nrm -rf /\n", "audio/wav")},
    )
    assert sh_res.status_code == 415


def test_optional_api_key_authentication(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "super-secret-hackathon-key")

    unauth = client.post("/analyze/text", json={"text": "Hello world test message"})
    assert unauth.status_code == 401

    auth_ok = client.post(
        "/analyze/text",
        json={"text": "Hey! Are we still meeting at 7pm for dinner?"},
        headers={"X-API-Key": "super-secret-hackathon-key"},
    )
    assert auth_ok.status_code == 200


def test_path_traversal_and_unsafe_extension_sanitization():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\evil\x00.m3u8") == "..\\..\\evil.m3u8".replace("\\", "")

    data, _, _ = _build_authentic_camera_image()
    res = client.post(
        "/api/image",
        files={"file": ("../../../evil_playlist.m3u8", data, "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["forensics"]["file_info"]["filename"] == "evil_playlist.m3u8"
    assert body["privacy"]["file_deleted"] is True


def test_corrupt_image_graceful_handling():
    res = client.post(
        "/api/image",
        files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-header-at-all", "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["privacy"]["file_deleted"] is True
    vis_sig = next(s for s in body["signals"] if s["key"] == "visual")
    assert vis_sig["status"] == "unknown"


def test_report_input_validation():
    bad_res = client.post(
        "/report",
        json={
            "verdict": "fake",
            "kind": "image",
            "sha256_hash": "invalid_hash_with_spaces; rm -rf /",
            "consent_granted": True,
        },
    )
    assert bad_res.status_code == 422

    no_consent = client.post(
        "/report",
        json={
            "verdict": "fake",
            "kind": "image",
            "consent_granted": False,
        },
    )
    assert no_consent.status_code == 400


def test_analyze_authentic_camera_image_ok():
    data, fname, mime = _build_authentic_camera_image()
    res = client.post(
        "/api/image",
        files={"file": (fname, data, mime)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "image"
    assert body["verdict"] == "ok"
    assert body["fake_probability"] <= 0.30
    assert body["privacy"]["file_deleted"] is True


def test_analyze_natural_voice_ok():
    data, fname, mime = _build_natural_voice_wav()
    res = client.post(
        "/api/audio",
        files={"file": (fname, data, mime)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "audio"
    assert body["verdict"] == "ok"
    assert body["fake_probability"] <= 0.30
    assert body["privacy"]["file_deleted"] is True


def test_analyze_text_scam_english_and_arabic():
    en_res = client.post(
        "/analyze/text",
        json={
            "text": (
                "Dear valued customer, please be advised that your UAE Pass and bank account have been suspended. "
                "Furthermore, immediate attention is required to verify your OTP code via http://bit.ly/uae-verify!"
            ),
            "sender": "+971500000000",
        },
    )
    assert en_res.status_code == 200
    en_body = en_res.json()
    assert en_body["kind"] == "text"
    assert en_body["verdict"] == "fake"
    assert any(s["key"] == "scam" and s["status"] == "flag" for s in en_body["signals"])

    ar_res = client.post(
        "/analyze/text",
        json={
            "text": (
                "عزيزي العميل، نود إخطاركم بأنه تم إيقاف حسابك البنكي وتعليق الهوية الإماراتية. "
                "يرجى اتخاذ الإجراء اللازم فوراً وإرسال رمز التحقق عبر http://bit.ly/uae-ar"
            ),
        },
    )
    assert ar_res.status_code == 200
    ar_body = ar_res.json()
    assert ar_body["verdict"] == "fake"

    ok_res = client.post(
        "/analyze/text",
        json={
            "text": "Hey! Are we still meeting at 7pm for coffee? Let me know when you're on the way.",
        },
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["verdict"] == "ok"


def test_samples_and_reporting():
    s_res = client.get("/samples")
    assert s_res.status_code == 200
    samples = s_res.json()
    assert len(samples) >= 6

    run_res = client.post("/samples/ai_scam_whatsapp_en/analyze")
    assert run_res.status_code == 200
    assert run_res.json()["verdict"] == "fake"

    rep_res = client.post(
        "/report",
        json={
            "verdict": "fake",
            "kind": "audio",
            "fake_probability": 0.91,
            "consent_granted": True,
        },
    )
    assert rep_res.status_code == 200
    rep_body = rep_res.json()
    assert rep_body["report_id"].startswith("KLS-UAE-")
    assert len(rep_body["emergency_contacts"]) >= 2


def test_real_no_exif_q60_bokeh_photo_stays_ok(monkeypatch):
    import io
    from PIL import Image
    from app.config import settings
    from app.services.samples import _build_authentic_camera_image

    monkeypatch.setattr(settings, "enable_hf_models", False)
    raw_bytes, _, _ = _build_authentic_camera_image()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=60)
    q60_no_exif = buf.getvalue()

    res = client.post(
        "/analyze",
        files={"file": ("photo_bokeh_q60.jpg", q60_no_exif, "image/jpeg")},
        data={"kind": "image"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "ok"
    assert body["fake_probability"] <= 0.25


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    size = 8 + len(payload)
    return size.to_bytes(4, "big") + box_type + payload


def test_ai_metadata_signatures_vs_hardware_tags_and_isobmff_mdat(tmp_path):
    from app.detectors.metadata_c2pa import analyze_metadata_and_c2pa

    # Explicit AI tool strings should flag metadata
    for idx, ai_tag in enumerate((b"Made with Google AI", b"ChatGPT", b"Galaxy AI")):
        img_file = tmp_path / f"ai_tag_{idx}.bin"
        img_file.write_bytes(b"EXIF\x00\x00" + ai_tag)
        sig, _, _ = analyze_metadata_and_c2pa(img_file, kind="image", original_filename=img_file.name)
        assert sig.status == "flag", f"Expected {ai_tag!r} to flag metadata"

    # Real hardware/editor tags should NOT flag as AI generation
    benign_file = tmp_path / "benign_tags.jpg"
    benign_file.write_bytes(b"\xff\xd8\xff\xe1\x00\x40Google Inc. 2016 Adobe Photoshop Captura de imagen\xff\xd9")
    benign_sig, _, _ = analyze_metadata_and_c2pa(benign_file, kind="image", original_filename=benign_file.name)
    assert benign_sig.status != "flag"

    # ISO-BMFF mdat payloads containing coincidental ASCII tokens must be skipped,
    # while real trailing udta/moov boxes after mdat are still parsed.
    ftyp = _mp4_box(b"ftyp", b"mp42\x00\x00\x00\x00mp42isom")
    dirty_mdat = _mp4_box(b"mdat", b"\x00\x11\x22RVC runway firefly imagen Udio AI Audio" * 32)
    clean_moov = _mp4_box(b"moov", _mp4_box(b"udta", b"\x00\x00Apple iPhone 15 Pro"))
    clean_mp4 = tmp_path / "real_phone.mp4"
    clean_mp4.write_bytes(ftyp + dirty_mdat + clean_moov)

    clean_sig, _, _ = analyze_metadata_and_c2pa(clean_mp4, kind="video", original_filename="real_phone.mp4")
    assert clean_sig.status != "flag"

    # Trailing udta with explicit AI signature after mdat MUST still be detected
    ai_moov = _mp4_box(b"moov", _mp4_box(b"udta", b"\x00\x00Made with Google AI"))
    ai_mp4 = tmp_path / "ai_tail.mp4"
    ai_mp4.write_bytes(ftyp + dirty_mdat + ai_moov)
    ai_sig, _, _ = analyze_metadata_and_c2pa(ai_mp4, kind="video", original_filename="ai_tail.mp4")
    assert ai_sig.status == "flag"


def test_real_h264_video_without_fake_metadata_stays_ok(tmp_path, monkeypatch):
    import shutil
    import subprocess
    import pytest
    from app.config import settings
    from app.services.samples import _build_authentic_camera_image

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    monkeypatch.setattr(settings, "enable_hf_models", False)
    still = tmp_path / "camera.jpg"
    raw_bytes, _, _ = _build_authentic_camera_image()
    still.write_bytes(raw_bytes)
    out_mp4 = tmp_path / "real_camera.mp4"

    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-loop",
            "1",
            "-i",
            str(still),
            "-t",
            "1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(out_mp4),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0 and out_mp4.exists()

    res = client.post(
        "/analyze",
        files={"file": ("real_camera.mp4", out_mp4.read_bytes(), "video/mp4")},
        data={"kind": "video"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "ok"
    assert body["fake_probability"] <= 0.25
