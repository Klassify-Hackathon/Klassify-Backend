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
    # Disguised ELF binary
    elf_res = client.post(
        "/analyze",
        files={"file": ("photo.jpg", b"\x7fELF\x02\x01\x01\x00fake-binary-payload", "image/jpeg")},
        data={"kind": "image"},
    )
    assert elf_res.status_code == 415

    # Disguised shell script
    sh_res = client.post(
        "/analyze",
        files={"file": ("voice.wav", b"#!/bin/sh\nrm -rf /\n", "audio/wav")},
        data={"kind": "audio"},
    )
    assert sh_res.status_code == 415


def test_optional_api_key_authentication(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "super-secret-hackathon-key")

    # Unauthenticated request to /analyze/text is rejected with 401
    unauth = client.post("/analyze/text", json={"text": "Hello world test message"})
    assert unauth.status_code == 401

    # Request with valid X-API-Key succeeds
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
        "/analyze",
        files={"file": ("../../../evil_playlist.m3u8", data, "image/jpeg")},
        data={"kind": "image"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["forensics"]["file_info"]["filename"] == "evil_playlist.m3u8"
    assert body["privacy"]["file_deleted"] is True


def test_corrupt_image_graceful_handling():
    res = client.post(
        "/analyze",
        files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-header-at-all", "image/jpeg")},
        data={"kind": "image"},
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


def test_analyze_ai_image_flagged():
    data, fname, mime = _build_synthetic_ai_image()
    res = client.post(
        "/analyze",
        files={"file": (fname, data, mime)},
        data={"kind": "image"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "image"
    assert body["verdict"] == "fake"
    assert body["fake_probability"] >= 0.75
    assert body["privacy"]["file_deleted"] is True
    assert any(s["key"] == "meta" and s["status"] == "flag" for s in body["signals"])
    assert any(s["key"] == "visual" for s in body["signals"])


def test_analyze_authentic_camera_image_ok():
    data, fname, mime = _build_authentic_camera_image()
    res = client.post(
        "/analyze",
        files={"file": (fname, data, mime)},
        data={"kind": "image"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "image"
    assert body["verdict"] == "ok"
    assert body["fake_probability"] <= 0.30
    assert body["privacy"]["file_deleted"] is True


def test_analyze_cloned_voice_flagged():
    data, fname, mime = _build_cloned_voice_wav()
    res = client.post(
        "/analyze",
        files={"file": (fname, data, mime)},
        data={"kind": "audio"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "audio"
    assert body["verdict"] == "fake"
    assert any(s["key"] == "voice" and s["status"] == "flag" for s in body["signals"])
    assert body["privacy"]["file_deleted"] is True


def test_analyze_natural_voice_ok():
    data, fname, mime = _build_natural_voice_wav()
    res = client.post(
        "/analyze",
        files={"file": (fname, data, mime)},
        data={"kind": "audio"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["kind"] == "audio"
    assert body["verdict"] in ("ok", "unsure")
    assert body["privacy"]["file_deleted"] is True


def test_analyze_deepfake_video_flagged():
    data, fname, mime = _build_deepfake_video()
    res = client.post(
        "/analyze",
        files={"file": (fname, data, mime)},
        data={"kind": "video"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "fake"
    assert body["fake_probability"] >= 0.75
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
