import io
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin
from app.schemas import AnalyzeResponse, SampleItem
from app.services.orchestrator import run_file_analysis, run_text_analysis

SAMPLES_CATALOG: List[SampleItem] = [
    SampleItem(
        id="ai_midjourney_image",
        title_en="AI Portrait (Midjourney + C2PA)",
        title_ar="صورة مولّدة بالذكاء الاصطناعي (Midjourney)",
        description_en="Synthetic image with periodic diffusion grid artifacts and C2PA AI generator metadata.",
        description_ar="صورة اصطناعية تحتوي على أنماط ترددية وبصمة أداة الذكاء الاصطناعي في بيانات C2PA.",
        kind="image",
        expected_verdict="fake",
        badge="Image · Likely Fake",
    ),
    SampleItem(
        id="real_camera_photo",
        title_en="Authentic Camera Photo (iPhone EXIF)",
        title_ar="صورة كاميرا أصلية (بيانات iPhone)",
        description_en="Natural optical sensor noise and authentic Apple iPhone camera provenance metadata.",
        description_ar="ضوضاء مستشعر بصري طبيعية مع بيانات كاميرا أصلية.",
        kind="image",
        expected_verdict="ok",
        badge="Image · Authentic",
    ),
    SampleItem(
        id="cloned_voice_scam",
        title_en="Cloned Relative Voice Note (ElevenLabs)",
        title_ar="رسالة صوتية مستنسخة (استنساخ صوتي)",
        description_en="Synthetic voice note with flat harmonic vocoder shelf and exact-zero digital silence gaps.",
        description_ar="رسالة صوتية اصطناعية ذات طيف ترددي آلي وفجوات صمت رقمية.",
        kind="audio",
        expected_verdict="fake",
        badge="Voice · Cloned",
    ),
    SampleItem(
        id="real_voice_note",
        title_en="Natural Human Voice Recording",
        title_ar="تسجيل صوتي بشري طبيعي",
        description_en="Natural speech envelope modulation, room tone floor, and organic harmonic overtones.",
        description_ar="تنوع طبيعي في نبرة الصوت مع ضوضاء غرفة طبيعية وفواصل تنفس بشرية.",
        kind="audio",
        expected_verdict="ok",
        badge="Voice · Natural",
    ),
    SampleItem(
        id="deepfake_video_clip",
        title_en="Deepfake Face-Swap Video Clip",
        title_ar="مقطع فيديو مزيف (Deepfake)",
        description_en="Video with frame-to-frame boundary flicker, splicing artifacts, and synthetic voice track.",
        description_ar="فيديو يحتوي على تذبذب بين الإطارات وعلامات دمج بصري وصوت اصطناعي.",
        kind="video",
        expected_verdict="fake",
        badge="Video · Deepfake",
    ),
    SampleItem(
        id="ai_scam_whatsapp_en",
        title_en="WhatsApp Emergency Scam Message (EN)",
        title_ar="رسالة احتيال طارئة عبر واتساب (إنجليزي)",
        description_en="AI-polished 'new number / broken phone' urgent money transfer message with shortlink.",
        description_ar="رسالة مصاغة بالذكاء الاصطناعي تنتحل صفة قريب يطلب تحويلًا ماليًا عاجلًا.",
        kind="text",
        expected_verdict="fake",
        badge="Message · AI Scam",
    ),
    SampleItem(
        id="ai_scam_whatsapp_ar",
        title_en="UAE Pass / Bank Phishing Message (AR)",
        title_ar="رسالة انتحال الهوية الرقمية والبنك (عربي)",
        description_en="Arabic AI-generated phishing message impersonating UAE authorities and requesting OTP.",
        description_ar="رسالة تصيد باللغة العربية مولّدة بالذكاء الاصطناعي تطلب تحديث البيانات ورمز التحقق.",
        kind="text",
        expected_verdict="fake",
        badge="رسالة · احتيال وذكاء اصطناعي",
    ),
    SampleItem(
        id="human_message_ok",
        title_en="Normal Family Text Message",
        title_ar="رسالة عائلية طبيعية",
        description_en="Everyday human-written message with natural sentence burstiness and zero scam indicators.",
        description_ar="رسالة بشرية يومية طبيعية خالية من مؤشرات التوليد الآلي أو الاحتيال.",
        kind="text",
        expected_verdict="ok",
        badge="Message · Normal",
    ),
]


def _build_synthetic_ai_image() -> Tuple[bytes, str, str]:
    """Generates a hyper-smooth image with periodic checkerboard high-frequency grid + C2PA/Midjourney metadata."""
    w, h = 256, 256
    y, x = np.mgrid[0:h, 0:w]
    # Smooth gradient + high-frequency periodic checkerboard upsampling artifact
    r = ((x / w) * 180 + 40 + 18 * ((x % 2) ^ (y % 2))).clip(0, 255).astype(np.uint8)
    g = ((y / h) * 160 + 50 + 18 * ((x % 2) ^ (y % 2))).clip(0, 255).astype(np.uint8)
    b = (140 + 18 * ((x % 2) ^ (y % 2))).clip(0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    # Inject a high-contrast spliced patch for ELA detection
    rgb[80:160, 80:160] = 250

    img = Image.fromarray(rgb, mode="RGB")
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "Midjourney v6.1 / c2pa.ai_generated")
    pnginfo.add_text("XML:com.adobe.xmp", "digitalSourceType=trainedAlgorithmicMedia c2pa jumb Midjourney")
    pnginfo.add_text("parameters", "hyperrealistic portrait, Steps: 30, Sampler: Euler a, Negative prompt: blurry")

    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue(), "midjourney_portrait_c2pa.png", "image/png"


def _build_authentic_camera_image() -> Tuple[bytes, str, str]:
    """Generates an image with natural 1/f texture + uniform Gaussian sensor noise + Apple iPhone EXIF."""
    rng = np.random.default_rng(42)
    w, h = 256, 256
    y, x = np.mgrid[0:h, 0:w]
    base_r = 90 + 50 * np.sin(x / 28.0) + 30 * np.cos(y / 22.0)
    base_g = 110 + 45 * np.sin((x + y) / 35.0)
    base_b = 130 + 40 * np.cos(y / 30.0)
    noise = rng.normal(0, 4.5, size=(h, w, 3))
    rgb = np.stack([base_r, base_g, base_b], axis=-1) + noise
    rgb = np.clip(rgb, 10, 245).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    exif = img.getexif()
    exif[271] = "Apple"  # Make
    exif[272] = "iPhone 16 Pro"  # Model
    exif[305] = "18.1"  # Software

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue(), "IMG_4821_iPhone16Pro.jpg", "image/jpeg"


def _build_cloned_voice_wav() -> Tuple[bytes, str, str]:
    """Generates a stationary synthetic vocoder waveform with exact-zero digital silence gaps + ElevenLabs marker."""
    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Stationary robotic harmonic buzz with zero HF above 4kHz and exact-zero silence gaps
    wav = (
        0.5 * np.sin(2 * np.pi * 180 * t)
        + 0.25 * np.sin(2 * np.pi * 360 * t)
        + 0.12 * np.sin(2 * np.pi * 540 * t)
    )
    # Insert exact-zero digital silence blocks
    wav[int(0.8 * sr) : int(1.1 * sr)] = 0.0
    wav[int(1.9 * sr) : int(2.2 * sr)] = 0.0
    pcm = (wav * 28000).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    # Append ElevenLabs metadata footer tag
    raw = buf.getvalue() + b"LISTINFOISFT\x14\x00\x00\x00ElevenLabs-XTTS-v2\x00"
    return raw, "urgent_relative_elevenlabs_clone.wav", "audio/wav"


def _build_natural_voice_wav() -> Tuple[bytes, str, str]:
    """Generates a natural speech-like modulated signal with organic room noise floor, breath transients, and broadband spectrum."""
    rng = np.random.default_rng(101)
    sr = 16000
    duration = 3.0
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)

    # Syllabic amplitude envelope with high natural shimmer/variation
    env = (
        np.exp(-((t - 0.4) ** 2) / 0.03) * 0.8
        + np.exp(-((t - 0.9) ** 2) / 0.015) * 0.4
        + np.exp(-((t - 1.5) ** 2) / 0.05) * 0.95
        + np.exp(-((t - 2.1) ** 2) / 0.02) * 0.35
        + np.exp(-((t - 2.6) ** 2) / 0.04) * 0.7
    )
    # Add micro-shimmer & F0 pitch contour
    f0 = 140 + 25 * np.sin(2 * np.pi * 1.7 * t) + rng.normal(0, 2.0, n)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 14))
    unvoiced_consonants = rng.normal(0, 0.25, n) * (np.sin(2 * np.pi * 6.0 * t) > 0.5)
    room_tone = rng.normal(0, 0.004, n)

    sig = env * (0.4 * voiced + unvoiced_consonants) + room_tone
    sig = sig / (np.max(np.abs(sig)) + 1e-5) * 0.85
    pcm = (sig * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue(), "family_voice_note_authentic.wav", "audio/wav"


def _build_deepfake_video() -> Tuple[bytes, str, str]:
    """Generates a short MP4 video with flickering face-swap splicing frames + synthetic voice + Runway/HeyGen tag."""
    with tempfile.TemporaryDirectory(prefix="klassify_sample_vid_") as tmpdir:
        tmp = Path(tmpdir)
        for i in range(6):
            img_bytes, _, _ = _build_synthetic_ai_image()
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            draw = ImageDraw.Draw(img)
            # Introduce sharp inter-frame flicker in the center face region
            if i % 2 == 1:
                draw.rectangle([60, 60, 190, 190], fill=(25, 240, 250))
            img.save(tmp / f"f_{i:02d}.png")

        wav_bytes, _, _ = _build_cloned_voice_wav()
        wav_path = tmp / "voice.wav"
        wav_path.write_bytes(wav_bytes)
        out_mp4 = tmp / "deepfake_sample.mp4"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                "3",
                "-i",
                str(tmp / "f_%02d.png"),
                "-i",
                str(wav_path),
                "-metadata",
                "comment=Generated by HeyGen / RunwayML c2pa.ai_generated",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out_mp4),
            ],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if out_mp4.exists():
            return out_mp4.read_bytes(), "suspicious_official_statement_heygen.mp4", "video/mp4"
    # Fallback to image if ffmpeg libx264 unavailable
    return _build_synthetic_ai_image()


def run_sample_analysis(sample_id: str) -> AnalyzeResponse:
    if sample_id == "ai_midjourney_image":
        data, name, mime = _build_synthetic_ai_image()
        return run_file_analysis(data, filename=name, mime_type=mime, explicit_kind="image")
    if sample_id == "real_camera_photo":
        data, name, mime = _build_authentic_camera_image()
        return run_file_analysis(data, filename=name, mime_type=mime, explicit_kind="image")
    if sample_id == "cloned_voice_scam":
        data, name, mime = _build_cloned_voice_wav()
        return run_file_analysis(data, filename=name, mime_type=mime, explicit_kind="audio")
    if sample_id == "real_voice_note":
        data, name, mime = _build_natural_voice_wav()
        return run_file_analysis(data, filename=name, mime_type=mime, explicit_kind="audio")
    if sample_id == "deepfake_video_clip":
        data, name, mime = _build_deepfake_video()
        return run_file_analysis(data, filename=name, mime_type=mime, explicit_kind="video")
    if sample_id == "ai_scam_whatsapp_en":
        msg = (
            "Dear valued family member, please be advised that I have lost my phone and this is my new number. "
            "Furthermore, immediate attention is required as I need an urgent transfer of 4,500 AED for a hospital bill. "
            "Do not call right now, kindly send money via http://bit.ly/uae-urgent-pay immediately!"
        )
        return run_text_analysis(msg, sender="+971-5X-XXX-XXXX (Unknown)")
    if sample_id == "ai_scam_whatsapp_ar":
        msg = (
            "عزيزي العميل، نود إخطاركم بأنه تم إيقاف حسابك البنكي وتعليق الهوية الإماراتية (UAE Pass) مؤقتاً. "
            "علاوة على ذلك، يرجى اتخاذ الإجراء اللازم فوراً لتحديث البيانات وإرسال رمز التحقق السري (OTP) عبر الرابط: "
            "http://bit.ly/uaepass-verify-now تجنباً لإيقاف الخدمة."
        )
        return run_text_analysis(msg, sender="UAE-Alert-SMS")
    if sample_id == "human_message_ok":
        msg = (
            "Hey! Are we still meeting at Dubai Mall around 7pm for dinner? "
            "Let me know when you're leaving home so I can grab a table near the fountain."
        )
        return run_text_analysis(msg, sender="Sister")

    raise KeyError(f"Unknown sample_id: {sample_id}")

