import io
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter
from app.config import settings
from app.detectors.model_registry import registry
from app.schemas import FrameScore, Signal

Image.MAX_IMAGE_PIXELS = settings.max_image_pixels


def _compute_ela_score(img: Image.Image) -> float:
    """
    Error Level Analysis (ELA): re-compresses at JPEG quality 90 and measures
    spatial inconsistency between 16x16 macroblocks (splicing / face-swap / AI inpainting).
    """
    try:
        rgb = img.convert("RGB")
        # Cap dimensions to 1024x1024 to prevent memory exhaustion on large images
        if max(rgb.size) > 1024:
            rgb.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        recompressed = Image.open(buf).convert("RGB")

        diff = ImageChops.difference(rgb, recompressed)
        arr = np.asarray(diff, dtype=np.float32)
        h, w, _ = arr.shape
        if h < 64 or w < 64:
            return 0.25

        bh, bw = h // 16, w // 16
        cropped = arr[: bh * 16, : bw * 16]
        blocks = cropped.reshape(bh, 16, bw, 16, 3).mean(axis=(1, 3, 4))

        p95 = float(np.percentile(blocks, 95))
        median = float(np.median(blocks)) + 1e-4
        ratio = p95 / median

        overall_std = float(np.std(blocks))
        if median < 0.35 and overall_std < 0.25:
            return 0.68
        score = min(0.95, max(0.08, (ratio - 2.2) / 5.5))
        return round(float(score), 4)
    except Exception:
        return 0.25


def _compute_fft_spectral_score(img: Image.Image) -> float:
    """
    2D Fast Fourier Transform (FFT) azimuthal high-frequency spectrum check.
    """
    try:
        gray = img.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32)
        arr = arr - np.mean(arr)

        f_transform = np.fft.fftshift(np.fft.fft2(arr))
        magnitude = np.log1p(np.abs(f_transform))

        cy, cx = 128, 128
        y, x = np.ogrid[:256, :256]
        r = np.hypot(x - cx, y - cy)

        mid_band = magnitude[(r >= 32) & (r < 72)]
        high_band = magnitude[(r >= 72) & (r < 120)]

        mid_mean = float(np.mean(mid_band)) + 1e-5
        high_mean = float(np.mean(high_band))
        high_max = float(np.percentile(high_band, 99.5))

        spike_ratio = high_max / (high_mean + 1e-5)
        hf_ratio = high_mean / mid_mean

        anomaly = 0.15
        if spike_ratio > 1.75:
            anomaly += min(0.55, (spike_ratio - 1.75) * 0.65)
        if hf_ratio < 0.48 or hf_ratio > 0.92:
            anomaly += 0.28

        return round(float(min(0.95, max(0.08, anomaly))), 4)
    except Exception:
        return 0.25


def _compute_noise_residual_score(img: Image.Image) -> float:
    """
    Checks sensor noise residual smoothness.
    """
    try:
        gray = img.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        blurred = gray.filter(ImageFilter.MedianFilter(size=3))
        residual = np.asarray(gray, dtype=np.float32) - np.asarray(blurred, dtype=np.float32)

        q1 = np.std(residual[:128, :128])
        q2 = np.std(residual[:128, 128:])
        q3 = np.std(residual[128:, :128])
        q4 = np.std(residual[128:, 128:])
        quads = np.array([q1, q2, q3, q4], dtype=np.float32)

        mean_noise = float(np.mean(quads))
        cv_noise = float(np.std(quads) / (mean_noise + 1e-5))

        if mean_noise < 0.85:
            return round(float(min(0.88, 0.55 + (0.85 - mean_noise) * 0.45)), 4)
        if cv_noise > 0.55:
            return round(float(min(0.85, 0.45 + (cv_noise - 0.55) * 0.6)), 4)
        return round(float(max(0.10, min(0.45, cv_noise * 0.5))), 4)
    except Exception:
        return 0.25


def _run_hf_image_classifier(img: Image.Image, bundle: Optional[Tuple[Any, Any]]) -> Optional[float]:
    if bundle is None:
        return None
    processor, model = bundle
    try:
        rgb = img.convert("RGB")
        inputs = processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(registry.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        id2label = getattr(model.config, "id2label", {}) or {}
        fake_prob = 0.0
        matched = False
        for idx, p in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            if any(k in label for k in ["fake", "deepfake", "artificial", "ai", "synthetic", "generated", "spoof"]):
                fake_prob += float(p)
                matched = True

        if not matched and len(probs) >= 2:
            fake_prob = float(probs[1])

        return round(float(min(0.99, max(0.01, fake_prob))), 4)
    except Exception:
        return None


def score_single_image(img: Image.Image) -> Dict[str, Any]:
    ela = _compute_ela_score(img)
    fft = _compute_fft_spectral_score(img)
    noise = _compute_noise_residual_score(img)
    forensic_score = round(0.40 * ela + 0.35 * fft + 0.25 * noise, 4)

    hf_deepfake_score = _run_hf_image_classifier(img, registry.get_image_deepfake_model())
    hf_aigen_score = _run_hf_image_classifier(img, registry.get_image_aigen_model())

    active_models: List[str] = []
    ml_scores: List[float] = []
    if hf_deepfake_score is not None:
        ml_scores.append(hf_deepfake_score)
        active_models.append(settings.hf_deepfake_image_model)
    if hf_aigen_score is not None:
        ml_scores.append(hf_aigen_score)
        active_models.append(settings.hf_ai_image_model)

    if ml_scores:
        peak_ml = max(ml_scores)
        mean_ml = float(np.mean(ml_scores))
        combined = 0.45 * peak_ml + 0.25 * mean_ml + 0.30 * forensic_score
    else:
        combined = forensic_score

    active_models.append("ELA+2D-FFT+PRNU Forensics")

    return {
        "combined_score": round(float(combined), 4),
        "hf_deepfake_score": hf_deepfake_score,
        "hf_aigen_score": hf_aigen_score,
        "ela_anomaly_score": ela,
        "fft_periodic_score": fft,
        "noise_residual_score": noise,
        "forensic_dsp_score": forensic_score,
        "models_used": active_models,
    }


def analyze_image_file(file_path: Path) -> Tuple[Signal, Dict[str, Any]]:
    try:
        with Image.open(file_path) as img:
            res = score_single_image(img)
            width, height = img.size
    except Exception:
        sig = Signal(
            key="visual",
            status="unknown",
            score=None,
            confidence=0.0,
            model="ELA+2D-FFT+PRNU Forensics",
            summary_en="Image file could not be decoded or exceeded safety pixel limits.",
            summary_ar="تعذر فك ترميز ملف الصورة أو تجاوز حدود الأمان.",
            details={"decode_error": True},
        )
        return sig, {"visual": {"decode_error": True}}

    score = res["combined_score"]
    if score >= 0.65:
        status = "flag"
        summary_en = (
            f"Visual detectors flagged synthetic/editing patterns ({int(score * 100)}% anomaly score: "
            f"ELA={res['ela_anomaly_score']:.2f}, FFT={res['fft_periodic_score']:.2f})."
        )
        summary_ar = (
            f"رصدت نماذج الفحص البصري أنماط توليد اصطناعي أو تعديل ({int(score * 100)}% مؤشر الشذوذ)."
        )
    elif score <= 0.35:
        status = "ok"
        summary_en = "Visual neural network and frequency-domain checks found natural image characteristics."
        summary_ar = "أظهرت الشبكات العصبية البصرية وفحص الترددات خصائص صورة طبيعية."
    else:
        status = "unknown"
        summary_en = "Visual analysis found borderline compression or lighting patterns; inconclusive on its own."
        summary_ar = "أظهر الفحص البصري أنماط ضغط أو إضاءة حدّية غير حاسمة بمفردها."

    details = {
        **res,
        "resolution": f"{width}x{height}",
    }

    sig = Signal(
        key="visual",
        status=status,  # type: ignore[arg-type]
        score=score,
        confidence=round(min(0.96, 0.60 + abs(score - 0.5) * 0.7), 3),
        model=" + ".join(res["models_used"]),
        summary_en=summary_en,
        summary_ar=summary_ar,
        details=details,
    )
    return sig, {"visual": details}


def _get_video_duration(file_path: Path) -> float:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                "--",
                str(file_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return max(0.5, min(600.0, float(proc.stdout.strip())))
    except Exception:
        pass
    return 4.0


def analyze_video_visuals(file_path: Path) -> Tuple[Signal, Dict[str, Any]]:
    duration = _get_video_duration(file_path)
    num_frames = min(settings.max_video_frames, max(3, int(duration * 1.5)))

    frame_scores: List[FrameScore] = []
    frame_arrays: List[np.ndarray] = []
    models_used: List[str] = []

    with tempfile.TemporaryDirectory(prefix="klassify_frames_") as tmpdir:
        fps_expr = f"{num_frames}/{max(1.0, duration):.2f}"
        out_pattern = str(Path(tmpdir) / "frame_%03d.jpg")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-i",
                str(file_path.resolve()),
                "-vf",
                f"fps={fps_expr},scale=512:-1",
                "-frames:v",
                str(num_frames),
                "-q:v",
                "2",
                out_pattern,
            ],
            capture_output=True,
            timeout=25,
            check=False,
        )

        extracted_files = sorted(Path(tmpdir).glob("frame_*.jpg"))
        if not extracted_files:
            first_frame = Path(tmpdir) / "frame_001.jpg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe,crypto,data",
                    "-i",
                    str(file_path.resolve()),
                    "-frames:v",
                    "1",
                    str(first_frame),
                ],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if first_frame.exists():
                extracted_files = [first_frame]

        for idx, fpath in enumerate(extracted_files):
            ts = round((idx / max(1, len(extracted_files) - 1)) * duration, 2) if len(extracted_files) > 1 else 0.0
            try:
                with Image.open(fpath) as img:
                    f_res = score_single_image(img)
                    models_used = f_res["models_used"]
                    gray_small = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
                    frame_arrays.append(gray_small)
            except Exception:
                continue

            f_score = f_res["combined_score"]
            frame_scores.append(
                FrameScore(
                    frame_index=idx,
                    timestamp_sec=ts,
                    fake_score=f_score,
                    deepfake_score=f_res["hf_deepfake_score"] if f_res["hf_deepfake_score"] is not None else f_score,
                    ai_gen_score=f_res["hf_aigen_score"] if f_res["hf_aigen_score"] is not None else f_score,
                    ela_score=f_res["ela_anomaly_score"],
                    flagged=f_score >= 0.62,
                )
            )

    if not frame_scores:
        sig = Signal(
            key="visual",
            status="unknown",
            score=None,
            confidence=0.0,
            model="ffmpeg + ViT Ensemble",
            summary_en="Could not decode video frames for visual inspection.",
            summary_ar="تعذر فك ترميز إطارات الفيديو للفحص البصري.",
            details={},
        )
        return sig, {"visual": {}}

    temporal_flicker = 0.18
    if len(frame_arrays) >= 3:
        diffs = [float(np.mean(np.abs(frame_arrays[i + 1] - frame_arrays[i]))) for i in range(len(frame_arrays) - 1)]
        score_jumps = [
            abs(frame_scores[i + 1].fake_score - frame_scores[i].fake_score) for i in range(len(frame_scores) - 1)
        ]
        diff_cv = float(np.std(diffs) / (np.mean(diffs) + 1e-4))
        max_jump = max(score_jumps) if score_jumps else 0.0
        temporal_flicker = round(min(0.95, max(0.10, 0.45 * diff_cv + 1.1 * max_jump)), 4)

    raw_scores = [fs.fake_score for fs in frame_scores]
    p75_frame_score = float(np.percentile(raw_scores, 75))
    mean_frame_score = float(np.mean(raw_scores))
    video_visual_score = round(0.50 * p75_frame_score + 0.30 * mean_frame_score + 0.20 * temporal_flicker, 4)

    flagged_timestamps = [fs.timestamp_sec for fs in frame_scores if fs.flagged]

    if video_visual_score >= 0.65:
        status = "flag"
        summary_en = (
            f"Video frame analysis flagged manipulation in {len(flagged_timestamps)}/{len(frame_scores)} keyframes "
            f"(peak={max(raw_scores):.2f}, temporal flicker={temporal_flicker:.2f})."
        )
        summary_ar = (
            f"رصد فحص إطارات الفيديو علامات تلاعب في {len(flagged_timestamps)} من أصل {len(frame_scores)} إطارًا رئيسيًا."
        )
    elif video_visual_score <= 0.35:
        status = "ok"
        summary_en = f"Analyzed {len(frame_scores)} keyframes; temporal motion and frame textures appear consistent."
        summary_ar = f"تم فحص {len(frame_scores)} إطارات رئيسية؛ بدت الحركة الزمنية وتفاصيل الإطارات متسقة وطبيعية."
    else:
        status = "unknown"
        summary_en = "Frame-level analysis showed moderate compression or motion artifacts; inconclusive alone."
        summary_ar = "أظهر فحص الإطارات ضغطًا متوسطًا أو تشوهات حركة غير حاسمة بمفردها."

    details = {
        "frames_analyzed": len(frame_scores),
        "duration_sec": round(duration, 2),
        "video_visual_score": video_visual_score,
        "mean_frame_score": round(mean_frame_score, 4),
        "p75_frame_score": round(p75_frame_score, 4),
        "temporal_inconsistency_score": temporal_flicker,
        "flagged_timestamps": flagged_timestamps,
        "frame_scores": [fs.model_dump() for fs in frame_scores],
        "models_used": models_used + ["Temporal Inter-Frame Consistency"],
    }

    sig = Signal(
        key="visual",
        status=status,  # type: ignore[arg-type]
        score=video_visual_score,
        confidence=round(min(0.95, 0.62 + abs(video_visual_score - 0.5) * 0.65), 3),
        model=" + ".join(details["models_used"]),
        summary_en=summary_en,
        summary_ar=summary_ar,
        details=details,
    )
    return sig, {"visual": details}
