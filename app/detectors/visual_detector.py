from concurrent.futures import ThreadPoolExecutor
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter, ImageOps
from app.config import IMAGE_MODEL_ID, settings
from app.detectors.model_registry import registry
from app.schemas import FrameScore, Signal

Image.MAX_IMAGE_PIXELS = max(65_000_000, settings.max_image_pixels)
_SIPS_BIN = shutil.which("sips")


def _open_image_rgb(file_path: Path) -> Tuple[Image.Image, int, int]:
    Image.MAX_IMAGE_PIXELS = max(65_000_000, settings.max_image_pixels)
    try:
        with Image.open(file_path) as img:
            if img.width * img.height > settings.max_image_pixels:
                raise ValueError("Image exceeds max_image_pixels limit.")
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            return rgb, rgb.width, rgb.height
    except ValueError:
        raise
    except Exception:
        # macOS HEIC/HEIF decode fallback when pillow-heif is not installed
        is_heic = file_path.suffix.lower() in {".heic", ".heif"}
        if not is_heic:
            try:
                head = file_path.open("rb").read(32)
                is_heic = b"ftyp" in head and any(
                    tag in head for tag in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1")
                )
            except Exception:
                is_heic = False
        if not is_heic:
            raise

        settings.temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="klassify_heic_", dir=str(settings.temp_dir)) as tmpdir:
            out_jpg = Path(tmpdir) / "converted.jpg"
            if _SIPS_BIN:
                subprocess.run(
                    [
                        _SIPS_BIN,
                        "-s",
                        "format",
                        "jpeg",
                        "-s",
                        "formatOptions",
                        "96",
                        str(file_path.resolve()),
                        "--out",
                        str(out_jpg),
                    ],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
            if not out_jpg.exists():
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(file_path.resolve()),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "2",
                        str(out_jpg),
                    ],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
            with Image.open(out_jpg) as conv:
                if conv.width * conv.height > settings.max_image_pixels:
                    raise ValueError("Image exceeds max_image_pixels limit.")
                rgb = ImageOps.exif_transpose(conv).convert("RGB")
                return rgb, rgb.width, rgb.height


def _ela_peak_xy(img: Image.Image) -> Tuple[int, int]:
    w, h = img.size
    work = img
    scale = 1.0
    if max(w, h) > 1536:
        work = img.copy()
        work.thumbnail((1536, 1536), Image.Resampling.BILINEAR)
        scale = w / float(work.width)

    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=92)
    buf.seek(0)
    with Image.open(buf) as rec_raw:
        rec = rec_raw.convert("RGB")
    arr = np.asarray(ImageChops.difference(work, rec), dtype=np.float32).mean(axis=2)
    ww, wh = work.size
    bs = max(16, min(ww, wh) // 16)
    bh, bw = max(1, wh // bs), max(1, ww // bs)
    grid = arr[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).mean(axis=(1, 3))
    iy, ix = np.unravel_index(np.argmax(grid), grid.shape)
    return int((ix + 0.5) * bs * scale), int((iy + 0.5) * bs * scale)


def _compute_ela_score(img: Image.Image) -> float:
    try:
        rgb = img.convert("RGB")
        if max(rgb.size) > 1024:
            rgb.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        with Image.open(buf) as rec_raw:
            recompressed = rec_raw.convert("RGB")

        diff = ImageChops.difference(rgb, recompressed)
        arr = np.asarray(diff, dtype=np.float32)
        h, w, _ = arr.shape
        if h < 64 or w < 64:
            return 0.12

        bh, bw = h // 16, w // 16
        cropped = arr[: bh * 16, : bw * 16]
        blocks = cropped.reshape(bh, 16, bw, 16, 3).mean(axis=(1, 3, 4))

        p95 = float(np.percentile(blocks, 95))
        median = float(np.median(blocks)) + 1e-4
        ratio = p95 / median

        # Only flag sharp spatial JPEG compression mismatches (spliced overlays / synthetic grids)
        if ratio > 4.5 and p95 > 3.5:
            score = min(0.95, 0.45 + (ratio - 4.5) * 0.08 + min(0.25, (p95 - 3.5) * 0.03))
        else:
            score = min(0.32, max(0.06, (ratio - 1.5) * 0.06))
        return round(float(score), 4)
    except Exception:
        return 0.15


def _compute_fft_spectral_score(img: Image.Image) -> float:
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
        high_max = float(np.percentile(high_band, 99.7))

        spike_ratio = high_max / (high_mean + 1e-5)
        hf_ratio = high_mean / mid_mean

        anomaly = 0.10
        if spike_ratio > 2.25:
            anomaly += min(0.60, (spike_ratio - 2.25) * 1.80)
        if hf_ratio > 0.96:
            anomaly += min(0.45, (hf_ratio - 0.96) * 2.50)

        return round(float(min(0.95, max(0.08, anomaly))), 4)
    except Exception:
        return 0.15


def _compute_noise_residual_score(img: Image.Image) -> float:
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
        return round(float(max(0.08, min(0.40, cv_noise * 0.40))), 4)
    except Exception:
        return 0.15


def _extract_fake_probs(logits: torch.Tensor, id2label: Dict[Any, Any]) -> List[float]:
    if logits.ndim == 2 and logits.shape[-1] == 1:
        vals = torch.sigmoid(logits[..., 0]).cpu().numpy().tolist()
        return [round(float(min(0.9999, max(0.0001, v))), 4) for v in vals]

    probs_batch = torch.softmax(logits, dim=-1).cpu().numpy()
    fake_indices = [
        int(k)
        for k, v in id2label.items()
        if any(kw in str(v).lower() for kw in ["fake", "deepfake", "artificial", "ai", "synthetic", "generated", "spoof"])
    ]
    results: List[float] = []
    for probs in probs_batch:
        if fake_indices:
            fake_prob = sum(float(probs[i]) for i in fake_indices if 0 <= i < len(probs))
        elif len(probs) >= 2:
            fake_prob = float(probs[1])
        else:
            fake_prob = 0.0
        results.append(round(float(min(0.9999, max(0.0001, fake_prob))), 4))
    return results


def _run_hf_image_classifier_batch(
    imgs: List[Image.Image], bundle: Optional[Tuple[Any, Any]]
) -> List[Optional[float]]:
    if bundle is None or not imgs:
        return [None] * len(imgs)
    processor, model = bundle
    try:
        rgbs = [im.convert("RGB") if im.mode != "RGB" else im for im in imgs]
        inputs = processor(images=rgbs, return_tensors="pt")
        inputs = {k: v.to(registry.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            id2label = getattr(model.config, "id2label", {}) or {}
            scores = _extract_fake_probs(outputs.logits, id2label)
        return [s for s in scores]
    except Exception:
        return [None] * len(imgs)


def _score_community_forensics_image(
    rgb: Image.Image, bundle: Optional[Tuple[Any, Any, Any]]
) -> Optional[Tuple[float, float, float, int]]:
    """
    Aspect-preserving multi-view + native-1:1 384x384 overlapping grid scoring
    using CommunityForensics-DeepfakeDet-ViT (never stretching or upscaling crops).
    """
    if bundle is None:
        return None
    proc_def, proc_nat, model = bundle
    try:
        w, h = rgb.size
        def_imgs: List[Image.Image] = [rgb]
        nat_imgs: List[Image.Image] = []

        if w > h * 1.28:
            def_imgs.extend([rgb.crop((0, 0, h, h)), rgb.crop((w - h, 0, w, h))])
        elif h > w * 1.28:
            def_imgs.extend([rgb.crop((0, 0, w, w)), rgb.crop((0, h - w, w, h))])

        if min(w, h) >= 640:
            px, py = _ela_peak_xy(rgb)
            xs = [0, (w - 384) // 2, w - 384] if w >= 768 else [0, w - 384]
            ys = [0, (h - 384) // 2, h - 384] if h >= 768 else [0, h - 384]
            coords = [(x, y) for y in ys for x in xs]
            if min(w, h) >= 768:
                coords.extend([
                    (max(0, w // 4 - 192), max(0, (h - 384) // 2)),
                    (max(0, min(w - 384, (3 * w) // 4 - 192)), max(0, (h - 384) // 2)),
                    (max(0, (w - 384) // 2), max(0, h // 4 - 192)),
                    (max(0, (w - 384) // 2), max(0, min(h - 384, (3 * h) // 4 - 192))),
                ])
            coords.append((max(0, min(w - 384, px - 192)), max(0, min(h - 384, py - 192))))
            seen = set()
            for x0, y0 in coords:
                key = (x0 // 24, y0 // 24)
                if key not in seen:
                    seen.add(key)
                    nat_imgs.append(rgb.crop((x0, y0, x0 + 384, y0 + 384)))
                if len(nat_imgs) >= 12:
                    break
        elif min(w, h) >= 384 and max(w, h) > min(w, h) * 1.28:
            x0 = (w - 384) // 2
            y0 = (h - 384) // 2
            nat_imgs.append(rgb.crop((x0, y0, x0 + 384, y0 + 384)))

        batches = [proc_def(images=def_imgs, return_tensors="pt")["pixel_values"]]
        if nat_imgs:
            batches.append(proc_nat(images=nat_imgs, return_tensors="pt")["pixel_values"])
        pixel_values = torch.cat(batches, dim=0).to(registry.device)
        with torch.inference_mode():
            logits = model(pixel_values=pixel_values).logits
            ps = torch.sigmoid(logits[..., 0]).cpu().numpy().tolist()

        ng = len(def_imgs)
        p_glob = float(max(ps[:ng]))
        tile_ps = ps[ng:]
        p_tile1 = float(max(tile_ps)) if tile_ps else p_glob
        sorted_all = sorted(ps, reverse=True)
        p_tile2 = float(sorted_all[1]) if len(sorted_all) > 1 else p_tile1
        return round(p_glob, 4), round(p_tile1, 4), round(p_tile2, 4), len(ps)
    except Exception:
        return None


def _score_community_forensics_frames(
    imgs: List[Image.Image],
    bundle: Optional[Tuple[Any, Any, Any]],
    enable_native_crops: bool = True,
) -> List[Optional[float]]:
    if bundle is None or not imgs:
        return [None] * len(imgs)
    proc_def, proc_nat, model = bundle
    try:
        rgbs = [im.convert("RGB") if im.mode != "RGB" else im for im in imgs]
        n = len(rgbs)
        nat_crops: List[Image.Image] = []
        nat_indices: List[int] = []
        if enable_native_crops and proc_nat is not None:
            for idx, im in enumerate(rgbs):
                w, h = im.size
                if min(w, h) >= 448:
                    x0 = (w - 384) // 2
                    y0 = max(0, (h - 384) // 3) if h > w * 1.15 else (h - 384) // 2
                    nat_crops.append(im.crop((x0, y0, x0 + 384, y0 + 384)))
                    nat_indices.append(idx)

        batches = [proc_def(images=rgbs, return_tensors="pt")["pixel_values"]]
        if nat_crops:
            batches.append(proc_nat(images=nat_crops, return_tensors="pt")["pixel_values"])
        pixel_values = torch.cat(batches, dim=0).to(registry.device)
        with torch.inference_mode():
            logits = model(pixel_values=pixel_values).logits
            ps = torch.sigmoid(logits[..., 0]).cpu().numpy().tolist()

        combined = [float(p) for p in ps[:n]]
        for crop_pos, frame_pos in enumerate(nat_indices):
            combined[frame_pos] = max(combined[frame_pos], float(ps[n + crop_pos]))
        return [round(float(min(0.9999, max(0.0001, p))), 4) for p in combined]
    except Exception:
        return [None] * len(imgs)


def score_single_image(img: Image.Image) -> Dict[str, Any]:
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    w, h = rgb.size

    dsp_img = rgb
    if max(w, h) > 1024:
        dsp_img = rgb.copy()
        dsp_img.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

    ela = _compute_ela_score(dsp_img)
    fft = _compute_fft_spectral_score(dsp_img)
    noise = _compute_noise_residual_score(dsp_img)
    forensic_score = round(0.45 * ela + 0.40 * fft + 0.15 * noise, 4)

    cf_res = _score_community_forensics_image(rgb, registry.get_image_forensics_model())
    hs_scores = _run_hf_image_classifier_batch([rgb], registry.get_image_ai_model())
    hs_score = hs_scores[0] if hs_scores else None

    active_models: List[str] = []
    if cf_res is not None:
        active_models.append(settings.hf_forensics_image_model)
    if hs_score is not None:
        active_models.append(settings.hf_ai_image_model)

    if cf_res is not None:
        p_glob, p_tile1, p_tile2, tiles_evaluated = cf_res
        cmx = max(p_glob, p_tile1)
        neural_score = 0.72 * cmx + 0.28 * max(p_glob, p_tile2)

        if p_tile1 >= 0.72:
            neural_score = max(neural_score, 0.80 if (p_tile2 >= 0.15 or p_glob >= 0.05) else 0.75)
        elif p_tile1 >= 0.35:
            neural_score = max(neural_score, 0.56 if p_tile1 >= 0.45 else 0.46)
        elif min(w, h) >= 640 and p_tile1 >= 0.09:
            neural_score = max(neural_score, 0.42)

        if hs_score is not None:
            if hs_score >= 0.85 and cmx >= 0.005:
                neural_score = max(neural_score, 0.86 if cmx >= 0.012 else 0.76)
            elif hs_score >= 0.55 and cmx >= 0.012:
                neural_score = max(neural_score, 0.70)

        combined = 0.94 * neural_score + 0.06 * forensic_score
        if ela >= 0.80 and fft >= 0.65:
            combined = max(combined, forensic_score)
    elif hs_score is not None:
        p_glob = hs_score
        p_tile1 = hs_score
        p_tile2 = hs_score
        tiles_evaluated = 1
        combined = 0.88 * hs_score + 0.12 * forensic_score
    else:
        active_models.append("dsp-forensics")
        p_glob = None
        p_tile1 = None
        p_tile2 = None
        tiles_evaluated = 0
        combined = forensic_score

    combined = round(float(min(0.99, max(0.01, combined))), 4)

    return {
        "combined_score": combined,
        "forensics_global_score": p_glob,
        "forensics_local_peak": p_tile1,
        "forensics_second_peak": p_tile2,
        "tiles_evaluated": tiles_evaluated,
        "ai_image_score": hs_score,
        "ela_anomaly_score": ela,
        "fft_periodic_score": fft,
        "noise_residual_score": noise,
        "forensic_dsp_score": forensic_score,
        "models_used": active_models,
    }


def analyze_image_file(file_path: Path) -> Tuple[Signal, Dict[str, Any]]:
    try:
        rgb, width, height = _open_image_rgb(file_path)
        res = score_single_image(rgb)
    except Exception:
        sig = Signal(
            key="visual",
            status="unknown",
            score=None,
            confidence=0.0,
            model=settings.hf_forensics_image_model,
            summary_en="Image file could not be decoded or exceeded safety pixel limits.",
            summary_ar="تعذر فك ترميز ملف الصورة أو تجاوز حدود الأمان.",
            details={"decode_error": True},
        )
        return sig, {"visual": {"decode_error": True}}

    score = res["combined_score"]
    local_peak = res.get("forensics_local_peak") or 0.0
    global_score = res.get("forensics_global_score") or 0.0
    model_str = " + ".join(res.get("models_used") or [settings.hf_forensics_image_model])

    if score >= 0.65:
        status = "flag"
        if local_peak >= 0.45 and global_score < 0.20:
            summary_en = (
                f"Localized visual forensics detected an AI-edited or inpainted region ({int(score * 100)}% likelihood)."
            )
            summary_ar = (
                f"رصد الفحص الموضعي منطقة معدّلة بالذكاء الاصطناعي داخل الصورة ({int(score * 100)}% احتمالية التزييف)."
            )
        else:
            summary_en = (
                f"Visual forensics detected strong AI synthesis or editing signatures ({int(score * 100)}% likelihood)."
            )
            summary_ar = (
                f"رصد مصنّف الصور علامات قوية للتوليد الاصطناعي أو التعديل ({int(score * 100)}% احتمالية التزييف)."
            )
    elif score >= 0.40:
        status = "flag"
        summary_en = (
            f"Regional tile forensics found localized editing inconsistencies ({int(score * 100)}% likelihood)."
        )
        summary_ar = (
            f"رصد الفحص الجنائي الموضعي تناقضات تشير إلى تعديل جزئي بالذكاء الاصطناعي ({int(score * 100)}%)."
        )
    elif score <= 0.35:
        status = "ok"
        summary_en = "Visual forensics found natural camera optics and sensor textures."
        summary_ar = "أظهر الفحص البصري خصائص تصوير طبيعية خالية من التلاعب الاصطناعي."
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
        status=status,
        score=score,
        confidence=round(min(0.97, 0.62 + abs(score - 0.5) * 0.70), 3),
        model=model_str,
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


_VIDEO_SCALE_FILTER = (
    "scale=if(gte(iw\\,ih)\\,-2\\,min(768\\,iw)):if(gte(iw\\,ih)\\,min(768\\,ih)\\,-2)"
)


def _extract_single_seek_frame(args: Tuple[int, float, Path, Path]) -> Optional[Tuple[int, float, Path]]:
    idx, ts, video_path, out_file = args
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe,crypto,data",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            _VIDEO_SCALE_FILTER,
            "-q:v",
            "2",
            str(out_file),
        ],
        capture_output=True,
        timeout=10,
        check=False,
    )
    if out_file.exists() and out_file.stat().st_size > 0:
        return (idx, ts, out_file)
    return None


def _compute_dsp_metrics(img: Image.Image) -> Tuple[float, float, float]:
    ela = _compute_ela_score(img)
    fft = _compute_fft_spectral_score(img)
    noise = _compute_noise_residual_score(img)
    return round(0.45 * ela + 0.40 * fft + 0.15 * noise, 4), ela, fft


def analyze_video_visuals(file_path: Path, duration_hint: Optional[float] = None) -> Tuple[Signal, Dict[str, Any]]:
    duration = duration_hint if (duration_hint and duration_hint > 0.1) else _get_video_duration(file_path)
    num_frames = max(1, settings.max_video_frames)
    resolved_path = file_path.resolve()

    frame_scores: List[FrameScore] = []
    models_used: List[str] = []
    video_visual_score: Optional[float] = None

    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="klassify_frames_", dir=str(settings.temp_dir)) as tmpdir:
        tmp_path = Path(tmpdir)
        extracted_pairs: List[Tuple[int, float, Path]] = []

        if duration > 2.0 and num_frames > 1:
            timestamps = [
                round((idx / num_frames) * max(0.2, duration - 0.1), 3)
                for idx in range(num_frames)
            ]
            tasks = [
                (idx, ts, resolved_path, tmp_path / f"frame_{idx:03d}.jpg")
                for idx, ts in enumerate(timestamps)
            ]
            with ThreadPoolExecutor(max_workers=min(num_frames, 5)) as pool:
                for res in pool.map(_extract_single_seek_frame, tasks):
                    if res is not None:
                        extracted_pairs.append(res)

        if not extracted_pairs:
            fps_expr = f"{num_frames}/{max(0.5, duration):.4f}"
            out_pattern = str(tmp_path / "frame_%03d.jpg")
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
                    str(resolved_path),
                    "-vf",
                    f"fps={fps_expr},{_VIDEO_SCALE_FILTER}",
                    "-frames:v",
                    str(num_frames),
                    "-q:v",
                    "2",
                    out_pattern,
                ],
                capture_output=True,
                timeout=20,
                check=False,
            )
            extracted_files = sorted(tmp_path.glob("frame_*.jpg"))[:num_frames]
            if not extracted_files:
                first_frame = tmp_path / "frame_001.jpg"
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
                        str(resolved_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        _VIDEO_SCALE_FILTER,
                        "-q:v",
                        "2",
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
                extracted_pairs.append((idx, ts, fpath))

        loaded_frames: List[Tuple[int, float, Image.Image]] = []
        for idx, ts, fpath in extracted_pairs:
            try:
                with Image.open(fpath) as img:
                    loaded_frames.append((idx, ts, img.convert("RGB")))
            except Exception:
                continue

        if loaded_frames:
            imgs_only = [im for _, _, im in loaded_frames]
            if len(imgs_only) > 1:
                with ThreadPoolExecutor(max_workers=min(len(imgs_only), 5)) as pool:
                    dsp_results = list(pool.map(_compute_dsp_metrics, imgs_only))
            else:
                dsp_results = [_compute_dsp_metrics(imgs_only[0])]

            cf_scores = _score_community_forensics_frames(imgs_only, registry.get_image_forensics_model())
            hs_scores = _run_hf_image_classifier_batch(imgs_only, registry.get_image_ai_model())

            if any(s is not None for s in cf_scores):
                models_used.append(settings.hf_forensics_image_model)
            if any(s is not None for s in hs_scores):
                models_used.append(settings.hf_ai_image_model)

            dsp_scores = [d[0] for d in dsp_results]
            mean_dsp = float(np.mean(dsp_scores))
            max_ela = max(d[1] for d in dsp_results)
            max_fft = max(d[2] for d in dsp_results)

            cf_vals = [float(s) for s in cf_scores if s is not None]
            hs_vals = [float(s) for s in hs_scores if s is not None]
            hs_consensus = False

            if cf_vals:
                cf_desc = sorted(cf_vals, reverse=True)
                cf_mean = float(np.mean(cf_vals))
                cf_top2 = float(np.mean(cf_desc[:2])) if len(cf_desc) >= 2 else cf_desc[0]
                cf_top3 = float(np.mean(cf_desc[:3])) if len(cf_desc) >= 3 else cf_mean

                if len(cf_desc) == 1:
                    v_score = cf_desc[0]
                elif cf_desc[1] >= 0.45:
                    v_score = max(cf_mean, 0.72 * cf_top2 + 0.28 * cf_top3)
                elif cf_desc[1] >= 0.25:
                    v_score = max(cf_mean, 0.50 * cf_top2 + 0.50 * cf_top3)
                elif len(cf_desc) >= 3 and cf_desc[2] >= 0.15:
                    v_score = max(cf_mean, cf_top3)
                else:
                    v_score = min(0.30, 0.65 * cf_mean + 0.35 * cf_desc[1])

                if hs_vals:
                    hs_desc = sorted(hs_vals, reverse=True)
                    hs_p50 = float(np.median(hs_vals))
                    hs_top4_min = hs_desc[min(3, len(hs_desc) - 1)]
                    hs_consensus = (
                        (len(hs_desc) >= 4 and hs_top4_min >= 0.92 and hs_p50 >= 0.96 and cf_desc[0] >= 0.015)
                        or (
                            len(hs_desc) >= 3
                            and hs_desc[2] >= 0.99
                            and cf_desc[0] >= 0.012
                            and (len(cf_desc) < 2 or cf_desc[1] >= 0.005)
                        )
                    )
                    if hs_consensus:
                        v_score = max(v_score, 0.86 if hs_p50 >= 0.99 else 0.78)

                v_score = 0.94 * v_score + 0.06 * mean_dsp
                if max_ela >= 0.80 and max_fft >= 0.65:
                    v_score = max(v_score, mean_dsp)
                video_visual_score = round(float(min(0.99, max(0.01, v_score))), 4)

            for i, (idx, ts, _) in enumerate(loaded_frames):
                forensic_score, ela, fft = dsp_results[i]
                cf_p = cf_scores[i]
                hs_p = hs_scores[i]

                if cf_p is not None:
                    f_score = 0.94 * cf_p + 0.06 * forensic_score
                    if hs_consensus and hs_p is not None and hs_p >= 0.90:
                        f_score = max(f_score, min(0.96, 0.80 + 0.14 * hs_p))
                    if ela >= 0.80 and fft >= 0.65:
                        f_score = max(f_score, forensic_score)
                elif hs_p is not None:
                    f_score = 0.70 * hs_p + 0.30 * forensic_score
                else:
                    f_score = forensic_score

                f_score = round(float(min(0.99, max(0.01, f_score))), 4)
                frame_scores.append(
                    FrameScore(
                        frame_index=idx,
                        timestamp_sec=round(ts, 2),
                        fake_score=f_score,
                        deepfake_score=hs_p if hs_p is not None else f_score,
                        ai_gen_score=cf_p if cf_p is not None else f_score,
                        ela_score=ela,
                        flagged=f_score >= 0.55,
                    )
                )

    if not frame_scores:
        sig = Signal(
            key="visual",
            status="unknown",
            score=None,
            confidence=0.0,
            model=settings.hf_forensics_image_model,
            summary_en="Could not decode video frames for visual inspection.",
            summary_ar="تعذر فك ترميز إطارات الفيديو للفحص البصري.",
            details={},
        )
        return sig, {"visual": {}}

    raw_scores = [fs.fake_score for fs in frame_scores]
    mean_frame_score = round(float(np.mean(raw_scores)), 4)
    p75_frame_score = round(float(np.percentile(raw_scores, 75)), 4)
    if video_visual_score is None:
        video_visual_score = mean_frame_score
    model_str = " + ".join(models_used) if models_used else settings.hf_forensics_image_model

    flagged_timestamps = [fs.timestamp_sec for fs in frame_scores if fs.flagged]

    if video_visual_score >= 0.55:
        status = "flag"
        summary_en = (
            f"Frame forensics averaged {int(video_visual_score * 100)}% fake probability across {len(frame_scores)} evenly-sampled frames."
        )
        summary_ar = (
            f"بلغ متوسط احتمالية التزييف {int(video_visual_score * 100)}% عبر {len(frame_scores)} إطارات."
        )
    elif video_visual_score <= 0.35:
        status = "ok"
        summary_en = f"Analyzed {len(frame_scores)} evenly-sampled frames; average fake probability is low ({int(video_visual_score * 100)}%)."
        summary_ar = f"تم فحص {len(frame_scores)} إطارات؛ متوسط احتمالية التزييف منخفض."
    else:
        status = "unknown"
        summary_en = "Frame-level analysis showed moderate scores; inconclusive alone."
        summary_ar = "أظهر فحص الإطارات نتائج متوسطة غير حاسمة بمفردها."

    details = {
        "frames_analyzed": len(frame_scores),
        "duration_sec": round(duration, 2),
        "average_fake_probability": mean_frame_score,
        "video_visual_score": video_visual_score,
        "mean_frame_score": mean_frame_score,
        "p75_frame_score": p75_frame_score,
        "flagged_timestamps": flagged_timestamps,
        "frame_scores": [fs.model_dump() for fs in frame_scores],
        "models_used": models_used,
    }

    sig = Signal(
        key="visual",
        status=status,
        score=video_visual_score,
        confidence=round(min(0.95, 0.62 + abs(video_visual_score - 0.5) * 0.65), 3),
        model=model_str,
        summary_en=summary_en,
        summary_ar=summary_ar,
        details=details,
    )
    return sig, {"visual": details}
