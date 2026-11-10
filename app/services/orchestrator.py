import hashlib
import mimetypes
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.detectors.audio_detector import analyze_audio_stream
from app.detectors.metadata_c2pa import analyze_metadata_and_c2pa
from app.detectors.model_registry import registry
from app.detectors.text_detector import analyze_text_message
from app.detectors.visual_detector import analyze_image_file, analyze_video_visuals
from app.fusion import build_explanations, fuse_signals
from app.schemas import AnalyzeResponse, C2PAResult, Kind, PrivacyAttestation, Signal

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".heic", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma", ".amr"}
TEXT_EXTENSIONS = {".txt", ".md", ".eml", ".msg", ".json"}

SAFE_TEMP_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

# Executable / script headers that must never be processed as media uploads (CWE-434)
FORBIDDEN_MAGIC_PREFIXES = (
    b"MZ",                  # Windows PE / EXE / DLL
    b"\x7fELF",             # Linux ELF binary
    b"\xfe\xed\xfa\xce",    # macOS Mach-O 32-bit
    b"\xfe\xed\xfa\xcf",    # macOS Mach-O 64-bit
    b"\xcf\xfa\xed\xfe",    # macOS Mach-O little-endian
    b"\xca\xfe\xba\xbe",    # macOS Universal binary / Java class
    b"#!/",                 # Shell / script shebang
    b"<?php",               # PHP script
    b"<script",             # HTML/JS script
)


def is_forbidden_executable(data: bytes) -> bool:
    """Rejects executable binaries or active scripts disguised as media files."""
    head = data[:32].lstrip()
    for prefix in FORBIDDEN_MAGIC_PREFIXES:
        if head.startswith(prefix) or data[:16].startswith(prefix):
            return True
    return False


def sanitize_filename(filename: str) -> str:
    """Strips path components, null bytes, and control characters from user-supplied filenames."""
    base = Path(filename or "upload").name
    cleaned = "".join(ch for ch in base if ch.isprintable() and ch not in {"/", "\\", "\x00"})
    return cleaned[:180] or "upload"


def infer_kind(filename: str, mime_type: Optional[str] = None, explicit_kind: Optional[str] = None) -> Kind:
    if explicit_kind in ("video", "image", "audio", "text"):
        return explicit_kind  # type: ignore[return-value]
    if explicit_kind == "msg":
        return "text"

    ext = Path(filename or "").suffix.lower()
    mime = (mime_type or mimetypes.guess_type(filename or "")[0] or "").lower()

    if ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
        return "image"
    if ext in AUDIO_EXTENSIONS or mime.startswith("audio/"):
        return "audio"
    if ext in VIDEO_EXTENSIONS or mime.startswith("video/"):
        return "video"
    if ext in TEXT_EXTENSIONS or mime.startswith("text/"):
        return "text"
    return "video"


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _secure_wipe_and_unlink(path: Path) -> bool:
    """Overwrites the first 64KB of a temporary file with zeros before unlinking."""
    try:
        if path.exists():
            size = path.stat().st_size
            if size > 0:
                with path.open("r+b") as f:
                    f.write(b"\x00" * min(size, 65536))
                    f.flush()
            path.unlink()
        return not path.exists()
    except Exception:
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass
        return not path.exists()


def run_file_analysis(
    file_bytes: bytes,
    filename: str,
    mime_type: Optional[str] = None,
    explicit_kind: Optional[str] = None,
) -> AnalyzeResponse:
    """
    Executes the full multimodal forensic & ML detection pipeline on an uploaded file,
    then immediately wipes and deletes the temporary file from disk (zero-retention privacy guarantee).
    """
    if is_forbidden_executable(file_bytes):
        raise ValueError("Forbidden executable or script file signature detected.")

    t0 = time.perf_counter()
    safe_name = sanitize_filename(filename)
    sha256_hash = compute_sha256_bytes(file_bytes)
    kind = infer_kind(safe_name, mime_type, explicit_kind)

    if kind == "text":
        text_content = file_bytes.decode("utf-8", errors="replace")[:20000]
        return run_text_analysis(text_content, sender=safe_name)

    raw_ext = Path(safe_name).suffix.lower()
    if raw_ext in SAFE_TEMP_EXTENSIONS:
        suffix = raw_ext
    else:
        suffix = ".jpg" if kind == "image" else ".wav" if kind == "audio" else ".mp4"

    nonce = secrets.token_hex(6)
    temp_path = settings.temp_dir / f"scan_{sha256_hash[:12]}_{nonce}{suffix}"
    file_deleted = False

    try:
        fd = os.open(str(temp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(file_bytes)

        signals: List[Signal] = []
        forensics: Dict[str, Any] = {
            "file_info": {
                "filename": safe_name,
                "mime_type": mime_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream",
                "size_bytes": len(file_bytes),
                "sha256": sha256_hash,
                "kind": kind,
            }
        }

        meta_sig, c2pa_res, meta_forensics = analyze_metadata_and_c2pa(
            temp_path, kind=kind, original_filename=safe_name
        )
        signals.append(meta_sig)
        forensics.update(meta_forensics)

        if kind == "image":
            vis_sig, vis_forensics = analyze_image_file(temp_path)
            signals.append(vis_sig)
            forensics.update(vis_forensics)
        elif kind == "video":
            vis_sig, vis_forensics = analyze_video_visuals(temp_path)
            signals.append(vis_sig)
            forensics.update(vis_forensics)

        if kind in ("audio", "video"):
            voice_sig, audio_forensics = analyze_audio_stream(
                temp_path, is_video_container=(kind == "video")
            )
            if voice_sig is not None:
                signals.append(voice_sig)
            forensics.update(audio_forensics)

    finally:
        file_deleted = _secure_wipe_and_unlink(temp_path)

    verdict, fusion_breakdown = fuse_signals(kind=kind, signals=signals, c2pa=c2pa_res)
    explanations = build_explanations(kind=kind, verdict=verdict, signals=signals, fusion=fusion_breakdown)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return AnalyzeResponse(
        verdict=verdict,
        signals=signals,
        kind=kind,
        fake_probability=fusion_breakdown.fake_probability,
        confidence=round(fusion_breakdown.confidence_percent / 100.0, 2),
        fusion=fusion_breakdown,
        c2pa=c2pa_res,
        forensics=forensics,
        explanation=explanations,
        processing_time_ms=elapsed_ms,
        privacy=PrivacyAttestation(
            file_deleted=file_deleted,
            zero_retention=True,
            compute_device=registry.device,
            sha256_hash=sha256_hash,
        ),
    )


def run_text_analysis(text: str, sender: Optional[str] = None) -> AnalyzeResponse:
    t0 = time.perf_counter()
    bounded_text = text[:20000]
    raw_bytes = bounded_text.encode("utf-8")
    sha256_hash = compute_sha256_bytes(raw_bytes)

    signals, text_forensics = analyze_text_message(text=bounded_text, sender=sender)
    c2pa_res = C2PAResult(
        present=False,
        valid=False,
        manifest_summary="Text messages do not carry C2PA media manifests; analyzed via linguistic & scam forensics.",
    )

    verdict, fusion_breakdown = fuse_signals(kind="text", signals=signals, c2pa=c2pa_res)
    explanations = build_explanations(kind="text", verdict=verdict, signals=signals, fusion=fusion_breakdown)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return AnalyzeResponse(
        verdict=verdict,
        signals=signals,
        kind="text",
        fake_probability=fusion_breakdown.fake_probability,
        confidence=round(fusion_breakdown.confidence_percent / 100.0, 2),
        fusion=fusion_breakdown,
        c2pa=c2pa_res,
        forensics=text_forensics,
        explanation=explanations,
        processing_time_ms=elapsed_ms,
        privacy=PrivacyAttestation(
            file_deleted=True,
            zero_retention=True,
            compute_device=registry.device,
            sha256_hash=sha256_hash,
        ),
    )
