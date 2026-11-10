import shutil
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.config import settings
from app.detectors.model_registry import registry
from app.schemas import (
    AnalyzeResponse,
    ReportRequest,
    ReportResponse,
    SampleItem,
    TextAnalyzeRequest,
)
from app.services.orchestrator import is_forbidden_executable, run_file_analysis, run_text_analysis
from app.services.reporting import create_authority_report
from app.services.samples import SAMPLES_CATALOG, run_sample_analysis

router = APIRouter()

CHUNK_SIZE = 64 * 1024


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    chunks: List[bytes] = []
    total = 0
    first_chunk = True
    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        if first_chunk:
            first_chunk = False
            if is_forbidden_executable(chunk):
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported or executable file signature rejected.",
                )
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _handle_media_upload(file: UploadFile, explicit_kind: str) -> AnalyzeResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await _read_upload_bounded(file, max_bytes=max_bytes)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return run_file_analysis(
            file_bytes=data,
            filename=file.filename or f"upload.{explicit_kind}",
            mime_type=file.content_type,
            explicit_kind=explicit_kind,
        )
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))


@router.post("/api/image", response_model=AnalyzeResponse)
async def analyze_image_api(file: UploadFile = File(...)):
    return await _handle_media_upload(file, "image")


@router.post("/api/video", response_model=AnalyzeResponse)
async def analyze_video_api(file: UploadFile = File(...)):
    return await _handle_media_upload(file, "video")


@router.post("/api/audio", response_model=AnalyzeResponse)
async def analyze_audio_api(file: UploadFile = File(...)):
    return await _handle_media_upload(file, "audio")


@router.get("/")
async def root():
    return {
        "name": settings.app_name,
        "version": settings.version,
        "endpoints": {
            "image": "POST /api/image",
            "video": "POST /api/video",
            "audio": "POST /api/audio",
            "analyze": "POST /analyze",
            "analyze_text": "POST /analyze/text",
            "samples": "GET /samples",
            "report": "POST /report",
            "models": "GET /models",
            "health": "GET /health",
        },
    }


@router.get("/health")
async def health_check():
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    return {
        "status": "ok",
        "service": "klassify-backend",
        "version": settings.version,
        "compute_device": registry.device,
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_ok,
        "zero_retention_privacy": True,
    }


@router.get("/models")
async def models_status():
    return registry.status()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_endpoint(
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    kind: Optional[str] = Form(default=None),
    sender: Optional[str] = Form(default=None),
):
    if text and text.strip():
        if len(text) > 20000:
            raise HTTPException(status_code=413, detail="Text message exceeds 20,000 character limit.")
        return run_text_analysis(text=text.strip(), sender=sender[:128] if sender else None)

    if file is None:
        raise HTTPException(
            status_code=400,
            detail="Please provide either a media `file` (video, image, audio) or a `text` message to analyze.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await _read_upload_bounded(file, max_bytes=max_bytes)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return run_file_analysis(
            file_bytes=data,
            filename=file.filename or "upload.bin",
            mime_type=file.content_type,
            explicit_kind=kind,
        )
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))


@router.post("/analyze/text", response_model=AnalyzeResponse)
async def analyze_text_endpoint(payload: TextAnalyzeRequest):
    return run_text_analysis(text=payload.text.strip(), sender=payload.sender)


@router.get("/samples", response_model=List[SampleItem])
async def list_samples():
    return SAMPLES_CATALOG


@router.post("/samples/{sample_id}/analyze", response_model=AnalyzeResponse)
async def analyze_sample_endpoint(sample_id: str):
    try:
        return run_sample_analysis(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")


@router.post("/report", response_model=ReportResponse)
async def report_endpoint(payload: ReportRequest):
    if not payload.consent_granted:
        raise HTTPException(status_code=400, detail="User consent is required to prepare an authority report.")
    return create_authority_report(payload)
