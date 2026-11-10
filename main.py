from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hmac
import logging
import socket
import threading
import time
from typing import Deque, Dict

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.Deep_Fake_img import router as deepfake_img_router
from app.api.Deep_Fake_Video import router as deepfake_video_router
from app.api.routes import router
from app.config import settings
from app.detectors.model_registry import registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("klassify")


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    lan_ip = get_lan_ip()
    logger.info(f"🛡️  Starting {settings.app_name} v{settings.version}")
    logger.info(f"⚡ Compute Device: {registry.device.upper()}")
    logger.info(f"📱 Expo Go LAN URL: http://{lan_ip}:{settings.port}")
    if settings.preload_models:
        logger.info("Preloading local Hugging Face models...")
        registry.get_image_deepfake_model()
        registry.get_image_aigen_model()
        registry.get_audio_deepfake_model()
        registry.get_text_ai_model()
    yield
    logger.info("Shutting down KLASSIFY Backend.")


is_prod = settings.environment.lower() == "production"

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Multimodal Deepfake, AI-Generated Media & Scam Message Detection Backend "
        "for Video, Image, Audio, and Text Messages (English & Arabic). "
        "Combines C2PA Content Credentials, Local Hugging Face Models, Signal Forensics, "
        "and Weighted Log-Odds Fusion."
    ),
    docs_url=None if is_prod else "/docs",
    redoc_url=None if is_prod else "/redoc",
    lifespan=lifespan,
)

# Bounded sliding-window per-IP rate limiter state
_rate_lock = threading.Lock()
_request_windows: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    # 1. Early Content-Length header enforcement (prevents large payload buffering)
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            max_bytes = (settings.max_upload_mb + 2) * 1024 * 1024
            if int(content_length) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Payload exceeds maximum allowed size of {settings.max_upload_mb} MB."},
                )
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})

    # 2. Optional constant-time API Key authentication for protected endpoints
    if settings.api_key and request.url.path.startswith(
        ("/analyze", "/report", "/samples", "/deepfake_img", "/deepfake_video", "/deep_fake_audio")
    ):
        provided_key = request.headers.get("x-api-key") or ""
        if not provided_key:
            auth_header = request.headers.get("authorization") or ""
            if auth_header.lower().startswith("bearer "):
                provided_key = auth_header[7:].strip()
        if not hmac.compare_digest(provided_key.encode("utf-8"), settings.api_key.encode("utf-8")):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: valid API key required."},
            )

    # 3. Bounded sliding-window rate limit per client IP
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    limit = settings.rate_limit_per_minute
    if limit > 0:
        with _rate_lock:
            # Evict stale buckets if IP table reaches max capacity (prevents memory exhaustion via IP spoofing)
            if client_ip not in _request_windows and len(_request_windows) >= settings.max_tracked_ips:
                stale_ips = [ip for ip, dq in _request_windows.items() if not dq or (now - dq[-1] > 60.0)]
                for ip in stale_ips:
                    _request_windows.pop(ip, None)
                if len(_request_windows) >= settings.max_tracked_ips:
                    oldest_ip = next(iter(_request_windows))
                    _request_windows.pop(oldest_ip, None)

            q = _request_windows[client_ip]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= limit:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please wait a moment and try again."},
                    headers={"Retry-After": "15"},
                )
            q.append(now)

    response = await call_next(request)

    # 4. OWASP API Security Headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
wildcard_cors = "*" in origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if wildcard_cors else origins,
    allow_origin_regex=None if wildcard_cors else settings.allow_lan_cors_regex,
    allow_credentials=not wildcard_cors,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "Accept"],
)

app.include_router(router)
app.include_router(deepfake_img_router)
app.include_router(deepfake_video_router)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=not is_prod,
    )
