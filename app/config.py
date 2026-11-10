import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "KLASSIFY Multimodal Deepfake & AI Forensics API"
    version: str = "2.0.0"
    environment: str = "development"  # "development" or "production"
    host: str = "0.0.0.0"
    port: int = 8000

    # Explicit local & LAN origins by default instead of blind wildcard '*'
    cors_origins: str = "http://localhost:8081,http://localhost:19006,http://localhost:8000,http://127.0.0.1:8081"
    allow_lan_cors_regex: str = (
        r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?$"
    )

    # Optional API key for production deployments (verified in constant time via hmac.compare_digest)
    api_key: Optional[str] = None

    # Compute device ("auto", "mps", "cuda", "cpu")
    device: str = "auto"
    preload_models: bool = False
    enable_hf_models: bool = True

    # Local Hugging Face Model Identifiers
    hf_deepfake_image_model: str = "dima806/deepfake_vs_real_image_detection"
    hf_ai_image_model: str = "umm-maybe/AI-image-detector"
    hf_audio_deepfake_model: str = "MelodyMachine/Deepfake-audio-detection-V2"
    hf_text_ai_model: str = "openai-community/roberta-base-openai-detector"
    # Model for the dedicated /deep_fake_audio section (AudioModeTest.ipynb): HumanVoice vs AIVoice.
    # Note: this is separate from hf_audio_deepfake_model, which powers the main /analyze pipeline.
    hf_deepfake_audio_section_model: str = "Hemgg/Deepfake-audio-detection"

    # Fusion Engine Parameters (Exact Klassify Spec)
    weight_video_visual: float = 0.45
    weight_frames_visual: float = 0.30
    weight_audio_voice: float = 0.25
    weight_metadata: float = 0.15
    weight_text_ai: float = 0.45
    weight_text_scam: float = 0.55

    fake_threshold: float = 0.75
    ok_threshold: float = 0.25
    disagreement_delta: float = 0.40

    # Processing & Security Limits
    max_video_frames: int = 8
    max_upload_mb: int = 50
    max_image_pixels: int = 25_000_000
    rate_limit_per_minute: int = 120
    max_tracked_ips: int = 4096
    temp_dir: Path = Path("/tmp/klassify_uploads")


settings = Settings()
settings.temp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
try:
    os.chmod(settings.temp_dir, 0o700)
except OSError:
    pass
