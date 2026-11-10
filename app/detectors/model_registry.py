import logging
import socket
import threading
from typing import Any, Dict, Optional, Tuple

import torch
from app.config import settings

logger = logging.getLogger("klassify.models")


def resolve_device() -> str:
    pref = settings.device.lower().strip()
    if pref != "auto":
        return pref
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _hf_hub_reachable(timeout: float = 0.8) -> bool:
    """Fast check so sandboxed/offline environments don't hang on urllib3 retries."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
        return False


class ModelRegistry:
    """
    Thread-safe lazy-loading registry for local Hugging Face / PyTorch models.
    Enforces `trust_remote_code=False` to prevent arbitrary code execution during model loading.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device: str = resolve_device()
        self._image_deepfake: Optional[Tuple[Any, Any]] = None
        self._image_aigen: Optional[Tuple[Any, Any]] = None
        self._audio_deepfake: Optional[Tuple[Any, Any]] = None
        self._text_ai: Optional[Tuple[Any, Any]] = None
        self._load_errors: Dict[str, str] = {}

    def _local_only_flag(self) -> bool:
        return not _hf_hub_reachable()

    def get_image_deepfake_model(self) -> Optional[Tuple[Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._image_deepfake is not None:
            return self._image_deepfake
        if "image_deepfake" in self._load_errors:
            return None
        with self._lock:
            if self._image_deepfake is not None:
                return self._image_deepfake
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                model_id = settings.hf_deepfake_image_model
                local_only = self._local_only_flag()
                logger.info(f"Loading local HF visual deepfake model: {model_id} on {self.device}")
                processor = AutoImageProcessor.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model = AutoModelForImageClassification.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model.to(self.device)
                model.eval()
                self._image_deepfake = (processor, model)
                return self._image_deepfake
            except Exception as exc:
                logger.warning(f"Visual deepfake HF model unavailable ({exc}); using forensic DSP/vision pipeline.")
                self._load_errors["image_deepfake"] = "unavailable_offline_or_unloaded"
                return None

    def get_image_aigen_model(self) -> Optional[Tuple[Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._image_aigen is not None:
            return self._image_aigen
        if "image_aigen" in self._load_errors:
            return None
        with self._lock:
            if self._image_aigen is not None:
                return self._image_aigen
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                model_id = settings.hf_ai_image_model
                local_only = self._local_only_flag()
                logger.info(f"Loading local HF AI-image detector: {model_id} on {self.device}")
                processor = AutoImageProcessor.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model = AutoModelForImageClassification.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model.to(self.device)
                model.eval()
                self._image_aigen = (processor, model)
                return self._image_aigen
            except Exception as exc:
                logger.warning(f"AI-image HF model unavailable ({exc}); using forensic DSP/vision pipeline.")
                self._load_errors["image_aigen"] = "unavailable_offline_or_unloaded"
                return None

    def get_audio_deepfake_model(self) -> Optional[Tuple[Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._audio_deepfake is not None:
            return self._audio_deepfake
        if "audio_deepfake" in self._load_errors:
            return None
        with self._lock:
            if self._audio_deepfake is not None:
                return self._audio_deepfake
            try:
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

                model_id = settings.hf_audio_deepfake_model
                local_only = self._local_only_flag()
                logger.info(f"Loading local HF audio deepfake detector: {model_id} on {self.device}")
                extractor = AutoFeatureExtractor.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model = AutoModelForAudioClassification.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model.to(self.device)
                model.eval()
                self._audio_deepfake = (extractor, model)
                return self._audio_deepfake
            except Exception as exc:
                logger.warning(f"Audio HF model unavailable ({exc}); using acoustic spectral pipeline.")
                self._load_errors["audio_deepfake"] = "unavailable_offline_or_unloaded"
                return None

    def get_text_ai_model(self) -> Optional[Tuple[Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._text_ai is not None:
            return self._text_ai
        if "text_ai" in self._load_errors:
            return None
        with self._lock:
            if self._text_ai is not None:
                return self._text_ai
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                model_id = settings.hf_text_ai_model
                local_only = self._local_only_flag()
                logger.info(f"Loading local HF text AI detector: {model_id} on {self.device}")
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, local_files_only=local_only, trust_remote_code=False
                )
                model.to(self.device)
                model.eval()
                self._text_ai = (tokenizer, model)
                return self._text_ai
            except Exception as exc:
                logger.warning(f"Text HF model unavailable ({exc}); using linguistic stylometry pipeline.")
                self._load_errors["text_ai"] = "unavailable_offline_or_unloaded"
                return None

    def status(self) -> Dict[str, Any]:
        return {
            "compute_device": self.device,
            "mps_available": bool(torch.backends.mps.is_available()),
            "cuda_available": bool(torch.cuda.is_available()),
            "hf_models_enabled": settings.enable_hf_models,
            "trust_remote_code": False,
            "configured_models": {
                "visual_deepfake": settings.hf_deepfake_image_model,
                "visual_ai_generator": settings.hf_ai_image_model,
                "audio_voice_clone": settings.hf_audio_deepfake_model,
                "text_ai_detector": settings.hf_text_ai_model,
            },
            "loaded": {
                "visual_deepfake": self._image_deepfake is not None,
                "visual_ai_generator": self._image_aigen is not None,
                "audio_voice_clone": self._audio_deepfake is not None,
                "text_ai_detector": self._text_ai is not None,
            },
            "load_notes": self._load_errors,
        }


registry = ModelRegistry()
