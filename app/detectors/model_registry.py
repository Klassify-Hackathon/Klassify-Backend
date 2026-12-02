import logging
import socket
import threading
from typing import Any, Dict, Optional, Tuple

import torch
from app.config import (
    AUDIO_MODEL_ID,
    IMAGE_AI_MODEL_ID,
    IMAGE_FORENSICS_MODEL_ID,
    IMAGE_MODEL_ID,
    settings,
)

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
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
        return False


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device: str = resolve_device()
        self._image_deepfake: Optional[Tuple[Any, Any]] = None
        self._image_forensics: Optional[Tuple[Any, Any, Any]] = None
        self._image_ai: Optional[Tuple[Any, Any]] = None
        self._audio_deepfake: Optional[Tuple[Any, Any]] = None
        self._text_ai: Optional[Tuple[Any, Any]] = None
        self._load_errors: Dict[str, str] = {}

    def _local_only_flag(self) -> bool:
        return not _hf_hub_reachable()

    def get_image_forensics_model(self, allow_download: bool = False) -> Optional[Tuple[Any, Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._image_forensics is not None:
            return self._image_forensics
        if "image_forensics" in self._load_errors:
            return None
        with self._lock:
            if self._image_forensics is not None:
                return self._image_forensics
            try:
                from transformers import ViTForImageClassification, ViTImageProcessor

                model_id = settings.hf_forensics_image_model
                logger.info(f"Loading local HF visual forensics model: {model_id} on {self.device}")
                try:
                    proc_default = ViTImageProcessor.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                    proc_native = ViTImageProcessor.from_pretrained(
                        model_id,
                        local_files_only=True,
                        trust_remote_code=False,
                        do_resize=False,
                        do_center_crop=False,
                    )
                    model = ViTForImageClassification.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                except Exception:
                    if not allow_download or self._local_only_flag():
                        raise
                    proc_default = ViTImageProcessor.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                    proc_native = ViTImageProcessor.from_pretrained(
                        model_id,
                        local_files_only=False,
                        trust_remote_code=False,
                        do_resize=False,
                        do_center_crop=False,
                    )
                    model = ViTForImageClassification.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                model.to(self.device)
                model.eval()
                self._image_forensics = (proc_default, proc_native, model)
                return self._image_forensics
            except Exception as exc:
                logger.warning(f"Visual forensics HF model unavailable ({exc}); using fallback pipeline.")
                self._load_errors["image_forensics"] = "unavailable_offline_or_unloaded"
                return None

    def get_image_ai_model(self, allow_download: bool = False) -> Optional[Tuple[Any, Any]]:
        if not settings.enable_hf_models:
            return None
        if self._image_ai is not None:
            return self._image_ai
        if "image_ai" in self._load_errors:
            return None
        with self._lock:
            if self._image_ai is not None:
                return self._image_ai
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                model_id = settings.hf_ai_image_model
                logger.info(f"Loading local HF AI-image model: {model_id} on {self.device}")
                try:
                    processor = AutoImageProcessor.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                except Exception:
                    if not allow_download or self._local_only_flag():
                        raise
                    processor = AutoImageProcessor.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                model.to(self.device)
                model.eval()
                self._image_ai = (processor, model)
                return self._image_ai
            except Exception as exc:
                logger.warning(f"AI-image HF model unavailable ({exc}); continuing without secondary vision model.")
                self._load_errors["image_ai"] = "unavailable_offline_or_unloaded"
                return None

    def get_image_deepfake_model(self, allow_download: bool = False) -> Optional[Tuple[Any, Any]]:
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

                model_id = IMAGE_MODEL_ID
                logger.info(f"Loading local HF visual deepfake model: {model_id} on {self.device}")
                try:
                    processor = AutoImageProcessor.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                except Exception:
                    if not allow_download or self._local_only_flag():
                        raise
                    processor = AutoImageProcessor.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                model.to(self.device)
                model.eval()
                self._image_deepfake = (processor, model)
                return self._image_deepfake
            except Exception as exc:
                logger.warning(f"Visual deepfake HF model unavailable ({exc}); using forensic DSP/vision pipeline.")
                self._load_errors["image_deepfake"] = "unavailable_offline_or_unloaded"
                return None

    def get_audio_deepfake_model(self, allow_download: bool = False) -> Optional[Tuple[Any, Any]]:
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

                model_id = AUDIO_MODEL_ID
                logger.info(f"Loading local HF audio deepfake detector: {model_id} on {self.device}")
                try:
                    extractor = AutoFeatureExtractor.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                    model = AutoModelForAudioClassification.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                except Exception:
                    if not allow_download or self._local_only_flag():
                        raise
                    extractor = AutoFeatureExtractor.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                    model = AutoModelForAudioClassification.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                model.to(self.device)
                model.eval()
                self._audio_deepfake = (extractor, model)
                return self._audio_deepfake
            except Exception as exc:
                logger.warning(f"Audio HF model unavailable ({exc}); using acoustic spectral pipeline.")
                self._load_errors["audio_deepfake"] = "unavailable_offline_or_unloaded"
                return None

    def get_text_ai_model(self, allow_download: bool = False) -> Optional[Tuple[Any, Any]]:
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
                logger.info(f"Loading local HF text AI detector: {model_id} on {self.device}")
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                    model = AutoModelForSequenceClassification.from_pretrained(
                        model_id, local_files_only=True, trust_remote_code=False
                    )
                except Exception:
                    if not allow_download or self._local_only_flag():
                        raise
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
                    )
                    model = AutoModelForSequenceClassification.from_pretrained(
                        model_id, local_files_only=False, trust_remote_code=False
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
                "IMAGE_MODEL_ID": IMAGE_MODEL_ID,
                "IMAGE_FORENSICS_MODEL_ID": IMAGE_FORENSICS_MODEL_ID,
                "IMAGE_AI_MODEL_ID": IMAGE_AI_MODEL_ID,
                "AUDIO_MODEL_ID": AUDIO_MODEL_ID,
                "visual_deepfake": IMAGE_MODEL_ID,
                "visual_forensics": settings.hf_forensics_image_model,
                "visual_ai": settings.hf_ai_image_model,
                "audio_voice_clone": AUDIO_MODEL_ID,
            },
            "loaded": {
                "visual_forensics": self._image_forensics is not None,
                "visual_ai": self._image_ai is not None,
                "visual_deepfake": self._image_deepfake is not None,
                "audio_voice_clone": self._audio_deepfake is not None,
            },
            "load_notes": self._load_errors,
        }


registry = ModelRegistry()
