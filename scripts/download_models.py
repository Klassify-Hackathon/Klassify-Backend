#!/usr/bin/env python3
"""
Pre-downloads all 4 local Hugging Face models into the local Hugging Face cache
so that KLASSIFY Backend runs 100% offline with zero cold-start latency during demos.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.detectors.model_registry import registry


def main() -> None:
    print(f"🛡️  KLASSIFY Local Model Downloader (Device: {registry.device.upper()})")
    print("-" * 65)

    print(f"1/4 Downloading Visual Deepfake ViT: {settings.hf_deepfake_image_model} ...")
    registry.get_image_deepfake_model()

    print(f"2/4 Downloading Visual AI-Generator Detector: {settings.hf_ai_image_model} ...")
    registry.get_image_aigen_model()

    print(f"3/4 Downloading Audio Voice-Clone Wav2Vec2: {settings.hf_audio_deepfake_model} ...")
    registry.get_audio_deepfake_model()

    print(f"4/4 Downloading Text AI-Authorship RoBERTa: {settings.hf_text_ai_model} ...")
    registry.get_text_ai_model()

    print("-" * 65)
    print("✅ Status Summary:")
    for k, v in registry.status()["loaded"].items():
        print(f"   • {k}: {'LOADED' if v else 'FALLBACK (DSP/Forensic)'}")


if __name__ == "__main__":
    main()

