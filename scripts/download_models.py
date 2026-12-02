import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import AUDIO_MODEL_ID, IMAGE_AI_MODEL_ID, IMAGE_FORENSICS_MODEL_ID, IMAGE_MODEL_ID
from app.detectors.model_registry import registry


def main() -> None:
    print(f"KLASSIFY Local Model Downloader (Device: {registry.device.upper()})")
    print("-" * 65)

    print(f"1/4 Downloading IMAGE_FORENSICS_MODEL_ID: {IMAGE_FORENSICS_MODEL_ID} ...")
    registry.get_image_forensics_model(allow_download=True)

    print(f"2/4 Downloading IMAGE_AI_MODEL_ID: {IMAGE_AI_MODEL_ID} ...")
    registry.get_image_ai_model(allow_download=True)

    print(f"3/4 Downloading IMAGE_MODEL_ID: {IMAGE_MODEL_ID} ...")
    registry.get_image_deepfake_model(allow_download=True)

    print(f"4/4 Downloading AUDIO_MODEL_ID: {AUDIO_MODEL_ID} ...")
    registry.get_audio_deepfake_model(allow_download=True)

    print("-" * 65)
    print("Status Summary:")
    for k, v in registry.status()["loaded"].items():
        print(f"  {k}: {'LOADED' if v else 'FALLBACK (DSP/Forensic)'}")


if __name__ == "__main__":
    main()
