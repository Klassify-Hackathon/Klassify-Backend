"""
Deprecated stub — kept so existing imports keep working.

The real implementation lives in the section modules:
  - Image section: app/api/Deep_Fake_img.py   (route: POST /deepfake_img)
  - Video section: app/api/Deep_Fake_Video.py (route: POST /deepfake_video)
  - Shared model engine: app/api/Deep_Fake_model.py

All sections share one lazily-loaded Hugging Face classifier,
`dima806/deepfake_vs_real_image_detection`, through
`app.detectors.model_registry` — the model is NOT loaded at import time and
is never loaded twice per process.
"""

from app.api.Deep_Fake_img import analyze_image_bytes  # noqa: F401
from app.api.Deep_Fake_model import (  # noqa: F401
    DeepfakeImageClassifier,
    get_classifier,
)
from app.api.Deep_Fake_Video import analyze_video_bytes  # noqa: F401
