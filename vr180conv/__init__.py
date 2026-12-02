"""Convert flat photos into side-by-side VR180 stereo images."""

import os
from pathlib import Path

# Keep downloaded models inside the project (models/hf) instead of the user's home folder.
# huggingface_hub reads HF_HOME when it is imported, so this must run before any model import.
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
# Windows without developer mode cannot create symlinks; the cache still works, so silence the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from .pipeline import ConvertParams, ConvertResult, convert, load_image  # noqa: E402

__all__ = ["ConvertParams", "ConvertResult", "convert", "load_image"]
