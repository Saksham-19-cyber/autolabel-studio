"""Automatic download and caching of public demo images and backgrounds (COCO128)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests

COCO128_URL = "https://ultralytics.com/assets/coco128.zip"
DEFAULT_CACHE_DIR = Path("demo_cache")


def ensure_coco128(cache_dir: Path | str = DEFAULT_CACHE_DIR, timeout: int = 60) -> Path:
    """Download and extract COCO128 if not already cached locally.

    Args:
        cache_dir: Directory where ``coco128/`` will be stored.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the ``coco128/images/train2017`` directory.
    """
    cache_path = Path(cache_dir)
    images_dir = cache_path / "coco128" / "images" / "train2017"
    if images_dir.exists() and any(images_dir.glob("*.jpg")):
        return images_dir

    cache_path.mkdir(parents=True, exist_ok=True)
    resp = requests.get(COCO128_URL, timeout=timeout)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(cache_path)

    if not images_dir.exists():
        raise FileNotFoundError(f"Expected COCO128 images at {images_dir} after extraction.")
    return images_dir


def list_demo_images(cache_dir: Path | str = DEFAULT_CACHE_DIR, limit: int = 20) -> list[Path]:
    """Return sorted list of cached COCO128 demo image paths (downloading if needed)."""
    images_dir = ensure_coco128(cache_dir=cache_dir)
    imgs = sorted(images_dir.glob("*.jpg"))
    return imgs[:limit] if limit > 0 else imgs


def load_rgb_image(path: Path | str) -> np.ndarray:
    """Load an image file as an HxWx3 uint8 RGB numpy array."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image from {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def get_background_pool(
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    max_count: int = 30,
) -> list[np.ndarray]:
    """Load a pool of diverse background RGB images from COCO128 (or procedural fallback)."""
    try:
        images_dir = ensure_coco128(cache_dir=cache_dir)
        paths = sorted(images_dir.glob("*.jpg"))
        # Use tail of COCO128 as backgrounds so they don't overlap with first demo picks
        bg_paths = paths[-max_count:] if len(paths) > max_count else paths
        bgs = []
        for p in bg_paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                bgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if bgs:
            return bgs
    except Exception:
        pass

    # Offline procedural fallback
    rng = np.random.default_rng(42)
    fallbacks: list[np.ndarray] = []
    for _ in range(6):
        h, w = 480, 640
        c1 = rng.integers(40, 210, size=3, dtype=np.uint8)
        c2 = rng.integers(40, 210, size=3, dtype=np.uint8)
        grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = (c1[None, None, :] * (1.0 - grad) + c2[None, None, :] * grad).astype(np.uint8)
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
        fallbacks.append(bg)
    return fallbacks
