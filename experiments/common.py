"""Shared helpers for headless AutoLabel Studio experiments."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import psutil
import torch
import ultralytics

from core.demo_data import ensure_coco128, get_background_pool, load_rgb_image
from core.detector import detect_objects, load_detector
from core.segmenter import load_segmenter, segment_boxes
from core.synth import Cutout, extract_cutouts

# 3 distinct COCO128 images & open-vocabulary prompts
EXPERIMENT_CASES: list[dict[str, Any]] = [
    {
        "name": "food_bowls",
        "filename": "000000000009.jpg",
        "prompts": ["bowl", "broccoli", "orange"],
    },
    {
        "name": "umbrella_person",
        "filename": "000000000036.jpg",
        "prompts": ["person", "umbrella"],
    },
    {
        "name": "street_bus",
        "filename": "000000000049.jpg",
        "prompts": ["horse", "person"],
    },
]


def get_machine_specs() -> dict[str, Any]:
    """Capture actual CPU, RAM, OS, and library versions for benchmark reporting."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
    }


def prepare_cutouts_for_cases(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    conf_threshold: float = 0.25,
) -> tuple[Any, Any, list[dict[str, Any]], list[Any]]:
    """Download COCO128, run detection+segmentation on each case, and return cutouts."""
    images_dir = ensure_coco128()
    if detector_model is None:
        detector_model = load_detector("yolov8s-worldv2.pt")
    if segmenter_model is None:
        segmenter_model = load_segmenter("FastSAM-s.pt")

    backgrounds = get_background_pool(max_count=30)
    prepared: list[dict[str, Any]] = []

    for case in EXPERIMENT_CASES:
        img_path = images_dir / case["filename"]
        if not img_path.exists():
            # Fallback to deterministic index if specific filename is absent
            all_imgs = sorted(images_dir.glob("*.jpg"))
            img_path = all_imgs[0]

        rgb = load_rgb_image(img_path)
        res_rgb, dets = detect_objects(
            detector_model,
            rgb,
            prompts=case["prompts"],
            conf_threshold=conf_threshold,
            max_dim=640,
        )
        masks = segment_boxes(segmenter_model, res_rgb, dets, imgsz=640)
        cutouts: list[Cutout] = extract_cutouts(res_rgb, dets, masks)
        prepared.append(
            {
                "name": case["name"],
                "filename": img_path.name,
                "prompts": case["prompts"],
                "source_rgb": res_rgb,
                "detections": dets,
                "masks": masks,
                "cutouts": cutouts,
            }
        )

    return detector_model, segmenter_model, prepared, backgrounds
