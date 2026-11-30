"""Shared helpers and leak-free COCO128 splits for AutoLabel Studio experiments."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import psutil
import torch
import ultralytics

from core.demo_data import ensure_coco128, load_rgb_image
from core.detector import detect_objects, load_detector
from core.segmenter import load_segmenter, segment_boxes_with_flags
from core.synth import Cutout, extract_cutouts

TARGET_CLASSES = ["person", "car", "cup", "chair", "bowl"]
COCO_TO_LOCAL: dict[int, int] = {
    0: 0,   # person
    2: 1,   # car
    41: 2,  # cup
    56: 3,  # chair
    45: 4,  # bowl
}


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


def get_coco128_splits(num_source_images: int = 32) -> dict[str, Any]:
    """Partition COCO128 into disjoint source, real_train, real_val, and clean_bg sets."""
    images_dir = ensure_coco128()
    labels_dir = images_dir.parent.parent / "labels" / "train2017"

    with_target: list[Path] = []
    without_target: list[Path] = []

    for img_p in sorted(images_dir.glob("*.jpg")):
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        has_target = False
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts and int(parts[0]) in COCO_TO_LOCAL:
                    has_target = True
                    break
        if has_target:
            with_target.append(img_p)
        else:
            without_target.append(img_p)

    source_imgs = with_target[:num_source_images]
    remaining_target = with_target[num_source_images:]
    real_train_imgs = [p for i, p in enumerate(remaining_target) if i % 2 == 0]
    real_val_imgs = [p for i, p in enumerate(remaining_target) if i % 2 == 1]

    # Disjointness assertions
    src_names = {p.name for p in source_imgs}
    rt_names = {p.name for p in real_train_imgs}
    rv_names = {p.name for p in real_val_imgs}
    bg_names = {p.name for p in without_target}

    assert src_names.isdisjoint(rv_names), "Leakage: source images in val!"
    assert rt_names.isdisjoint(rv_names), "Leakage: real_train in val!"
    assert bg_names.isdisjoint(rv_names), "Leakage: clean_bg in val!"
    assert bg_names.isdisjoint(src_names), "Leakage: clean_bg in source!"

    return {
        "images_dir": images_dir,
        "labels_dir": labels_dir,
        "source_imgs": source_imgs,
        "real_train_imgs": real_train_imgs,
        "real_val_imgs": real_val_imgs,
        "clean_bg_imgs": without_target,
    }


def prepare_large_cutout_pool(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    conf_threshold: float = 0.25,
    num_source_images: int = 32,
) -> dict[str, Any]:
    """Extract 60+ distinct cutouts from >=30 COCO128 source images + clean backgrounds."""
    splits = get_coco128_splits(num_source_images=num_source_images)
    if detector_model is None:
        detector_model = load_detector("yolov8s-worldv2.pt")
    if segmenter_model is None:
        segmenter_model = load_segmenter("FastSAM-s.pt")

    source_records: list[dict[str, Any]] = []
    all_cutouts: list[Cutout] = []
    next_cid = 0

    for img_p in splits["source_imgs"]:
        rgb = load_rgb_image(img_p)
        res_rgb, dets = detect_objects(
            detector_model,
            rgb,
            prompts=TARGET_CLASSES,
            conf_threshold=conf_threshold,
            max_dim=640,
        )
        masks, fb_flags = segment_boxes_with_flags(segmenter_model, res_rgb, dets, imgsz=640)
        cutouts = extract_cutouts(
            res_rgb,
            dets,
            masks,
            fallback_flags=fb_flags,
            source_image_id=img_p.name,
            start_cutout_id=next_cid,
        )
        next_cid += len(cutouts)
        all_cutouts.extend(cutouts)
        source_records.append(
            {
                "filename": img_p.name,
                "prompts": TARGET_CLASSES,
                "source_rgb": res_rgb,
                "detections": dets,
                "masks": masks,
                "fallback_flags": fb_flags,
                "cutouts": cutouts,
            }
        )

    clean_backgrounds = [load_rgb_image(p) for p in splits["clean_bg_imgs"]]
    return {
        "detector": detector_model,
        "segmenter": segmenter_model,
        "prompts": TARGET_CLASSES,
        "splits": splits,
        "source_records": source_records,
        "all_cutouts": all_cutouts,
        "clean_backgrounds": clean_backgrounds,
    }


# Keep backward-compatible helper for any existing imports
EXPERIMENT_CASES: list[dict[str, Any]] = [
    {"name": "food_bowls", "filename": "000000000009.jpg", "prompts": ["bowl", "broccoli", "orange"]},
    {"name": "umbrella_person", "filename": "000000000036.jpg", "prompts": ["person", "umbrella"]},
    {"name": "horse_person", "filename": "000000000049.jpg", "prompts": ["horse", "person"]},
]


def prepare_cutouts_for_cases(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    conf_threshold: float = 0.25,
) -> tuple[Any, Any, list[dict[str, Any]], list[Any]]:
    """Legacy 3-case helper (kept for quick qualitative/benchmark scripts)."""
    images_dir = ensure_coco128()
    if detector_model is None:
        detector_model = load_detector("yolov8s-worldv2.pt")
    if segmenter_model is None:
        segmenter_model = load_segmenter("FastSAM-s.pt")

    splits = get_coco128_splits(num_source_images=32)
    backgrounds = [load_rgb_image(p) for p in splits["clean_bg_imgs"][:30]]
    prepared: list[dict[str, Any]] = []

    for case in EXPERIMENT_CASES:
        img_path = images_dir / case["filename"]
        rgb = load_rgb_image(img_path)
        res_rgb, dets = detect_objects(
            detector_model, rgb, prompts=case["prompts"], conf_threshold=conf_threshold, max_dim=640
        )
        masks, fallback_flags = segment_boxes_with_flags(segmenter_model, res_rgb, dets, imgsz=640)
        cutouts = extract_cutouts(
            res_rgb, dets, masks, fallback_flags=fallback_flags, source_image_id=img_path.name
        )
        prepared.append(
            {
                "name": case["name"],
                "filename": img_path.name,
                "prompts": case["prompts"],
                "source_rgb": res_rgb,
                "detections": dets,
                "masks": masks,
                "fallback_flags": fallback_flags,
                "cutouts": cutouts,
            }
        )

    return detector_model, segmenter_model, prepared, backgrounds
