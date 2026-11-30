"""Unit tests for AutoLabel Studio core geometry, synthesis, metrics, and export."""

from __future__ import annotations

import io
import json
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from core.detector import ensure_classes, parse_prompts, resize_max_dim
from core.export import build_coco_dict, export_dataset_zip
from core.metrics import bootstrap_recall_ci, compute_dataset_stats
from core.segmenter import bbox_to_yolo, mask_to_bbox, mask_to_polygons
from core.synth import Cutout, compute_box_iou, generate_synthetic_image


def test_mask_to_polygon_conversion() -> None:
    """Binary masks should convert to valid COCO polygons with >= 6 coords."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (40, 50), (140, 150), 255, -1)

    polygons = mask_to_polygons(mask)
    assert len(polygons) == 1
    poly = polygons[0]
    assert len(poly) >= 6
    assert len(poly) % 2 == 0
    xs = poly[0::2]
    ys = poly[1::2]
    assert min(xs) >= 39.0 and max(xs) <= 141.0
    assert min(ys) >= 49.0 and max(ys) <= 151.0


def test_mask_to_polygon_ignores_tiny_noise() -> None:
    """Tiny isolated noise pixels below min_area should be filtered out."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:12, 10:12] = 255  # 4 px^2 < 16 min_area
    assert mask_to_polygons(mask, min_area=16.0) == []


def test_yolo_labels_match_transformed_masks() -> None:
    """YOLO normalized boxes must match the bounding box of transformed polygons/masks."""
    crop_rgb = np.full((60, 80, 3), 200, dtype=np.uint8)
    crop_mask = np.zeros((60, 80), dtype=np.uint8)
    cv2.ellipse(crop_mask, (40, 30), (30, 20), 0, 0, 360, 255, -1)
    cutout = Cutout(crop_rgb=crop_rgb, crop_mask=crop_mask, class_id=0, class_name="helmet")

    bg = np.full((320, 480, 3), 80, dtype=np.uint8)
    sample = generate_synthetic_image(
        cutouts=[cutout],
        background_rgb=bg,
        blend_mode="alpha",
        aug_strength="high",
        objects_per_image=(2, 2),
        max_overlap_iou=0.2,
        seed=123,
    )

    h, w = sample.image_rgb.shape[:2]
    assert len(sample.annotations) >= 1
    for obj in sample.annotations:
        # Recompute tight box from the stored COCO polygons
        all_xs = [x for poly in obj.polygons for x in poly[0::2]]
        all_ys = [y for poly in obj.polygons for y in poly[1::2]]
        poly_x1, poly_x2 = min(all_xs), max(all_xs)
        poly_y1, poly_y2 = min(all_ys), max(all_ys)

        cx, cy, bw, bh = obj.yolo_box
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0
        assert 0.0 < bw <= 1.0
        assert 0.0 < bh <= 1.0

        yolo_x1 = (cx - bw / 2.0) * w
        yolo_x2 = (cx + bw / 2.0) * w
        yolo_y1 = (cy - bh / 2.0) * h
        yolo_y2 = (cy + bh / 2.0) * h

        # Transformed mask bbox and polygon bbox should agree within 3 pixels
        assert abs(yolo_x1 - poly_x1) <= 3.0
        assert abs(yolo_x2 - poly_x2) <= 3.0
        assert abs(yolo_y1 - poly_y1) <= 3.0
        assert abs(yolo_y2 - poly_y2) <= 3.0


def test_no_overlap_beyond_threshold() -> None:
    """Placed objects on the same canvas must never exceed max_overlap_iou."""
    crop_rgb = np.full((70, 70, 3), 180, dtype=np.uint8)
    crop_mask = np.zeros((70, 70), dtype=np.uint8)
    cv2.circle(crop_mask, (35, 35), 30, 255, -1)
    cutout = Cutout(crop_rgb=crop_rgb, crop_mask=crop_mask, class_id=0, class_name="cone")

    bg = np.full((400, 400, 3), 50, dtype=np.uint8)
    threshold = 0.15

    for seed in range(10):
        sample = generate_synthetic_image(
            cutouts=[cutout],
            background_rgb=bg,
            blend_mode="alpha",
            aug_strength="medium",
            objects_per_image=(4, 5),
            max_overlap_iou=threshold,
            seed=seed,
        )
        objs = sample.annotations
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                iou = compute_box_iou(objs[i].bbox_xyxy, objs[j].bbox_xyxy)
                assert iou <= threshold + 1e-6


def test_coco_json_validity_and_zip_export() -> None:
    """Exported ZIP must contain valid COCO JSON, YOLO labels, images, and data.yaml."""
    crop_rgb = np.full((50, 50, 3), 220, dtype=np.uint8)
    crop_mask = np.zeros((50, 50), dtype=np.uint8)
    cv2.rectangle(crop_mask, (5, 5), (45, 45), 255, -1)
    cutout = Cutout(crop_rgb=crop_rgb, crop_mask=crop_mask, class_id=1, class_name="vest")

    bg = np.full((300, 400, 3), 60, dtype=np.uint8)
    sample = generate_synthetic_image(
        cutouts=[cutout],
        background_rgb=bg,
        blend_mode="poisson",
        aug_strength="low",
        objects_per_image=(2, 2),
        seed=7,
    )

    class_names = ["helmet", "vest"]
    coco = build_coco_dict([sample], class_names=class_names)
    assert set(["images", "annotations", "categories"]).issubset(coco.keys())
    assert len(coco["images"]) == 1
    assert len(coco["categories"]) == 2
    assert len(coco["annotations"]) == len(sample.annotations)

    for ann in coco["annotations"]:
        assert ann["iscrowd"] == 0
        assert ann["category_id"] == 1
        assert len(ann["bbox"]) == 4
        assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
        assert ann["area"] > 0
        assert len(ann["segmentation"]) >= 1
        assert len(ann["segmentation"][0]) >= 6

    zip_bytes = export_dataset_zip([sample], class_names=class_names)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "images/synth_0000.jpg" in names
        assert "labels/synth_0000.txt" in names
        assert "annotations.json" in names
        assert "data.yaml" in names

        parsed_coco = json.loads(zf.read("annotations.json").decode("utf-8"))
        assert len(parsed_coco["annotations"]) == len(sample.annotations)

        parsed_yaml = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
        assert parsed_yaml["nc"] == 2
        assert parsed_yaml["names"][1] == "vest"


def test_prompts_and_resize_and_metrics() -> None:
    """Verify prompt parsing, 640px resizing, and quality stats computation."""
    assert parse_prompts("cone, helmet, Cone") == ["cone", "helmet"]
    with pytest.raises(ValueError):
        parse_prompts("   ,  ")

    big = np.zeros((1000, 2000, 3), dtype=np.uint8)
    resized = resize_max_dim(big, max_dim=640)
    assert max(resized.shape[:2]) == 640
    assert resized.shape[:2] == (320, 640)

    assert bbox_to_yolo((0, 0, 100, 50), img_w=200, img_h=100) == (0.25, 0.25, 0.5, 0.5)
    assert mask_to_bbox(np.zeros((10, 10), dtype=np.uint8)) is None

    crop_rgb = np.full((40, 40, 3), 240, dtype=np.uint8)
    crop_mask = np.full((40, 40), 255, dtype=np.uint8)
    cutout = Cutout(crop_rgb=crop_rgb, crop_mask=crop_mask, class_id=0, class_name="box")
    bg = np.full((240, 320, 3), 20, dtype=np.uint8)
    s = generate_synthetic_image([cutout], bg, blend_mode="alpha", objects_per_image=(1, 1), seed=1)
    stats = compute_dataset_stats([s])
    assert stats["num_images"] == 1
    assert stats["total_objects"] == 1


def test_ensure_classes_caching_and_bootstrap_ci_and_scale_cap() -> None:
    """Verify set_classes caching, bootstrap 95% CI, and realistic placement area cap."""

    class DummyModel:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def set_classes(self, prompts: list[str]) -> None:
            self.calls.append(list(prompts))

    m = DummyModel()
    assert ensure_classes(m, ["bowl", "orange"]) is True
    assert ensure_classes(m, ["bowl", "orange"]) is False
    assert ensure_classes(m, ["person", "umbrella"]) is True
    assert len(m.calls) == 2

    low, high = bootstrap_recall_ci([1, 0, 1, 1, 0, 1], [2, 2, 2, 2, 2, 2], n_resamples=500, seed=42)
    assert 0.0 <= low <= high <= 1.0

    # Oversized cutout (300x300 on 400x400 canvas) must be capped by max_area_frac=0.08
    big_rgb = np.full((300, 300, 3), 200, dtype=np.uint8)
    big_mask = np.full((300, 300), 255, dtype=np.uint8)
    big_cutout = Cutout(crop_rgb=big_rgb, crop_mask=big_mask, class_id=0, class_name="big")
    bg = np.full((400, 400, 3), 40, dtype=np.uint8)
    s = generate_synthetic_image([big_cutout], bg, blend_mode="alpha", objects_per_image=(1, 1), seed=9)
    assert len(s.annotations) == 1
    _, _, bw, bh = s.annotations[0].yolo_box
    assert bw * bh <= 0.12
    assert s.annotations[0].interior_lab_shift >= 0.0
