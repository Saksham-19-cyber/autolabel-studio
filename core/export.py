"""Export synthetic datasets to YOLO + COCO JSON + data.yaml ZIP archives."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import cv2
import yaml

from core.synth import SyntheticSample


def build_coco_dict(
    samples: list[SyntheticSample],
    class_names: list[str],
) -> dict[str, Any]:
    """Build a COCO-format annotation dictionary with segmentation polygons.

    Args:
        samples: List of ``SyntheticSample`` objects.
        class_names: Ordered list of class names indexed by ``class_id``.

    Returns:
        Dictionary conforming to COCO object detection & segmentation schema.
    """
    categories = [
        {"id": idx, "name": name, "supercategory": "object"}
        for idx, name in enumerate(class_names)
    ]

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_idx, sample in enumerate(samples, start=1):
        h, w = sample.image_rgb.shape[:2]
        file_name = f"synth_{img_idx - 1:04d}.jpg"
        images.append(
            {
                "id": img_idx,
                "file_name": file_name,
                "width": int(w),
                "height": int(h),
            }
        )

        for obj in sample.annotations:
            x1, y1, x2, y2 = obj.bbox_xyxy
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 0.0 or bh <= 0.0 or not obj.polygons:
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": int(obj.class_id),
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(float(obj.mask_area), 2),
                    "segmentation": obj.polygons,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": "AutoLabel Studio Synthetic Dataset",
            "version": "1.0",
        },
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }


def build_data_yaml(class_names: list[str]) -> str:
    """Create a YOLOv8-compatible ``data.yaml`` string."""
    payload = {
        "path": ".",
        "train": "images",
        "val": "images",
        "nc": len(class_names),
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    return yaml.safe_dump(payload, sort_keys=False)


def export_dataset_zip(
    samples: list[SyntheticSample],
    class_names: list[str],
) -> bytes:
    """Package synthetic images, YOLO labels, COCO JSON, and data.yaml into a ZIP buffer.

    Args:
        samples: List of ``SyntheticSample`` instances.
        class_names: Ordered list of class names.

    Returns:
        Raw bytes of the ZIP archive.
    """
    if not samples:
        raise ValueError("No synthetic samples available to export.")

    coco_dict = build_coco_dict(samples, class_names)
    data_yaml_str = build_data_yaml(class_names)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, sample in enumerate(samples):
            stem = f"synth_{idx:04d}"
            bgr = cv2.cvtColor(sample.image_rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"Failed to encode image {stem}.jpg")
            zf.writestr(f"images/{stem}.jpg", encoded.tobytes())

            yolo_lines = []
            for obj in sample.annotations:
                cx, cy, bw, bh = obj.yolo_box
                yolo_lines.append(f"{obj.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            zf.writestr(f"labels/{stem}.txt", "\n".join(yolo_lines))

        zf.writestr("annotations.json", json.dumps(coco_dict, indent=2))
        zf.writestr("data.yaml", data_yaml_str)

    buf.seek(0)
    return buf.getvalue()
