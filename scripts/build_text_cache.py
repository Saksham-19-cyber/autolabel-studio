"""Precompute and save CLIP text embeddings for the 80 COCO classes (for CLIP-free FAST MODE)."""

from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLOWorld

COCO_80_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def main() -> None:
    weights_path = Path("models/yolov8s-worldv2.pt")
    if not weights_path.exists():
        weights_path = Path("yolov8s-worldv2.pt")

    model = YOLOWorld(str(weights_path))
    model.set_classes(COCO_80_CLASSES)
    txt_feats = model.model.txt_feats.detach().cpu()

    out_path = Path("assets/coco80_text_cache.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classes": COCO_80_CLASSES,
            "txt_feats": txt_feats,
        },
        out_path,
    )
    print(f"Saved {len(COCO_80_CLASSES)} class embeddings {tuple(txt_feats.shape)} to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
