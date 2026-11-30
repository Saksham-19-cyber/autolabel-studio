"""Open-vocabulary object detection using YOLO-World (CPU-only, max 640px)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class Detection:
    """Represents a single detected object."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def area(self) -> float:
        """Bounding box area in pixels^2."""
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


# Distinct RGB palette for visualization
PALETTE: list[tuple[int, int, int]] = [
    (255, 87, 51),
    (51, 181, 229),
    (76, 175, 80),
    (255, 193, 7),
    (156, 39, 176),
    (233, 30, 99),
    (0, 150, 136),
    (255, 152, 0),
]


def parse_prompts(prompt_text: str) -> list[str]:
    """Parse comma- or newline-separated class prompts into a clean list.

    Args:
        prompt_text: Raw user text prompt, e.g. "traffic cone, helmet".

    Returns:
        Deduplicated list of non-empty class names in original order.

    Raises:
        ValueError: If no valid class names are present.
    """
    if not prompt_text or not prompt_text.strip():
        raise ValueError("Please enter at least one object prompt (e.g., 'traffic cone, helmet').")

    raw_items = [item.strip() for chunk in prompt_text.splitlines() for item in chunk.split(",")]
    seen: set[str] = set()
    prompts: list[str] = []
    for item in raw_items:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            prompts.append(item)

    if not prompts:
        raise ValueError("Please enter at least one valid non-empty object prompt.")
    return prompts


def resize_max_dim(image_rgb: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """Resize an RGB image so its longest side is at most ``max_dim`` pixels.

    Args:
        image_rgb: Input HxWx3 uint8 RGB image.
        max_dim: Maximum allowed width or height.

    Returns:
        Resized HxWx3 uint8 RGB image (or original if already within bounds).
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected a valid 3-channel RGB image array.")

    h, w = image_rgb.shape[:2]
    if max(h, w) <= max_dim:
        return image_rgb

    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def load_detector(weights: str = "yolov8s-worldv2.pt") -> Any:
    """Load the YOLO-World model on CPU (auto-downloads weights if needed).

    Args:
        weights: Model weight name or path. Defaults to ``yolov8s-worldv2.pt``.

    Returns:
        Initialized ``YOLOWorld`` model instance.
    """
    from ultralytics import YOLOWorld

    model = YOLOWorld(weights)
    return model


def ensure_classes(model: Any, prompts: list[str]) -> bool:
    """Call ``model.set_classes(prompts)`` only when the prompt tuple changes.

    Returns:
        ``True`` if ``set_classes`` was executed, ``False`` if the cached prompt
        embeddings on ``model`` were reused.
    """
    prompts_tuple = tuple(prompts)
    if getattr(model, "_autolabel_prompts", None) == prompts_tuple:
        return False
    model.set_classes(list(prompts_tuple))
    model._autolabel_prompts = prompts_tuple
    return True


def detect_objects(
    model: Any,
    image_rgb: np.ndarray,
    prompts: list[str],
    conf_threshold: float = 0.25,
    max_dim: int = 640,
) -> tuple[np.ndarray, list[Detection]]:
    """Run open-vocabulary detection on an RGB image.

    Args:
        model: Loaded ``YOLOWorld`` model.
        image_rgb: Input HxWx3 uint8 RGB image.
        prompts: List of class prompt strings.
        conf_threshold: Minimum confidence score in [0, 1].
        max_dim: Maximum image dimension for inference.

    Returns:
        Tuple of ``(resized_rgb, detections)``.
    """
    if not prompts:
        raise ValueError("Prompts list cannot be empty.")

    resized_rgb = resize_max_dim(image_rgb, max_dim=max_dim)
    # Ultralytics expects BGR numpy arrays or PIL/RGB; passing BGR avoids channel confusion
    image_bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)

    ensure_classes(model, prompts)
    results = model.predict(
        source=image_bgr,
        conf=float(conf_threshold),
        imgsz=max_dim,
        device="cpu",
        verbose=False,
    )

    detections: list[Detection] = []
    if not results:
        return resized_rgb, detections

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return resized_rgb, detections

    xyxy_arr = boxes.xyxy.cpu().numpy()
    conf_arr = boxes.conf.cpu().numpy()
    cls_arr = boxes.cls.cpu().numpy().astype(int)

    for bbox, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
        cls_name = prompts[cls_id] if 0 <= cls_id < len(prompts) else f"class_{cls_id}"
        detections.append(
            Detection(
                bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=cls_name,
            )
        )

    return resized_rgb, detections


def draw_detections(
    image_rgb: np.ndarray,
    detections: list[Detection],
    masks: list[np.ndarray] | None = None,
    alpha: float = 0.4,
) -> np.ndarray:
    """Render bounding boxes, class labels, and optional segmentation masks.

    Args:
        image_rgb: Base HxWx3 uint8 RGB image.
        detections: List of ``Detection`` objects.
        masks: Optional list of binary HxW masks aligned with ``detections``.
        alpha: Opacity of filled mask overlay.

    Returns:
        Annotated copy of ``image_rgb``.
    """
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    if masks is not None:
        overlay = canvas.copy()
        for det, mask in zip(detections, masks):
            if mask is None or mask.shape[:2] != (h, w):
                continue
            color = PALETTE[det.class_id % len(PALETTE)]
            mask_bool = mask > 0
            overlay[mask_bool] = color
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)

    for det in detections:
        color = PALETTE[det.class_id % len(PALETTE)]
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(th + 4, y1)
        cv2.rectangle(canvas, (x1, y_text - th - 4), (x1 + tw + 4, y_text + baseline), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
