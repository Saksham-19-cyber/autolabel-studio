"""Box-prompted instance segmentation using FastSAM and mask-to-polygon utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.detector import Detection

DEFAULT_SEGMENTER_WEIGHTS = "models/FastSAM-s.pt"


def load_segmenter(weights: str = DEFAULT_SEGMENTER_WEIGHTS) -> Any:
    """Load the FastSAM segmentation model on CPU from local weights path."""
    from ultralytics import FastSAM

    w_path = Path(weights)
    if not w_path.exists() and w_path.name == "FastSAM-s.pt" and Path("FastSAM-s.pt").exists():
        w_path = Path("FastSAM-s.pt")
    return FastSAM(str(w_path))


def _box_mask_iou(box_xyxy: tuple[float, float, float, float], mask: np.ndarray) -> float:
    """Compute IoU between a bounding box and a binary mask."""
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    box_area = float((x2 - x1) * (y2 - y1))
    mask_bool = mask > 0
    mask_area = float(np.count_nonzero(mask_bool))
    if mask_area == 0.0:
        return 0.0

    inter = float(np.count_nonzero(mask_bool[y1:y2, x1:x2]))
    union = box_area + mask_area - inter
    return inter / union if union > 0 else 0.0


def _clip_mask_to_box(
    mask: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    pad: int = 4,
) -> np.ndarray:
    """Zero out mask pixels far outside the prompted bounding box."""
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    clipped = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        clipped[y1:y2, x1:x2] = (mask[y1:y2, x1:x2] > 0).astype(np.uint8) * 255
    return clipped


def _fallback_box_mask(h: int, w: int, box_xyxy: tuple[float, float, float, float]) -> np.ndarray:
    """Create an elliptical fallback mask inside a bounding box if FastSAM yields none."""
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 > x1 and y2 > y1:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(1, (x2 - x1) // 2)
        ry = max(1, (y2 - y1) // 2)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def segment_boxes_with_flags(
    model: Any,
    image_rgb: np.ndarray,
    detections: list[Detection],
    imgsz: int = 640,
) -> tuple[list[np.ndarray], list[bool]]:
    """Convert each detected bounding box into a binary mask and report fallback usage.

    Returns:
        Tuple of ``(masks, is_fallback_flags)`` where ``True`` means the elliptical
        fallback mask was used instead of a FastSAM mask.
    """
    if not detections:
        return [], []

    h, w = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    bboxes = [list(d.bbox_xyxy) for d in detections]

    candidate_masks: list[np.ndarray] = []
    try:
        results = model.predict(
            source=image_bgr,
            bboxes=bboxes,
            device="cpu",
            retina_masks=True,
            imgsz=imgsz,
            conf=0.25,
            iou=0.9,
            verbose=False,
        )
        if results and results[0].masks is not None:
            raw_masks = results[0].masks.data.cpu().numpy()
            for m in raw_masks:
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                candidate_masks.append((m > 0.5).astype(np.uint8) * 255)
    except Exception:
        candidate_masks = []

    output_masks: list[np.ndarray] = []
    is_fallback: list[bool] = []
    for det in detections:
        best_mask: np.ndarray | None = None
        best_iou = 0.05  # minimum overlap to accept a candidate mask
        for cm in candidate_masks:
            iou = _box_mask_iou(det.bbox_xyxy, cm)
            if iou > best_iou:
                best_iou = iou
                best_mask = cm

        if best_mask is not None:
            clipped = _clip_mask_to_box(best_mask, det.bbox_xyxy)
            if np.count_nonzero(clipped) > 0:
                output_masks.append(clipped)
                is_fallback.append(False)
                continue

        output_masks.append(_fallback_box_mask(h, w, det.bbox_xyxy))
        is_fallback.append(True)

    return output_masks, is_fallback


def segment_boxes(
    model: Any,
    image_rgb: np.ndarray,
    detections: list[Detection],
    imgsz: int = 640,
) -> list[np.ndarray]:
    """Convert each detected bounding box into a binary pixel mask using FastSAM."""
    masks, _ = segment_boxes_with_flags(model, image_rgb, detections, imgsz=imgsz)
    return masks


def mask_to_polygons(
    mask: np.ndarray,
    epsilon_frac: float = 0.004,
    min_area: float = 16.0,
) -> list[list[float]]:
    """Convert a binary mask into COCO-style polygon coordinate lists.

    Args:
        mask: 2D binary mask (H, W) where non-zero pixels are foreground.
        epsilon_frac: Contour approximation factor relative to perimeter.
        min_area: Minimum contour area in pixels^2 to keep.

    Returns:
        List of polygons, each a flat list ``[x1, y1, x2, y2, ...]`` with >= 6 coords.
    """
    if mask is None or mask.ndim != 2:
        raise ValueError("Expected a 2D binary mask.")

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: list[list[float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        if epsilon_frac > 0:
            peri = cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, epsilon_frac * peri, True)
        if len(cnt) < 3:
            continue
        flat = cnt.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])

    return polygons


def mask_to_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Compute tight ``(x1, y1, x2, y2)`` bounding box of non-zero pixels in a mask.

    Args:
        mask: 2D binary mask (H, W).

    Returns:
        ``(x1, y1, x2, y2)`` float tuple, or ``None`` if mask is empty.
    """
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    return (x1, y1, x2, y2)


def bbox_to_yolo(
    bbox_xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert ``(x1, y1, x2, y2)`` pixel coordinates to normalized YOLO ``(cx, cy, w, h)``.

    Args:
        bbox_xyxy: Pixel bounding box ``(x1, y1, x2, y2)``.
        img_w: Image width in pixels.
        img_h: Image height in pixels.

    Returns:
        Normalized ``(cx, cy, w, h)`` tuple with values in ``[0, 1]``.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Image dimensions must be positive.")

    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))

    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    return (
        round(cx / img_w, 6),
        round(cy / img_h, 6),
        round(bw / img_w, 6),
        round(bh / img_h, 6),
    )
