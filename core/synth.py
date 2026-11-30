"""Synthetic dataset generator with geometric/photometric augmentations and alpha/Poisson blending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from core.detector import Detection, resize_max_dim
from core.segmenter import bbox_to_yolo, mask_to_bbox, mask_to_polygons

BlendMode = Literal["alpha", "poisson"]
AugStrength = Literal["low", "medium", "high"]

AUG_PRESETS: dict[str, dict[str, float | tuple[float, float]]] = {
    "none": {
        "scale_range": (1.0, 1.0),
        "rot_range": (0.0, 0.0),
        "flip_prob": 0.0,
        "color_match": 0.0,
        "brightness_jitter": 0.0,
    },
    "low": {
        "scale_range": (0.85, 1.15),
        "rot_range": (-10.0, 10.0),
        "flip_prob": 0.3,
        "color_match": 0.5,
        "brightness_jitter": 0.05,
    },
    "medium": {
        "scale_range": (0.65, 1.35),
        "rot_range": (-25.0, 25.0),
        "flip_prob": 0.5,
        "color_match": 0.7,
        "brightness_jitter": 0.12,
    },
    "high": {
        "scale_range": (0.45, 1.55),
        "rot_range": (-45.0, 45.0),
        "flip_prob": 0.5,
        "color_match": 0.85,
        "brightness_jitter": 0.22,
    },
}


@dataclass
class Cutout:
    """Segmented object cutout extracted from a source image."""

    crop_rgb: np.ndarray
    crop_mask: np.ndarray  # uint8 0/255
    class_id: int
    class_name: str
    is_fallback_mask: bool = False
    source_bbox_xyxy: tuple[float, float, float, float] | None = None
    source_image_id: str = ""
    cutout_id: int = -1


@dataclass
class PlacedObject:
    """An object placed onto a synthetic canvas with ground-truth annotations."""

    class_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    yolo_box: tuple[float, float, float, float]
    polygons: list[list[float]]
    mask_area: float
    boundary_score: float
    interior_lab_shift: float = 0.0
    poisson_fallback: bool = False
    is_fallback_mask: bool = False
    source_image_id: str = ""
    cutout_id: int = -1


@dataclass
class SyntheticSample:
    """A generated synthetic image and its full annotation metadata."""

    image_rgb: np.ndarray
    annotations: list[PlacedObject] = field(default_factory=list)
    blend_mode: str = "alpha"
    aug_strength: str = "medium"
    poisson_fallback_count: int = 0
    boundary_discontinuity: float = 0.0


def extract_cutouts(
    image_rgb: np.ndarray,
    detections: list[Detection],
    masks: list[np.ndarray],
    min_mask_pixels: int = 32,
    fallback_flags: list[bool] | None = None,
    source_image_id: str = "",
    start_cutout_id: int = 0,
) -> list[Cutout]:
    """Extract tight RGB+mask cutouts for each detected object."""
    h, w = image_rgb.shape[:2]
    cutouts: list[Cutout] = []
    flags = fallback_flags if fallback_flags is not None else [False] * len(detections)
    next_id = start_cutout_id
    for det, mask, is_fb in zip(detections, masks, flags):
        if mask is None or mask.shape[:2] != (h, w):
            continue
        bin_mask = (mask > 0).astype(np.uint8) * 255
        if int(np.count_nonzero(bin_mask)) < min_mask_pixels:
            continue
        bbox = mask_to_bbox(bin_mask)
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cutouts.append(
            Cutout(
                crop_rgb=image_rgb[y1:y2, x1:x2].copy(),
                crop_mask=bin_mask[y1:y2, x1:x2].copy(),
                class_id=det.class_id,
                class_name=det.class_name,
                is_fallback_mask=bool(is_fb),
                source_bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                source_image_id=source_image_id,
                cutout_id=next_id,
            )
        )
        next_id += 1
    return cutouts


def compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _transform_cutout(
    cutout: Cutout,
    scale: float,
    angle_deg: float,
    flip_h: bool,
    max_w: int,
    max_h: int,
    max_area_frac: float = 0.08,
    max_dim_frac: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply flip, scale, and rotation to a cutout RGB + mask pair."""
    rgb = cutout.crop_rgb
    mask = cutout.crop_mask

    if flip_h:
        rgb = cv2.flip(rgb, 1)
        mask = cv2.flip(mask, 1)

    h, w = rgb.shape[:2]
    # Clamp scale so transformed cutout fits within target canvas bounds and realistic area cap
    max_scale_w = (max_w * max_dim_frac) / max(1, w)
    max_scale_h = (max_h * max_dim_frac) / max(1, h)
    eff_scale = max(0.15, min(scale, max_scale_w, max_scale_h))

    canvas_area = max(1.0, float(max_w * max_h))
    projected_area = float(w * eff_scale) * float(h * eff_scale)
    if projected_area / canvas_area > max_area_frac:
        eff_scale *= float(np.sqrt((max_area_frac * canvas_area) / projected_area))
        eff_scale = max(0.10, eff_scale)

    new_w = max(8, int(round(w * eff_scale)))
    new_h = max(8, int(round(h * eff_scale)))
    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    if abs(angle_deg) > 0.5:
        rad = np.deg2rad(angle_deg)
        cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
        rot_w = max(8, int(np.ceil(new_w * cos_a + new_h * sin_a)))
        rot_h = max(8, int(np.ceil(new_w * sin_a + new_h * cos_a)))
        mat = cv2.getRotationMatrix2D((new_w / 2.0, new_h / 2.0), angle_deg, 1.0)
        mat[0, 2] += (rot_w - new_w) / 2.0
        mat[1, 2] += (rot_h - new_h) / 2.0
        rgb = cv2.warpAffine(rgb, mat, (rot_w, rot_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        mask = cv2.warpAffine(mask, mat, (rot_w, rot_h), flags=cv2.INTER_NEAREST, borderValue=0)

    # Ensure rotated result still fits inside (max_w, max_h) with padding room
    rh, rw = rgb.shape[:2]
    if rw >= max_w - 10 or rh >= max_h - 10:
        shrink = min((max_w - 12) / max(1, rw), (max_h - 12) / max(1, rh))
        shrink = max(0.1, shrink)
        tw = max(8, int(rw * shrink))
        th = max(8, int(rh * shrink))
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)

    # Pad by 4px zero border for clean feathering and cv2.seamlessClone safety
    rgb = cv2.copyMakeBorder(rgb, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    mask = cv2.copyMakeBorder(mask, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    mask = ((mask > 127).astype(np.uint8)) * 255
    return rgb, mask


def _match_color_and_brightness(
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    bg_patch_rgb: np.ndarray,
    strength: float,
    brightness_jitter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Adjust foreground LAB color/luminance toward the local background patch."""
    fg_bool = fg_mask > 0
    if not np.any(fg_bool):
        return fg_rgb

    fg_lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    fg_mean = fg_lab[fg_bool].mean(axis=0)
    bg_mean = bg_lab.reshape(-1, 3).mean(axis=0)

    # Shift L, A, B partially toward background mean
    shift = (bg_mean - fg_mean) * float(strength)
    # Only apply subtle chroma shift so object keeps its identity
    shift[1] *= 0.4
    shift[2] *= 0.4

    # Add random brightness jitter
    jitter_l = float(rng.uniform(-brightness_jitter, brightness_jitter)) * 255.0
    fg_lab[..., 0] = np.clip(fg_lab[..., 0] + shift[0] + jitter_l, 0.0, 255.0)
    fg_lab[..., 1] = np.clip(fg_lab[..., 1] + shift[1], 0.0, 255.0)
    fg_lab[..., 2] = np.clip(fg_lab[..., 2] + shift[2], 0.0, 255.0)

    return cv2.cvtColor(fg_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _compute_boundary_score(canvas_rgb: np.ndarray, canvas_mask: np.ndarray) -> float:
    """Measure color discontinuity across the pasted object's perimeter (0-255 scale)."""
    mask_u8 = (canvas_mask > 0).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    inner_band = (mask_u8 - cv2.erode(mask_u8, kernel, iterations=2)) > 0
    outer_band = (cv2.dilate(mask_u8, kernel, iterations=2) - mask_u8) > 0

    if not np.any(inner_band) or not np.any(outer_band):
        return 0.0

    inner_mean = canvas_rgb[inner_band].astype(np.float32).mean(axis=0)
    outer_mean = canvas_rgb[outer_band].astype(np.float32).mean(axis=0)
    return float(np.linalg.norm(inner_mean - outer_mean))


def _compute_interior_lab_shift(
    orig_fg_rgb: np.ndarray,
    placed_roi_rgb: np.ndarray,
    fg_mask: np.ndarray,
) -> float:
    """Measure mean per-pixel L2 shift in LAB space inside the eroded object mask."""
    mask_u8 = (fg_mask > 0).astype(np.uint8)
    eroded = cv2.erode(mask_u8, np.ones((3, 3), np.uint8), iterations=2) > 0
    if not np.any(eroded):
        eroded = mask_u8 > 0
    if not np.any(eroded):
        return 0.0

    orig_lab = cv2.cvtColor(orig_fg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    placed_lab = cv2.cvtColor(placed_roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    diff = orig_lab[eroded] - placed_lab[eroded]
    return float(np.linalg.norm(diff, axis=1).mean())


def _alpha_composite(
    canvas_rgb: np.ndarray,
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    x0: int,
    y0: int,
) -> np.ndarray:
    """Feather mask edges slightly and alpha-blend ``fg_rgb`` onto ``canvas_rgb``."""
    sh, sw = fg_mask.shape[:2]
    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32) / 255.0, (5, 5), sigmaX=1.0)
    alpha_3 = alpha[..., None]

    roi = canvas_rgb[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
    blended = fg_rgb.astype(np.float32) * alpha_3 + roi * (1.0 - alpha_3)
    out = canvas_rgb.copy()
    out[y0 : y0 + sh, x0 : x0 + sw] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def generate_synthetic_image(
    cutouts: list[Cutout],
    background_rgb: np.ndarray,
    blend_mode: BlendMode = "alpha",
    aug_strength: AugStrength = "medium",
    objects_per_image: tuple[int, int] = (1, 4),
    max_overlap_iou: float = 0.25,
    max_dim: int = 640,
    seed: int | None = None,
    cap_scale: bool = True,
) -> SyntheticSample:
    """Generate one synthetic image by compositing augmented cutouts onto a background.

    Args:
        cutouts: Pool of segmented ``Cutout`` objects.
        background_rgb: Background HxWx3 uint8 RGB image.
        blend_mode: ``"alpha"`` (feathered) or ``"poisson"`` (``cv2.seamlessClone``).
        aug_strength: ``"low"``, ``"medium"``, or ``"high"``.
        objects_per_image: Inclusive ``(min_objs, max_objs)`` range to place.
        max_overlap_iou: Maximum allowed IoU between any two placed bounding boxes.
        max_dim: Maximum output image dimension.
        seed: Optional RNG seed for reproducibility.

    Returns:
        ``SyntheticSample`` with image, YOLO/COCO annotations, and blend diagnostics.
    """
    if not cutouts:
        raise ValueError("Cannot generate synthetic images without at least one segmented cutout.")
    if aug_strength not in AUG_PRESETS:
        raise ValueError(f"Unknown aug_strength '{aug_strength}'. Choose from low, medium, high.")

    rng = np.random.default_rng(seed)
    preset = AUG_PRESETS[aug_strength]
    canvas = resize_max_dim(background_rgb.copy(), max_dim=max_dim)
    ch, cw = canvas.shape[:2]

    min_n, max_n = objects_per_image
    target_n = int(rng.integers(max(1, min_n), max(1, max_n) + 1))

    placed_boxes: list[tuple[float, float, float, float]] = []
    annotations: list[PlacedObject] = []
    poisson_fallbacks = 0
    boundary_scores: list[float] = []

    for _ in range(target_n):
        cutout = cutouts[int(rng.integers(0, len(cutouts)))]
        scale_lo, scale_hi = preset["scale_range"]  # type: ignore[misc]
        rot_lo, rot_hi = preset["rot_range"]  # type: ignore[misc]
        scale = float(rng.uniform(scale_lo, scale_hi))
        angle = float(rng.uniform(rot_lo, rot_hi))
        flip_h = bool(rng.random() < float(preset["flip_prob"]))

        fg_rgb, fg_mask = _transform_cutout(
            cutout,
            scale=scale,
            angle_deg=angle,
            flip_h=flip_h,
            max_w=cw,
            max_h=ch,
            max_area_frac=0.08 if cap_scale else 0.95,
            max_dim_frac=0.45 if cap_scale else 0.96,
        )
        sh, sw = fg_mask.shape[:2]
        if sh >= ch or sw >= cw or int(np.count_nonzero(fg_mask)) < 24:
            continue

        # Try up to 25 random positions satisfying max_overlap_iou
        placed = False
        for _attempt in range(25):
            x0 = int(rng.integers(0, max(1, cw - sw)))
            y0 = int(rng.integers(0, max(1, ch - sh)))

            local_bbox = mask_to_bbox(fg_mask)
            if local_bbox is None:
                continue
            cand_box = (
                local_bbox[0] + x0,
                local_bbox[1] + y0,
                local_bbox[2] + x0,
                local_bbox[3] + y0,
            )
            if any(compute_box_iou(cand_box, pb) > max_overlap_iou for pb in placed_boxes):
                continue

            # Photometric matching against the target background ROI
            bg_roi = canvas[y0 : y0 + sh, x0 : x0 + sw]
            matched_fg = _match_color_and_brightness(
                fg_rgb,
                fg_mask,
                bg_roi,
                strength=float(preset["color_match"]),
                brightness_jitter=float(preset["brightness_jitter"]),
                rng=rng,
            )

            used_fallback = False
            if blend_mode == "poisson":
                try:
                    cx = x0 + sw // 2
                    cy = y0 + sh // 2
                    fg_bgr = cv2.cvtColor(matched_fg, cv2.COLOR_RGB2BGR)
                    dst_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                    cloned_bgr = cv2.seamlessClone(
                        fg_bgr, dst_bgr, fg_mask, (cx, cy), cv2.NORMAL_CLONE
                    )
                    canvas = cv2.cvtColor(cloned_bgr, cv2.COLOR_BGR2RGB)
                except cv2.error:
                    canvas = _alpha_composite(canvas, matched_fg, fg_mask, x0, y0)
                    used_fallback = True
                    poisson_fallbacks += 1
            else:
                canvas = _alpha_composite(canvas, matched_fg, fg_mask, x0, y0)

            full_mask = np.zeros((ch, cw), dtype=np.uint8)
            full_mask[y0 : y0 + sh, x0 : x0 + sw] = fg_mask

            tight_bbox = mask_to_bbox(full_mask)
            if tight_bbox is None:
                continue
            polygons = mask_to_polygons(full_mask)
            if not polygons:
                continue

            yolo_box = bbox_to_yolo(tight_bbox, img_w=cw, img_h=ch)
            b_score = _compute_boundary_score(canvas, full_mask)
            lab_shift = _compute_interior_lab_shift(
                fg_rgb, canvas[y0 : y0 + sh, x0 : x0 + sw], fg_mask
            )
            boundary_scores.append(b_score)

            placed_boxes.append(tight_bbox)
            annotations.append(
                PlacedObject(
                    class_id=cutout.class_id,
                    class_name=cutout.class_name,
                    bbox_xyxy=tight_bbox,
                    yolo_box=yolo_box,
                    polygons=polygons,
                    mask_area=float(np.count_nonzero(full_mask)),
                    boundary_score=b_score,
                    interior_lab_shift=lab_shift,
                    poisson_fallback=used_fallback,
                    is_fallback_mask=cutout.is_fallback_mask,
                    source_image_id=cutout.source_image_id,
                    cutout_id=cutout.cutout_id,
                )
            )
            placed = True
            break

        if not placed:
            continue

    mean_boundary = float(np.mean(boundary_scores)) if boundary_scores else 0.0
    return SyntheticSample(
        image_rgb=canvas,
        annotations=annotations,
        blend_mode=blend_mode,
        aug_strength=aug_strength,
        poisson_fallback_count=poisson_fallbacks,
        boundary_discontinuity=mean_boundary,
    )


def generate_dataset(
    cutouts: list[Cutout],
    backgrounds: list[np.ndarray],
    num_images: int = 10,
    blend_mode: BlendMode = "alpha",
    aug_strength: AugStrength = "medium",
    objects_per_image: tuple[int, int] = (1, 4),
    max_overlap_iou: float = 0.25,
    max_dim: int = 640,
    base_seed: int = 42,
    progress_callback: callable | None = None,
    cap_scale: bool = True,
) -> list[SyntheticSample]:
    """Generate ``num_images`` synthetic samples across a pool of backgrounds."""
    if not backgrounds:
        raise ValueError("Background pool cannot be empty.")
    if num_images < 1:
        raise ValueError("num_images must be at least 1.")

    samples: list[SyntheticSample] = []
    rng = np.random.default_rng(base_seed)
    for idx in range(num_images):
        bg = backgrounds[int(rng.integers(0, len(backgrounds)))]
        sample = generate_synthetic_image(
            cutouts=cutouts,
            background_rgb=bg,
            blend_mode=blend_mode,
            aug_strength=aug_strength,
            objects_per_image=objects_per_image,
            max_overlap_iou=max_overlap_iou,
            max_dim=max_dim,
            seed=base_seed + idx,
            cap_scale=cap_scale,
        )
        samples.append(sample)
        if progress_callback is not None:
            progress_callback(idx + 1, num_images)

    return samples
