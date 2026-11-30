"""Quality, overlap, blend-artifact, and re-detection realism metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from core.detector import detect_objects
from core.synth import SyntheticSample, compute_box_iou

DEFAULT_BOUNDARY_FLAG_THRESHOLD = 42.0


def compute_dataset_stats(
    samples: list[SyntheticSample],
    boundary_threshold: float = DEFAULT_BOUNDARY_FLAG_THRESHOLD,
) -> dict[str, Any]:
    """Compute class balance, object-size distribution, overlap IoU, and blend flags.

    Args:
        samples: List of ``SyntheticSample`` instances.
        boundary_threshold: Boundary color-jump threshold above which an image is
            flagged as poorly blended.

    Returns:
        Dictionary of aggregated dataset quality statistics.
    """
    class_counts: Counter[str] = Counter()
    norm_areas: list[float] = []
    pairwise_ious: list[float] = []
    boundary_scores: list[float] = []
    flagged_indices: list[int] = []
    poisson_fallback_images = 0

    for idx, sample in enumerate(samples):
        boundary_scores.append(float(sample.boundary_discontinuity))
        if sample.poisson_fallback_count > 0:
            poisson_fallback_images += 1
        if (
            sample.boundary_discontinuity > boundary_threshold
            or sample.poisson_fallback_count > 0
        ):
            flagged_indices.append(idx)

        objs = sample.annotations
        for obj in objs:
            class_counts[obj.class_name] += 1
            _, _, bw, bh = obj.yolo_box
            norm_areas.append(float(bw * bh))

        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                iou = compute_box_iou(objs[i].bbox_xyxy, objs[j].bbox_xyxy)
                pairwise_ious.append(float(iou))

    small = sum(1 for a in norm_areas if a < 0.02)
    medium = sum(1 for a in norm_areas if 0.02 <= a < 0.12)
    large = sum(1 for a in norm_areas if a >= 0.12)

    return {
        "num_images": len(samples),
        "total_objects": len(norm_areas),
        "class_counts": dict(class_counts),
        "size_distribution": {
            "normalized_areas": norm_areas,
            "small_count": small,
            "medium_count": medium,
            "large_count": large,
            "mean_norm_area": float(np.mean(norm_areas)) if norm_areas else 0.0,
            "min_norm_area": float(np.min(norm_areas)) if norm_areas else 0.0,
            "max_norm_area": float(np.max(norm_areas)) if norm_areas else 0.0,
        },
        "overlap_stats": {
            "pairwise_ious": pairwise_ious,
            "pairs_count": len(pairwise_ious),
            "mean_iou": float(np.mean(pairwise_ious)) if pairwise_ious else 0.0,
            "max_iou": float(np.max(pairwise_ious)) if pairwise_ious else 0.0,
        },
        "blend_quality": {
            "boundary_scores": boundary_scores,
            "boundary_threshold": boundary_threshold,
            "flagged_indices": flagged_indices,
            "flagged_count": len(flagged_indices),
            "flagged_fraction": len(flagged_indices) / len(samples) if samples else 0.0,
            "mean_boundary_score": float(np.mean(boundary_scores)) if boundary_scores else 0.0,
            "poisson_fallback_images": poisson_fallback_images,
        },
    }


def compute_redetection_recall(
    samples: list[SyntheticSample],
    detector_model: Any,
    prompts: list[str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.30,
    max_dim: int = 640,
    progress_callback: callable | None = None,
) -> dict[str, Any]:
    """Run the open-vocabulary detector on synthetic images to measure realism.

    Computes the fraction of pasted ground-truth objects that are re-detected
    with matching class label and IoU >= ``iou_threshold`` (greedy 1-to-1 matching).

    Args:
        samples: Synthetic images with ground-truth ``PlacedObject`` annotations.
        detector_model: Loaded ``YOLOWorld`` model.
        prompts: Class prompts used during generation.
        conf_threshold: Detector confidence threshold.
        iou_threshold: Minimum IoU to count a pasted object as re-detected.
        max_dim: Maximum inference dimension.
        progress_callback: Optional ``(done, total)`` callback.

    Returns:
        Dictionary with overall recall, per-class recall, and counts.
    """
    total_gt = 0
    matched_gt = 0
    per_class_total: Counter[str] = Counter()
    per_class_matched: Counter[str] = Counter()
    per_image_recall: list[float] = []

    for idx, sample in enumerate(samples):
        gt_objs = sample.annotations
        if not gt_objs:
            per_image_recall.append(0.0)
            if progress_callback is not None:
                progress_callback(idx + 1, len(samples))
            continue

        _, preds = detect_objects(
            detector_model,
            sample.image_rgb,
            prompts=prompts,
            conf_threshold=conf_threshold,
            max_dim=max_dim,
        )

        used_preds: set[int] = set()
        img_matched = 0
        for gt in gt_objs:
            total_gt += 1
            per_class_total[gt.class_name] += 1

            best_pred_idx = -1
            best_iou = iou_threshold
            for p_idx, pred in enumerate(preds):
                if p_idx in used_preds:
                    continue
                if pred.class_name.lower() != gt.class_name.lower():
                    continue
                iou = compute_box_iou(gt.bbox_xyxy, pred.bbox_xyxy)
                if iou >= best_iou:
                    best_iou = iou
                    best_pred_idx = p_idx

            if best_pred_idx >= 0:
                used_preds.add(best_pred_idx)
                matched_gt += 1
                img_matched += 1
                per_class_matched[gt.class_name] += 1

        per_image_recall.append(img_matched / len(gt_objs))
        if progress_callback is not None:
            progress_callback(idx + 1, len(samples))

    per_class_recall = {
        cls_name: (per_class_matched[cls_name] / count if count > 0 else 0.0)
        for cls_name, count in per_class_total.items()
    }

    return {
        "total_gt_objects": total_gt,
        "redetected_objects": matched_gt,
        "redetection_recall": (matched_gt / total_gt) if total_gt > 0 else 0.0,
        "per_class_recall": per_class_recall,
        "per_image_recall": per_image_recall,
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
    }
