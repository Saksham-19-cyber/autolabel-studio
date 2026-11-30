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


def bootstrap_recall_ci(
    per_image_matched: list[int],
    per_image_total: list[int],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval (per-image resampling) for recall."""
    n = len(per_image_total)
    if n == 0 or sum(per_image_total) == 0:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    matched_arr = np.asarray(per_image_matched, dtype=np.float64)
    total_arr = np.asarray(per_image_total, dtype=np.float64)
    boot_vals = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        tot = total_arr[idx].sum()
        boot_vals[b] = (matched_arr[idx].sum() / tot) if tot > 0 else 0.0

    low = float(np.percentile(boot_vals, 2.5))
    high = float(np.percentile(boot_vals, 97.5))
    return (low, high)


def cluster_bootstrap_ci(
    records: list[dict[str, Any]],
    group_key: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% cluster-bootstrap CI by resampling clusters (e.g. source_image_id or cutout_id)."""
    if not records:
        return (0.0, 0.0)
    groups: dict[Any, list[int]] = {}
    for idx, r in enumerate(records):
        key = r.get(group_key, idx)
        groups.setdefault(key, []).append(1 if r["redetected"] else 0)

    group_keys = list(groups.keys())
    n_g = len(group_keys)
    if n_g == 0:
        return (0.0, 0.0)

    matched_arr = np.array([sum(groups[k]) for k in group_keys], dtype=np.float64)
    total_arr = np.array([len(groups[k]) for k in group_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_g, size=n_g)
        tot = total_arr[idx].sum()
        boot_vals[b] = (matched_arr[idx].sum() / tot) if tot > 0 else 0.0

    return (float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5)))


def compute_redetection_recall(
    samples: list[SyntheticSample],
    detector_model: Any,
    prompts: list[str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.30,
    max_dim: int = 640,
    progress_callback: callable | None = None,
) -> dict[str, Any]:
    """Run the teacher detector on synthetic images as a self-consistency diagnostic.

    Computes the fraction of pasted ground-truth objects that are re-detected
    by YOLO-World with matching class label and IoU >= ``iou_threshold`` (greedy 1-to-1).
    Includes 95% per-image bootstrap CIs and per-object LAB shift records.
    """
    total_gt = 0
    matched_gt = 0
    per_class_total: Counter[str] = Counter()
    per_class_matched: Counter[str] = Counter()
    per_image_recall: list[float] = []
    per_image_matched: list[int] = []
    per_image_total: list[int] = []
    per_object_records: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        gt_objs = sample.annotations
        if not gt_objs:
            per_image_recall.append(0.0)
            per_image_matched.append(0)
            per_image_total.append(0)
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

            is_matched = best_pred_idx >= 0
            if is_matched:
                used_preds.add(best_pred_idx)
                matched_gt += 1
                img_matched += 1
                per_class_matched[gt.class_name] += 1

            per_object_records.append(
                {
                    "class_name": gt.class_name,
                    "redetected": is_matched,
                    "interior_lab_shift": float(gt.interior_lab_shift),
                    "boundary_score": float(gt.boundary_score),
                    "norm_area": float(gt.yolo_box[2] * gt.yolo_box[3]),
                    "is_fallback_mask": bool(gt.is_fallback_mask),
                    "source_image_id": gt.source_image_id,
                    "cutout_id": gt.cutout_id,
                }
            )

        per_image_recall.append(img_matched / len(gt_objs))
        per_image_matched.append(img_matched)
        per_image_total.append(len(gt_objs))
        if progress_callback is not None:
            progress_callback(idx + 1, len(samples))

    per_class_recall = {
        cls_name: (per_class_matched[cls_name] / count if count > 0 else 0.0)
        for cls_name, count in per_class_total.items()
    }
    ci_low, ci_high = bootstrap_recall_ci(per_image_matched, per_image_total, n_resamples=1000)

    return {
        "total_gt_objects": total_gt,
        "redetected_objects": matched_gt,
        "redetection_recall": (matched_gt / total_gt) if total_gt > 0 else 0.0,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "per_class_recall": per_class_recall,
        "per_class_total": dict(per_class_total),
        "per_image_recall": per_image_recall,
        "per_image_matched": per_image_matched,
        "per_image_total": per_image_total,
        "per_object_records": per_object_records,
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
    }
