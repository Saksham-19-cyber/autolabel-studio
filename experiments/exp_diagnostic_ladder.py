"""Complete 8-rung diagnostic ladder (a)-(e) across 32 source images (109 cutouts) and 3 thresholds."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from core.metrics import bootstrap_recall_ci, cluster_bootstrap_ci, compute_redetection_recall
from core.segmenter import bbox_to_yolo, mask_to_bbox, mask_to_polygons
from core.synth import (
    PlacedObject,
    SyntheticSample,
    _alpha_composite,
    _compute_interior_lab_shift,
    _transform_cutout,
    generate_dataset,
)
from experiments.common import TARGET_CLASSES, prepare_large_cutout_pool

THRESHOLDS = [0.05, 0.10, 0.25]
GENERATION_CONF_THRESHOLD = 0.25


def _build_in_place_sample(
    rec: dict[str, Any],
    mode: str,
) -> SyntheticSample:
    """Build a sample for (a) original source, (b) in-place orig scale, (b2) in-place capped scale, or Poisson control."""
    canvas = rec["source_rgb"].copy()
    ch, cw = canvas.shape[:2]
    placed_objs: list[PlacedObject] = []

    for cutout in rec["cutouts"]:
        assert cutout.source_bbox_xyxy is not None
        x1, y1, x2, y2 = [int(v) for v in cutout.source_bbox_xyxy]

        if mode == "orig_source":
            fg_rgb, fg_mask = cutout.crop_rgb, cutout.crop_mask
            px0, py0 = x1, y1
            lab_shift = 0.0
        elif mode == "in_place_orig":
            fg_rgb, fg_mask = cutout.crop_rgb, cutout.crop_mask
            px0, py0 = x1, y1
            canvas = _alpha_composite(canvas, fg_rgb, fg_mask, px0, py0)
            lab_shift = _compute_interior_lab_shift(
                fg_rgb, canvas[py0 : py0 + fg_mask.shape[0], px0 : px0 + fg_mask.shape[1]], fg_mask
            )
        elif mode == "in_place_capped":
            fg_rgb, fg_mask = _transform_cutout(
                cutout, scale=1.0, angle_deg=0.0, flip_h=False, max_w=cw, max_h=ch, max_area_frac=0.08, max_dim_frac=0.45
            )
            sh, sw = fg_mask.shape[:2]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            px0 = max(0, min(cw - sw, cx - sw // 2))
            py0 = max(0, min(ch - sh, cy - sh // 2))
            canvas = _alpha_composite(canvas, fg_rgb, fg_mask, px0, py0)
            lab_shift = _compute_interior_lab_shift(fg_rgb, canvas[py0 : py0 + sh, px0 : px0 + sw], fg_mask)
        elif mode == "in_place_poisson":
            # Padded 4px zero border for seamlessClone in-place control
            fg_rgb = cv2.copyMakeBorder(cutout.crop_rgb, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            fg_mask = cv2.copyMakeBorder(cutout.crop_mask, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
            sh, sw = fg_mask.shape[:2]
            px0 = max(1, min(cw - sw - 1, x1 - 4))
            py0 = max(1, min(ch - sh - 1, y1 - 4))
            cx, cy = px0 + sw // 2, py0 + sh // 2
            try:
                cloned = cv2.seamlessClone(
                    cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR),
                    cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                    fg_mask,
                    (cx, cy),
                    cv2.NORMAL_CLONE,
                )
                canvas = cv2.cvtColor(cloned, cv2.COLOR_BGR2RGB)
            except cv2.error:
                canvas = _alpha_composite(canvas, fg_rgb, fg_mask, px0, py0)
            lab_shift = _compute_interior_lab_shift(fg_rgb, canvas[py0 : py0 + sh, px0 : px0 + sw], fg_mask)
        else:
            raise ValueError(mode)

        sh, sw = fg_mask.shape[:2]
        full_mask = np.zeros((ch, cw), dtype=np.uint8)
        full_mask[py0 : py0 + sh, px0 : px0 + sw] = fg_mask
        tbox = mask_to_bbox(full_mask)
        polys = mask_to_polygons(full_mask)
        if tbox is None or not polys:
            continue
        placed_objs.append(
            PlacedObject(
                class_id=cutout.class_id,
                class_name=cutout.class_name,
                bbox_xyxy=tbox,
                yolo_box=bbox_to_yolo(tbox, img_w=cw, img_h=ch),
                polygons=polys,
                mask_area=float(np.count_nonzero(full_mask)),
                boundary_score=0.0,
                interior_lab_shift=lab_shift,
                poisson_fallback=False,
                is_fallback_mask=cutout.is_fallback_mask,
                source_image_id=cutout.source_image_id,
                cutout_id=cutout.cutout_id,
            )
        )

    return SyntheticSample(image_rgb=canvas, annotations=placed_objs, blend_mode=mode, aug_strength="none")


def run_diagnostic_ladder(num_synth_images: int = 100) -> dict[str, Any]:
    """Run the 8-rung diagnostic ladder across 32 source images (109 cutouts) and 3 thresholds."""
    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    pool = prepare_large_cutout_pool(conf_threshold=GENERATION_CONF_THRESHOLD, num_source_images=32)
    det_model = pool["detector"]
    source_records = pool["source_records"]
    all_cutouts = pool["all_cutouts"]
    clean_bgs = pool["clean_backgrounds"]
    gray_bgs = [np.full((480, 640, 3), 128, dtype=np.uint8)]

    fallback_count = sum(1 for c in all_cutouts if c.is_fallback_mask)
    cutout_stats = {
        "generation_conf_threshold": GENERATION_CONF_THRESHOLD,
        "num_source_images": len(source_records),
        "total_cutouts": len(all_cutouts),
        "fastsam_cutouts": len(all_cutouts) - fallback_count,
        "ellipse_fallback_cutouts": fallback_count,
        "ellipse_fallback_fraction": round(fallback_count / len(all_cutouts), 4) if all_cutouts else 0.0,
    }

    # Pre-generate all 8 ladder sample sets once
    ladder_samples: dict[str, list[SyntheticSample]] = {
        "a_original_source": [_build_in_place_sample(r, "orig_source") for r in source_records if r["cutouts"]],
        "b_in_place_orig_scale": [_build_in_place_sample(r, "in_place_orig") for r in source_records if r["cutouts"]],
        "b2_in_place_capped_scale": [_build_in_place_sample(r, "in_place_capped") for r in source_records if r["cutouts"]],
        "c_diff_bg_capped_scale": generate_dataset(
            all_cutouts, clean_bgs, num_images=num_synth_images, blend_mode="alpha", aug_strength="none",
            objects_per_image=(1, 3), max_overlap_iou=0.25, max_dim=640, base_seed=900, cap_scale=True,
        ),
        "c2_diff_bg_orig_scale": generate_dataset(
            all_cutouts, clean_bgs, num_images=num_synth_images, blend_mode="alpha", aug_strength="none",
            objects_per_image=(1, 3), max_overlap_iou=0.25, max_dim=640, base_seed=900, cap_scale=False,
        ),
        "c3_gray_bg_capped_scale": generate_dataset(
            all_cutouts, gray_bgs, num_images=num_synth_images, blend_mode="alpha", aug_strength="none",
            objects_per_image=(1, 3), max_overlap_iou=0.25, max_dim=640, base_seed=900, cap_scale=True,
        ),
        "d_diff_bg_plus_aug": generate_dataset(
            all_cutouts, clean_bgs, num_images=num_synth_images, blend_mode="alpha", aug_strength="medium",
            objects_per_image=(1, 3), max_overlap_iou=0.25, max_dim=640, base_seed=900, cap_scale=True,
        ),
        "e_diff_bg_plus_poisson": generate_dataset(
            all_cutouts, clean_bgs, num_images=num_synth_images, blend_mode="poisson", aug_strength="medium",
            objects_per_image=(1, 3), max_overlap_iou=0.25, max_dim=640, base_seed=900, cap_scale=True,
        ),
    }

    # Same-background Poisson control (interior LAB shift when pasting in place on original bg)
    in_place_poisson_samples = [_build_in_place_sample(r, "in_place_poisson") for r in source_records if r["cutouts"]]
    in_place_poisson_shifts = [obj.interior_lab_shift for s in in_place_poisson_samples for obj in s.annotations]
    same_bg_poisson_control = {
        "num_images": len(in_place_poisson_samples),
        "total_objects": len(in_place_poisson_shifts),
        "mean_interior_lab_shift": round(float(np.mean(in_place_poisson_shifts)), 2) if in_place_poisson_shifts else 0.0,
        "std_interior_lab_shift": round(float(np.std(in_place_poisson_shifts)), 2) if in_place_poisson_shifts else 0.0,
    }

    csv_rows: list[dict[str, Any]] = []
    ladder_by_threshold: dict[str, list[dict[str, Any]]] = {}

    for conf_thr in THRESHOLDS:
        step_rows: list[dict[str, Any]] = []
        for step_name, samples in ladder_samples.items():
            rep = compute_redetection_recall(
                samples=samples,
                detector_model=det_model,
                prompts=TARGET_CLASSES,
                conf_threshold=conf_thr,
                iou_threshold=0.30,
                max_dim=640,
            )
            recs = rep["per_object_records"]
            tot_gt = rep["total_gt_objects"]
            tot_m = rep["redetected_objects"]
            rate = rep["redetection_recall"]

            src_lo, src_hi = cluster_bootstrap_ci(recs, "source_image_id", n_resamples=1000, seed=42)
            cut_lo, cut_hi = cluster_bootstrap_ci(recs, "cutout_id", n_resamples=1000, seed=42)
            img_lo, img_hi = bootstrap_recall_ci(rep["per_image_matched"], rep["per_image_total"], n_resamples=1000, seed=42)

            fs_recs = [r for r in recs if not r["is_fallback_mask"]]
            el_recs = [r for r in recs if r["is_fallback_mask"]]
            fs_rate = (sum(1 for r in fs_recs if r["redetected"]) / len(fs_recs)) if fs_recs else None
            el_rate = (sum(1 for r in el_recs if r["redetected"]) / len(el_recs)) if el_recs else None

            row = {
                "conf_threshold": conf_thr,
                "matches_generation_conf": conf_thr == GENERATION_CONF_THRESHOLD,
                "step": step_name,
                "num_images": len(samples),
                "total_gt": tot_gt,
                "redetected": tot_m,
                "rate": round(rate, 4),
                "ci_source_low": round(src_lo, 4),
                "ci_source_high": round(src_hi, 4),
                "ci_cutout_low": round(cut_lo, 4),
                "ci_cutout_high": round(cut_hi, 4),
                "ci_synth_img_low": round(img_lo, 4),
                "ci_synth_img_high": round(img_hi, 4),
                "fastsam_gt": len(fs_recs),
                "fastsam_rate": round(fs_rate, 4) if fs_rate is not None else None,
                "ellipse_gt": len(el_recs),
                "ellipse_rate": round(el_rate, 4) if el_rate is not None else None,
            }
            step_rows.append(row)
            csv_rows.append(row)

        ladder_by_threshold[str(conf_thr)] = step_rows

    output = {
        "cutout_mask_breakdown": cutout_stats,
        "same_bg_poisson_control": same_bg_poisson_control,
        "thresholds_swept": THRESHOLDS,
        "ladder_by_threshold": ladder_by_threshold,
    }
    with open(results_dir / "exp_diagnostic_ladder.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    with open(results_dir / "exp_diagnostic_ladder.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Plot 8-rung ladder with source-image cluster bootstrap CIs
    fig, ax = plt.subplots(figsize=(13.5, 5.0), dpi=150)
    step_labels = [
        "(a) Orig\nSource",
        "(b) In-Place\nOrig Scale",
        "(b2) In-Place\nCapped",
        "(c) Diff BG\nCapped",
        "(c2) Diff BG\nOrig Scale",
        "(c3) Gray BG\nCapped",
        "(d) Diff BG\n+Aug",
        "(e) Diff BG\n+Poisson",
    ]
    x = np.arange(len(step_labels))
    width = 0.25
    colors = ["#66bb6a", "#ffa726", "#42a5f5"]

    for t_idx, conf_thr in enumerate(THRESHOLDS):
        rows_t = ladder_by_threshold[str(conf_thr)]
        vals = [r["rate"] * 100.0 for r in rows_t]
        err_lo = [(r["rate"] - r["ci_source_low"]) * 100.0 for r in rows_t]
        err_hi = [(r["ci_source_high"] - r["rate"]) * 100.0 for r in rows_t]
        ax.bar(
            x + (t_idx - 1) * width,
            vals,
            width,
            yerr=[err_lo, err_hi],
            capsize=3,
            label=f"conf = {conf_thr:.2f}",
            color=colors[t_idx],
            edgecolor="black",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Teacher Re-Detection Rate (%)")
    ax.set_title("Complete 8-Rung Diagnostic Ladder (32 Source Imgs / 109 Cutouts, Source-Image 95% CI)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(assets_dir / "exp_diagnostic_ladder.png", dpi=150)
    plt.close(fig)

    return output


if __name__ == "__main__":
    res = run_diagnostic_ladder()
    print(json.dumps(res, indent=2))
