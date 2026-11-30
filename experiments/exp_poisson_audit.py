"""Step 1: Audit cv2.seamlessClone (NORMAL_CLONE vs MIXED_CLONE, mask erosion 2-3px) and save 20 debug crops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from core.demo_data import get_background_pool
from core.metrics import compute_redetection_recall
from core.segmenter import bbox_to_yolo, mask_to_bbox, mask_to_polygons
from core.synth import (
    PlacedObject,
    SyntheticSample,
    _alpha_composite,
    _compute_boundary_score,
    _compute_interior_lab_shift,
    _match_color_and_brightness,
    _transform_cutout,
    compute_box_iou,
)
from experiments.common import prepare_cutouts_for_cases


def _run_poisson_variant(
    cutouts: list[Any],
    backgrounds: list[np.ndarray],
    clone_flag: int,
    erode_px: int,
    num_images: int = 30,
    seed: int = 100,
) -> tuple[list[SyntheticSample], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Generate synthetic images with a specific seamlessClone flag and mask erosion."""
    rng = np.random.default_rng(seed)
    samples: list[SyntheticSample] = []
    crops_for_vis: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for idx in range(num_images):
        bg = backgrounds[int(rng.integers(0, len(backgrounds)))].copy()
        if max(bg.shape[:2]) > 640:
            scale = 640.0 / max(bg.shape[:2])
            bg = cv2.resize(bg, (int(bg.shape[1] * scale), int(bg.shape[0] * scale)))
        ch, cw = bg.shape[:2]

        canvas_p = bg.copy()
        canvas_a = bg.copy()
        placed_boxes: list[tuple[float, float, float, float]] = []
        objs: list[PlacedObject] = []

        target_n = int(rng.integers(1, 4))
        for _ in range(target_n):
            cutout = cutouts[int(rng.integers(0, len(cutouts)))]
            scale = float(rng.uniform(0.65, 1.35))
            angle = float(rng.uniform(-25.0, 25.0))
            flip_h = bool(rng.random() < 0.5)
            fg_rgb, fg_mask = _transform_cutout(cutout, scale, angle, flip_h, cw, ch)
            sh, sw = fg_mask.shape[:2]
            if sh >= ch or sw >= cw or np.count_nonzero(fg_mask) < 24:
                continue

            for _att in range(25):
                x0 = int(rng.integers(0, max(1, cw - sw)))
                y0 = int(rng.integers(0, max(1, ch - sh)))
                lbox = mask_to_bbox(fg_mask)
                if lbox is None:
                    continue
                cand = (lbox[0] + x0, lbox[1] + y0, lbox[2] + x0, lbox[3] + y0)
                if any(compute_box_iou(cand, pb) > 0.25 for pb in placed_boxes):
                    continue

                bg_roi = canvas_p[y0 : y0 + sh, x0 : x0 + sw]
                matched_fg = _match_color_and_brightness(fg_rgb, fg_mask, bg_roi, 0.7, 0.12, rng)

                # Alpha reference
                canvas_a = _alpha_composite(canvas_a, matched_fg, fg_mask, x0, y0)
                alpha_crop = canvas_a[y0 : y0 + sh, x0 : x0 + sw].copy()

                # Prepare Poisson mask (optionally eroded so it stays strictly inside patch)
                p_mask = fg_mask.copy()
                if erode_px > 0:
                    k = np.ones((3, 3), np.uint8)
                    er = cv2.erode(p_mask, k, iterations=erode_px)
                    if np.count_nonzero(er) >= 16:
                        p_mask = er
                # Guarantee 0 on 1px border
                p_mask[0, :] = 0
                p_mask[-1, :] = 0
                p_mask[:, 0] = 0
                p_mask[:, -1] = 0

                cx = x0 + sw // 2
                cy = y0 + sh // 2
                try:
                    fg_bgr = cv2.cvtColor(matched_fg, cv2.COLOR_RGB2BGR)
                    dst_bgr = cv2.cvtColor(canvas_p, cv2.COLOR_RGB2BGR)
                    cloned = cv2.seamlessClone(fg_bgr, dst_bgr, p_mask, (cx, cy), clone_flag)
                    canvas_p = cv2.cvtColor(cloned, cv2.COLOR_BGR2RGB)
                except cv2.error:
                    canvas_p = _alpha_composite(canvas_p, matched_fg, fg_mask, x0, y0)

                poisson_crop = canvas_p[y0 : y0 + sh, x0 : x0 + sw].copy()
                if len(crops_for_vis) < 20:
                    crops_for_vis.append((fg_rgb.copy(), alpha_crop, poisson_crop))

                full_mask = np.zeros((ch, cw), dtype=np.uint8)
                full_mask[y0 : y0 + sh, x0 : x0 + sw] = fg_mask
                tbox = mask_to_bbox(full_mask)
                polys = mask_to_polygons(full_mask)
                if tbox is None or not polys:
                    break
                placed_boxes.append(tbox)
                objs.append(
                    PlacedObject(
                        class_id=cutout.class_id,
                        class_name=cutout.class_name,
                        bbox_xyxy=tbox,
                        yolo_box=bbox_to_yolo(tbox, cw, ch),
                        polygons=polys,
                        mask_area=float(np.count_nonzero(full_mask)),
                        boundary_score=_compute_boundary_score(canvas_p, full_mask),
                        interior_lab_shift=_compute_interior_lab_shift(fg_rgb, poisson_crop, fg_mask),
                    )
                )
                break

        samples.append(SyntheticSample(image_rgb=canvas_p, annotations=objs, blend_mode="poisson"))
    return samples, crops_for_vis


def main() -> None:
    det_model, seg_model, prepared, backgrounds = prepare_cutouts_for_cases()
    variants = [
        ("normal_erode0", cv2.NORMAL_CLONE, 0),
        ("normal_erode2", cv2.NORMAL_CLONE, 2),
        ("mixed_erode0", cv2.MIXED_CLONE, 0),
        ("mixed_erode2", cv2.MIXED_CLONE, 2),
    ]

    summary: dict[str, Any] = {}
    saved_vis = False

    for name, flag, erode in variants:
        all_gt = 0
        all_match = 0
        shifts: list[float] = []
        vis_crops: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for c_idx, case in enumerate(prepared):
            samps, crops = _run_poisson_variant(
                case["cutouts"], backgrounds, clone_flag=flag, erode_px=erode, num_images=15, seed=100 + c_idx
            )
            if len(vis_crops) < 20:
                vis_crops.extend(crops[: 20 - len(vis_crops)])
            rep = compute_redetection_recall(samps, det_model, case["prompts"], conf_threshold=0.25)
            all_gt += rep["total_gt_objects"]
            all_match += rep["redetected_objects"]
            shifts.extend([r["interior_lab_shift"] for r in rep["per_object_records"]])

        summary[name] = {
            "total_gt": all_gt,
            "redetected": all_match,
            "teacher_redetection_rate": round(all_match / all_gt, 4) if all_gt else 0.0,
            "mean_interior_lab_shift": round(float(np.mean(shifts)), 2) if shifts else 0.0,
            "std_interior_lab_shift": round(float(np.std(shifts)), 2) if shifts else 0.0,
        }

        if not saved_vis and vis_crops:
            # Save 20 side-by-side crops (Original Cutout | Alpha | Poisson NORMAL_CLONE)
            n = min(20, len(vis_crops))
            fig, axes = plt.subplots(n, 3, figsize=(7.5, 1.8 * n), dpi=120)
            for i in range(n):
                orig, alp, poi = vis_crops[i]
                for j, im in enumerate((orig, alp, poi)):
                    axes[i, j].imshow(im)
                    axes[i, j].axis("off")
                    if i == 0:
                        axes[i, j].set_title(["Original Cutout", "Alpha Result", "Poisson (NORMAL_CLONE)"][j], fontsize=9)
            fig.tight_layout()
            Path("docs/assets").mkdir(parents=True, exist_ok=True)
            fig.savefig("docs/assets/poisson_debug.png", dpi=120)
            plt.close(fig)
            saved_vis = True

    Path("results").mkdir(parents=True, exist_ok=True)
    with open("results/poisson_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
