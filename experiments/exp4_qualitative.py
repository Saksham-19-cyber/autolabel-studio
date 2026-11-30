"""Experiment 4: Qualitative pipeline grid and honest failure-case gallery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from core.detector import detect_objects, draw_detections
from core.metrics import compute_redetection_recall
from core.synth import generate_dataset, generate_synthetic_image
from experiments.common import prepare_cutouts_for_cases


def run_exp4(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    prepared: list[dict[str, Any]] | None = None,
    backgrounds: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Generate qualitative pipeline grid and failure-case gallery."""
    if prepared is None or backgrounds is None or detector_model is None:
        detector_model, segmenter_model, prepared, backgrounds = prepare_cutouts_for_cases(
            detector_model, segmenter_model
        )

    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Qualitative 3x5 Grid
    n_rows = min(3, len(prepared))
    fig, axes = plt.subplots(n_rows, 5, figsize=(16, 3.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "1. Input (<=640px)",
        "2. YOLO-World Boxes",
        "3. FastSAM Masks",
        "4. Synthetic (Alpha)",
        "5. Synthetic (Poisson)",
    ]

    for r_idx, case in enumerate(prepared[:n_rows]):
        src = case["source_rgb"]
        dets = case["detections"]
        masks = case["masks"]
        cutouts = case["cutouts"]
        bg = backgrounds[r_idx % len(backgrounds)]

        vis_boxes = draw_detections(src, dets, masks=None)
        vis_masks = draw_detections(src, dets, masks=masks, alpha=0.5)

        if cutouts:
            syn_alpha = generate_synthetic_image(
                cutouts, bg, blend_mode="alpha", aug_strength="medium", objects_per_image=(2, 2), seed=42 + r_idx
            ).image_rgb
            syn_poisson = generate_synthetic_image(
                cutouts, bg, blend_mode="poisson", aug_strength="medium", objects_per_image=(2, 2), seed=42 + r_idx
            ).image_rgb
        else:
            syn_alpha = bg
            syn_poisson = bg

        panels = [src, vis_boxes, vis_masks, syn_alpha, syn_poisson]
        for c_idx, panel in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(panel)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold")
        axes[r_idx, 0].set_ylabel(case["name"], fontsize=9)

    fig.suptitle("End-to-End Qualitative Pipeline: Input -> Detect -> Segment -> Synthesize", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "qualitative_grid.png", dpi=150)
    plt.close(fig)

    # 2. Failure-case gallery (honest inspection of real edge cases)
    failure_records: list[dict[str, Any]] = []
    failure_images: list[tuple[np.ndarray, str]] = []

    # Collect candidates across cases
    all_alpha_samples = []
    all_poisson_samples = []
    for c_idx, case in enumerate(prepared):
        if not case["cutouts"]:
            continue
        a_samps = generate_dataset(
            case["cutouts"], backgrounds, num_images=6, blend_mode="alpha", aug_strength="high", base_seed=700 + c_idx * 20
        )
        p_samps = generate_dataset(
            case["cutouts"], backgrounds, num_images=6, blend_mode="poisson", aug_strength="high", base_seed=700 + c_idx * 20
        )
        for s in a_samps:
            rec = compute_redetection_recall([s], detector_model, case["prompts"], conf_threshold=0.25, iou_threshold=0.30)
            all_alpha_samples.append((s, case["prompts"], rec["redetection_recall"]))
        for s in p_samps:
            rec = compute_redetection_recall([s], detector_model, case["prompts"], conf_threshold=0.25, iou_threshold=0.30)
            all_poisson_samples.append((s, case["prompts"], rec["redetection_recall"]))

    # Failure 1: Highest boundary discontinuity (harsh cutout/color mismatch)
    if all_alpha_samples:
        worst_edge = max(all_alpha_samples, key=lambda x: x[0].boundary_discontinuity)
        s, prompts, rec = worst_edge
        caption = (
            f"Harsh Edge / Lighting Mismatch (Alpha)\n"
            f"edge_jump={s.boundary_discontinuity:.1f}, recall={rec*100:.0f}%\n"
            f"Cutout lighting differs strongly from background."
        )
        failure_images.append((s.image_rgb, caption))
        failure_records.append({"type": "harsh_edge_alpha", "boundary_score": round(s.boundary_discontinuity, 2), "recall": rec})

    # Failure 2: Poisson color bleed / dark halo when background has high contrast
    if all_poisson_samples:
        worst_poisson = max(all_poisson_samples, key=lambda x: x[0].boundary_discontinuity)
        s, prompts, rec = worst_poisson
        caption = (
            f"Poisson Gradient Bleed / Color Shift\n"
            f"edge_jump={s.boundary_discontinuity:.1f}, recall={rec*100:.0f}%\n"
            f"seamlessClone mixes high-contrast bg colors into object."
        )
        failure_images.append((s.image_rgb, caption))
        failure_records.append({"type": "poisson_color_bleed", "boundary_score": round(s.boundary_discontinuity, 2), "recall": rec})

    # Failure 3: Missed re-detection under high augmentation (small scale / rotation)
    combined = all_alpha_samples + all_poisson_samples
    if combined:
        missed = min(combined, key=lambda x: x[2])
        s, prompts, rec = missed
        _, preds = detect_objects(detector_model, s.image_rgb, prompts=prompts, conf_threshold=0.25)
        vis_missed = draw_detections(s.image_rgb, preds)
        caption = (
            f"Missed Re-Detection (High Aug)\n"
            f"GT={len(s.annotations)}, Pred={len(preds)}, recall={rec*100:.0f}%\n"
            f"Extreme rotation/downscaling hurts detector recall."
        )
        failure_images.append((vis_missed, caption))
        failure_records.append({"type": "missed_redetection", "gt_count": len(s.annotations), "pred_count": len(preds), "recall": rec})

    if failure_images:
        fig2, axes2 = plt.subplots(1, len(failure_images), figsize=(5 * len(failure_images), 4.5), dpi=150)
        if len(failure_images) == 1:
            axes2 = [axes2]
        for ax, (img, cap) in zip(axes2, failure_images):
            ax.imshow(img)
            ax.set_title(cap, fontsize=9)
            ax.axis("off")
        fig2.suptitle("Failure-Case Gallery: Where Synthetic Composition & Detection Break", fontsize=11, fontweight="bold")
        fig2.tight_layout()
        fig2.savefig(assets_dir / "failure_cases.png", dpi=150)
        plt.close(fig2)

    with open(results_dir / "exp4_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump({"failures": failure_records}, f, indent=2)

    return {"failures": failure_records}


if __name__ == "__main__":
    res = run_exp4()
    print(json.dumps(res, indent=2))
