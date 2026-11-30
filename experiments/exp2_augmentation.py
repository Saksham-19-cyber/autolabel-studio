"""Experiment 2: Augmentation strength sweep (102 imgs/level, 95% bootstrap CI)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from core.metrics import bootstrap_recall_ci, compute_dataset_stats, compute_redetection_recall
from core.synth import generate_dataset
from experiments.common import prepare_cutouts_for_cases


def run_exp2(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    prepared: list[dict[str, Any]] | None = None,
    backgrounds: list[np.ndarray] | None = None,
    images_per_case: int = 34,
) -> dict[str, Any]:
    """Sweep low/medium/high augmentation strength (>=100 imgs/level) with 95% CIs."""
    if prepared is None or backgrounds is None or detector_model is None:
        detector_model, segmenter_model, prepared, backgrounds = prepare_cutouts_for_cases(
            detector_model, segmenter_model
        )

    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    strengths = ["low", "medium", "high"]
    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    areas_by_strength: dict[str, list[float]] = {}

    for strength in strengths:
        all_gt = 0
        all_matched = 0
        all_areas: list[float] = []
        img_matched_list: list[int] = []
        img_total_list: list[int] = []
        small_c = 0
        med_c = 0
        large_c = 0
        num_imgs = 0

        for c_idx, case in enumerate(prepared):
            if not case["cutouts"]:
                continue
            samples = generate_dataset(
                cutouts=case["cutouts"],
                backgrounds=backgrounds,
                num_images=images_per_case,
                blend_mode="alpha",
                aug_strength=strength,  # type: ignore[arg-type]
                objects_per_image=(1, 3),
                max_overlap_iou=0.25,
                max_dim=640,
                base_seed=500 + c_idx * 100,
            )
            stats = compute_dataset_stats(samples)
            recall_info = compute_redetection_recall(
                samples=samples,
                detector_model=detector_model,
                prompts=case["prompts"],
                conf_threshold=0.25,
                iou_threshold=0.30,
                max_dim=640,
            )

            num_imgs += stats["num_images"]
            all_gt += recall_info["total_gt_objects"]
            all_matched += recall_info["redetected_objects"]
            img_matched_list.extend(recall_info["per_image_matched"])
            img_total_list.extend(recall_info["per_image_total"])
            sd = stats["size_distribution"]
            all_areas.extend(sd["normalized_areas"])
            small_c += sd["small_count"]
            med_c += sd["medium_count"]
            large_c += sd["large_count"]

        rate = (all_matched / all_gt) if all_gt > 0 else 0.0
        ci_low, ci_high = bootstrap_recall_ci(img_matched_list, img_total_list, n_resamples=1000, seed=42)
        mean_area = float(np.mean(all_areas)) if all_areas else 0.0
        std_area = float(np.std(all_areas)) if all_areas else 0.0
        areas_by_strength[strength] = all_areas

        row = {
            "aug_strength": strength,
            "num_images": num_imgs,
            "total_gt_objects": all_gt,
            "redetected_objects": all_matched,
            "teacher_redetection_rate": round(rate, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "mean_norm_area": round(mean_area, 4),
            "std_norm_area": round(std_area, 4),
            "small_count": small_c,
            "medium_count": med_c,
            "large_count": large_c,
        }
        summary[strength] = row
        csv_rows.append(row)

    with open(results_dir / "exp2_augmentation.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary}, f, indent=2)

    if csv_rows:
        with open(results_dir / "exp2_augmentation.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Plot 2-panel chart with 95% bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    rates = [summary[s]["teacher_redetection_rate"] * 100.0 for s in strengths]
    err_low = [(summary[s]["teacher_redetection_rate"] - summary[s]["ci_95_low"]) * 100.0 for s in strengths]
    err_high = [(summary[s]["ci_95_high"] - summary[s]["teacher_redetection_rate"]) * 100.0 for s in strengths]

    bars = axes[0].bar(
        strengths,
        rates,
        yerr=[err_low, err_high],
        capsize=6,
        color=["#66bb6a", "#ffa726", "#ef5350"],
        edgecolor="black",
        width=0.5,
    )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Teacher Re-Detection Rate (%)")
    axes[0].set_title("Teacher Re-Detection Rate (95% Bootstrap CI)")
    for bar, val, eh in zip(bars, rates, err_high):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + eh + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")

    box_data = [areas_by_strength[s] for s in strengths]
    bp = axes[1].boxplot(box_data, tick_labels=strengths, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#66bb6a", "#ffa726", "#ef5350"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_ylabel("Normalized Object Area (w * h)")
    axes[1].set_title("Object-Size Distribution (With Scale Cap)")

    fig.suptitle(
        f"Augmentation Strength Sweep ({summary['low']['num_images']} synthetic images/level)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(assets_dir / "exp2_aug_sweep.png", dpi=150)
    plt.close(fig)

    return {"summary": summary}


if __name__ == "__main__":
    res = run_exp2()
    print(json.dumps(res["summary"], indent=2))
