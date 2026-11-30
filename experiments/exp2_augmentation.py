"""Experiment 2: Augmentation strength sweep (32 source imgs, 100 imgs/level, cluster CIs)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from core.metrics import (
    bootstrap_recall_ci,
    cluster_bootstrap_ci,
    compute_dataset_stats,
    compute_redetection_recall,
)
from core.synth import generate_dataset
from experiments.common import TARGET_CLASSES, prepare_large_cutout_pool


def run_exp2(num_images: int = 100) -> dict[str, Any]:
    """Sweep low/medium/high augmentation strength on 32-source-image pool."""
    pool = prepare_large_cutout_pool(conf_threshold=0.25, num_source_images=32)
    det_model = pool["detector"]
    all_cutouts = pool["all_cutouts"]
    clean_bgs = pool["clean_backgrounds"]

    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    strengths = ["low", "medium", "high"]
    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    areas_by_strength: dict[str, list[float]] = {}

    for strength in strengths:
        samples = generate_dataset(
            cutouts=all_cutouts,
            backgrounds=clean_bgs,
            num_images=num_images,
            blend_mode="alpha",
            aug_strength=strength,  # type: ignore[arg-type]
            objects_per_image=(1, 3),
            max_overlap_iou=0.25,
            max_dim=640,
            base_seed=500,
        )
        stats = compute_dataset_stats(samples)
        rep = compute_redetection_recall(
            samples=samples,
            detector_model=det_model,
            prompts=TARGET_CLASSES,
            conf_threshold=0.25,
            iou_threshold=0.30,
            max_dim=640,
        )
        recs = rep["per_object_records"]
        src_lo, src_hi = cluster_bootstrap_ci(recs, "source_image_id", n_resamples=1000, seed=42)
        cut_lo, cut_hi = cluster_bootstrap_ci(recs, "cutout_id", n_resamples=1000, seed=42)
        img_lo, img_hi = bootstrap_recall_ci(rep["per_image_matched"], rep["per_image_total"], n_resamples=1000, seed=42)

        sd = stats["size_distribution"]
        areas_by_strength[strength] = sd["normalized_areas"]

        row = {
            "aug_strength": strength,
            "num_images": stats["num_images"],
            "total_gt_objects": rep["total_gt_objects"],
            "redetected_objects": rep["redetected_objects"],
            "teacher_redetection_rate": round(rep["redetection_recall"], 4),
            "ci_source_low": round(src_lo, 4),
            "ci_source_high": round(src_hi, 4),
            "ci_cutout_low": round(cut_lo, 4),
            "ci_cutout_high": round(cut_hi, 4),
            "ci_synth_img_low": round(img_lo, 4),
            "ci_synth_img_high": round(img_hi, 4),
            "mean_norm_area": round(sd["mean_norm_area"], 4),
            "std_norm_area": round(float(np.std(sd["normalized_areas"])), 4) if sd["normalized_areas"] else 0.0,
            "small_count": sd["small_count"],
            "medium_count": sd["medium_count"],
            "large_count": sd["large_count"],
        }
        summary[strength] = row
        csv_rows.append(row)

    with open(results_dir / "exp2_augmentation.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary}, f, indent=2)

    with open(results_dir / "exp2_augmentation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    rates = [summary[s]["teacher_redetection_rate"] * 100.0 for s in strengths]
    err_lo = [(summary[s]["teacher_redetection_rate"] - summary[s]["ci_source_low"]) * 100.0 for s in strengths]
    err_hi = [(summary[s]["ci_source_high"] - summary[s]["teacher_redetection_rate"]) * 100.0 for s in strengths]

    bars = axes[0].bar(strengths, rates, yerr=[err_lo, err_hi], capsize=6, color=["#66bb6a", "#ffa726", "#ef5350"], edgecolor="black", width=0.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Teacher Re-Detection Rate (%)")
    axes[0].set_title("Teacher Rate (95% Source-Image Bootstrap CI)")
    for bar, val, eh in zip(bars, rates, err_hi):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + eh + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")

    box_data = [areas_by_strength[s] for s in strengths]
    bp = axes[1].boxplot(box_data, tick_labels=strengths, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#66bb6a", "#ffa726", "#ef5350"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_ylabel("Normalized Object Area (w * h)")
    axes[1].set_title("Object-Size Distribution (With Scale Cap)")

    fig.suptitle(f"Augmentation Sweep ({num_images} imgs/level, {len(all_cutouts)} cutouts)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "exp2_aug_sweep.png", dpi=150)
    plt.close(fig)

    return {"summary": summary}


if __name__ == "__main__":
    res = run_exp2()
    print(json.dumps(res["summary"], indent=2))
