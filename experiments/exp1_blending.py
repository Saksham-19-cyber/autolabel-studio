"""Experiment 1: Alpha vs Poisson blending (32 source imgs, 100 synth imgs/mode, within-mode LAB shift)."""

from __future__ import annotations

import csv
import json
from collections import Counter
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


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def run_exp1(num_images: int = 100) -> dict[str, Any]:
    """Run Alpha vs Poisson blending on 32-source-image pool + within-mode LAB correlation."""
    pool = prepare_large_cutout_pool(conf_threshold=0.25, num_source_images=32)
    det_model = pool["detector"]
    all_cutouts = pool["all_cutouts"]
    clean_bgs = pool["clean_backgrounds"]

    cutouts_per_class = Counter(c.class_name for c in all_cutouts)

    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    summary_by_mode: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    recs_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in ("alpha", "poisson"):
        samples = generate_dataset(
            cutouts=all_cutouts,
            backgrounds=clean_bgs,
            num_images=num_images,
            blend_mode=mode,  # type: ignore[arg-type]
            aug_strength="medium",
            objects_per_image=(1, 3),
            max_overlap_iou=0.25,
            max_dim=640,
            base_seed=100,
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
        recs_by_mode[mode] = recs

        src_lo, src_hi = cluster_bootstrap_ci(recs, "source_image_id", n_resamples=1000, seed=42)
        cut_lo, cut_hi = cluster_bootstrap_ci(recs, "cutout_id", n_resamples=1000, seed=42)
        img_lo, img_hi = bootstrap_recall_ci(rep["per_image_matched"], rep["per_image_total"], n_resamples=1000, seed=42)

        # Only report per-class percentage if >= 20 distinct cutouts
        per_class_report: dict[str, Any] = {}
        for cls_name in TARGET_CLASSES:
            cls_recs = [r for r in recs if r["class_name"] == cls_name]
            n_distinct = cutouts_per_class.get(cls_name, 0)
            n_placed = len(cls_recs)
            n_det = sum(1 for r in cls_recs if r["redetected"])
            per_class_report[cls_name] = {
                "distinct_cutouts": n_distinct,
                "placed_objects": n_placed,
                "redetected": n_det,
                "teacher_redetection_rate": round(n_det / n_placed, 4) if (n_distinct >= 20 and n_placed > 0) else None,
            }

        row = {
            "blend_mode": mode,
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
            "flagged_count": stats["blend_quality"]["flagged_count"],
            "flagged_fraction": round(stats["blend_quality"]["flagged_fraction"], 4),
            "mean_boundary_score": round(stats["blend_quality"]["mean_boundary_score"], 2),
            "poisson_fallback_images": stats["blend_quality"]["poisson_fallback_images"],
        }
        csv_rows.append(row)
        summary_by_mode[mode] = {**row, "per_class": per_class_report}

    with open(results_dir / "exp1_blending.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_images": len(pool["source_records"]),
                "distinct_cutouts": len(all_cutouts),
                "cutouts_per_class": dict(cutouts_per_class),
                "summary": summary_by_mode,
            },
            f,
            indent=2,
        )

    with open(results_dir / "exp1_blending.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Plot Exp 1 with Source-Image Cluster Bootstrap 95% CIs
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    modes = ["alpha", "poisson"]
    rates = [summary_by_mode[m]["teacher_redetection_rate"] * 100.0 for m in modes]
    err_lo = [(summary_by_mode[m]["teacher_redetection_rate"] - summary_by_mode[m]["ci_source_low"]) * 100.0 for m in modes]
    err_hi = [(summary_by_mode[m]["ci_source_high"] - summary_by_mode[m]["teacher_redetection_rate"]) * 100.0 for m in modes]
    flagged = [summary_by_mode[m]["flagged_fraction"] * 100.0 for m in modes]
    b_scores = [summary_by_mode[m]["mean_boundary_score"] for m in modes]

    colors = ["#33b5e5", "#ff7043"]
    bars1 = axes[0].bar(modes, rates, yerr=[err_lo, err_hi], capsize=6, color=colors, edgecolor="black", width=0.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Teacher Re-Detection Rate (%)")
    axes[0].set_title("Teacher Rate (95% Source-Image Bootstrap CI)")
    for bar, val, eh in zip(bars1, rates, err_hi):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + eh + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")

    bars2 = axes[1].bar(modes, flagged, color=colors, edgecolor="black", width=0.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Flagged Blend-Artifact Rate (%)")
    axes[1].set_title("Flagged Poorly Blended Images")
    for bar, val, bs in zip(bars2, flagged, b_scores):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%\n(edge={bs:.1f})", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle(f"Alpha vs Poisson ({num_images} imgs/mode, {len(all_cutouts)} cutouts from 32 source imgs)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "exp1_blending_comparison.png", dpi=150)
    plt.close(fig)

    # Within-mode Color-Bleed Analysis (NOT pooled, to avoid blend-mode confounding)
    within_mode: dict[str, Any] = {}
    for m in modes:
        recs = recs_by_mode[m]
        shifts = np.array([r["interior_lab_shift"] for r in recs], dtype=np.float64)
        det = np.array([1.0 if r["redetected"] else 0.0 for r in recs], dtype=np.float64)
        det_s = shifts[det == 1.0]
        miss_s = shifts[det == 0.0]
        within_mode[m] = {
            "count": len(recs),
            "mean_interior_lab_shift": round(float(shifts.mean()), 2) if len(shifts) else 0.0,
            "std_interior_lab_shift": round(float(shifts.std()), 2) if len(shifts) else 0.0,
            "detected_mean_lab_shift": round(float(det_s.mean()), 2) if len(det_s) else None,
            "missed_mean_lab_shift": round(float(miss_s.mean()), 2) if len(miss_s) else None,
            "within_mode_pearson_r": round(_pearson_r(shifts, det), 4),
        }

    with open(results_dir / "exp_color_bleed.json", "w", encoding="utf-8") as f:
        json.dump({"within_mode": within_mode}, f, indent=2)

    fig_c, axes_c = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    for ax, m, col in zip(axes_c, modes, colors):
        recs = recs_by_mode[m]
        det_vals = [r["interior_lab_shift"] for r in recs if r["redetected"]]
        miss_vals = [r["interior_lab_shift"] for r in recs if not r["redetected"]]
        bp = ax.boxplot([det_vals, miss_vals], tick_labels=["Re-Detected", "Missed"], patch_artist=True)
        for patch, c in zip(bp["boxes"], ["#66bb6a", "#ef5350"]):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_ylabel("Interior LAB Color Shift (L2)")
        ax.set_title(f"{m.capitalize()} Only (within-mode r = {within_mode[m]['within_mode_pearson_r']:.3f})")

    fig_c.suptitle("Within-Mode Interior LAB Shift vs Teacher Re-Detection", fontsize=11.5, fontweight="bold")
    fig_c.tight_layout()
    fig_c.savefig(assets_dir / "exp_color_bleed.png", dpi=150)
    plt.close(fig_c)

    return {"exp1": summary_by_mode, "color_bleed_within_mode": within_mode}


if __name__ == "__main__":
    res = run_exp1()
    print(json.dumps(res, indent=2))
