"""Experiment 1: Alpha vs Poisson blending (102 imgs/mode, 95% bootstrap CI) + Color-Bleed Cause Test."""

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


def run_exp1(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    prepared: list[dict[str, Any]] | None = None,
    backgrounds: list[np.ndarray] | None = None,
    images_per_case: int = 34,
) -> dict[str, Any]:
    """Run Alpha vs Poisson blending comparison (>=100 imgs/setting) and LAB color-bleed test."""
    if prepared is None or backgrounds is None or detector_model is None:
        detector_model, segmenter_model, prepared, backgrounds = prepare_cutouts_for_cases(
            detector_model, segmenter_model
        )

    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    summary_by_mode: dict[str, Any] = {}
    object_records_by_mode: dict[str, list[dict[str, Any]]] = {"alpha": [], "poisson": []}

    for mode in ("alpha", "poisson"):
        all_gt = 0
        all_matched = 0
        all_flagged = 0
        all_imgs = 0
        all_fallbacks = 0
        boundary_scores: list[float] = []
        img_matched_list: list[int] = []
        img_total_list: list[int] = []
        case_details: list[dict[str, Any]] = []

        for c_idx, case in enumerate(prepared):
            if not case["cutouts"]:
                continue
            samples = generate_dataset(
                cutouts=case["cutouts"],
                backgrounds=backgrounds,
                num_images=images_per_case,
                blend_mode=mode,  # type: ignore[arg-type]
                aug_strength="medium",
                objects_per_image=(1, 3),
                max_overlap_iou=0.25,
                max_dim=640,
                base_seed=100 + c_idx * 100,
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

            all_gt += recall_info["total_gt_objects"]
            all_matched += recall_info["redetected_objects"]
            all_flagged += stats["blend_quality"]["flagged_count"]
            all_imgs += stats["num_images"]
            all_fallbacks += stats["blend_quality"]["poisson_fallback_images"]
            boundary_scores.extend(stats["blend_quality"]["boundary_scores"])
            img_matched_list.extend(recall_info["per_image_matched"])
            img_total_list.extend(recall_info["per_image_total"])
            for rec in recall_info["per_object_records"]:
                rec["blend_mode"] = mode
                object_records_by_mode[mode].append(rec)

            gt_n = recall_info["total_gt_objects"]
            row = {
                "blend_mode": mode,
                "case": case["name"],
                "prompts": ", ".join(case["prompts"]),
                "num_images": stats["num_images"],
                "total_gt_objects": gt_n,
                "redetected_objects": recall_info["redetected_objects"],
                "teacher_redetection_rate": round(recall_info["redetection_recall"], 4) if gt_n >= 20 else None,
                "ci_95_low": round(recall_info["ci_95_low"], 4) if gt_n >= 20 else None,
                "ci_95_high": round(recall_info["ci_95_high"], 4) if gt_n >= 20 else None,
                "flagged_count": stats["blend_quality"]["flagged_count"],
                "flagged_fraction": round(stats["blend_quality"]["flagged_fraction"], 4),
                "mean_boundary_score": round(stats["blend_quality"]["mean_boundary_score"], 2),
                "poisson_fallback_images": stats["blend_quality"]["poisson_fallback_images"],
            }
            rows.append(row)
            case_details.append(row)

        overall_rate = (all_matched / all_gt) if all_gt > 0 else 0.0
        ci_low, ci_high = bootstrap_recall_ci(img_matched_list, img_total_list, n_resamples=1000, seed=42)
        overall_flagged_frac = (all_flagged / all_imgs) if all_imgs > 0 else 0.0
        mean_b_score = float(np.mean(boundary_scores)) if boundary_scores else 0.0

        summary_by_mode[mode] = {
            "num_images": all_imgs,
            "total_gt_objects": all_gt,
            "redetected_objects": all_matched,
            "teacher_redetection_rate": round(overall_rate, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "flagged_count": all_flagged,
            "flagged_fraction": round(overall_flagged_frac, 4),
            "mean_boundary_score": round(mean_b_score, 2),
            "poisson_fallback_images": all_fallbacks,
            "cases": case_details,
        }

    output = {"summary": summary_by_mode, "per_case": rows}
    with open(results_dir / "exp1_blending.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    if rows:
        with open(results_dir / "exp1_blending.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Plot Exp 1 with 95% bootstrap CI error bars
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    modes = ["alpha", "poisson"]
    rates = [summary_by_mode[m]["teacher_redetection_rate"] * 100.0 for m in modes]
    err_low = [(summary_by_mode[m]["teacher_redetection_rate"] - summary_by_mode[m]["ci_95_low"]) * 100.0 for m in modes]
    err_high = [(summary_by_mode[m]["ci_95_high"] - summary_by_mode[m]["teacher_redetection_rate"]) * 100.0 for m in modes]
    flagged = [summary_by_mode[m]["flagged_fraction"] * 100.0 for m in modes]
    b_scores = [summary_by_mode[m]["mean_boundary_score"] for m in modes]

    colors = ["#33b5e5", "#ff7043"]
    bars1 = axes[0].bar(
        modes,
        rates,
        yerr=[err_low, err_high],
        capsize=6,
        color=colors,
        edgecolor="black",
        width=0.5,
    )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Teacher Re-Detection Rate (%)")
    axes[0].set_title("Teacher Re-Detection Rate (95% Bootstrap CI)")
    for bar, val, eh in zip(bars1, rates, err_high):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + eh + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")

    bars2 = axes[1].bar(modes, flagged, color=colors, edgecolor="black", width=0.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Flagged Blend-Artifact Rate (%)")
    axes[1].set_title("Flagged Poorly Blended Images")
    for bar, val, bs in zip(bars2, flagged, b_scores):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.1f}%\n(edge={bs:.1f})",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        f"Alpha vs Poisson Blending ({summary_by_mode['alpha']['num_images']} synthetic images/mode)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(assets_dir / "exp1_blending_comparison.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # CAUSE TEST: Interior LAB Color Shift vs Teacher Re-Detection
    # ------------------------------------------------------------------
    all_objs = object_records_by_mode["alpha"] + object_records_by_mode["poisson"]
    cause_summary: dict[str, Any] = {}
    for m in modes:
        recs = object_records_by_mode[m]
        shifts = np.array([r["interior_lab_shift"] for r in recs], dtype=np.float64)
        det_shifts = np.array([r["interior_lab_shift"] for r in recs if r["redetected"]], dtype=np.float64)
        miss_shifts = np.array([r["interior_lab_shift"] for r in recs if not r["redetected"]], dtype=np.float64)
        cause_summary[m] = {
            "count": len(recs),
            "mean_interior_lab_shift": round(float(shifts.mean()), 2) if len(shifts) else 0.0,
            "std_interior_lab_shift": round(float(shifts.std()), 2) if len(shifts) else 0.0,
            "detected_mean_lab_shift": round(float(det_shifts.mean()), 2) if len(det_shifts) else None,
            "missed_mean_lab_shift": round(float(miss_shifts.mean()), 2) if len(miss_shifts) else None,
        }

    all_shifts = np.array([r["interior_lab_shift"] for r in all_objs], dtype=np.float64)
    all_det = np.array([1.0 if r["redetected"] else 0.0 for r in all_objs], dtype=np.float64)
    pearson_r = float(np.corrcoef(all_shifts, all_det)[0, 1]) if len(all_shifts) > 2 and np.std(all_shifts) > 0 else 0.0

    cause_output = {
        "by_mode": cause_summary,
        "pooled_pearson_r_lab_shift_vs_redetect": round(pearson_r, 4),
        "total_objects": len(all_objs),
    }
    with open(results_dir / "exp_color_bleed.json", "w", encoding="utf-8") as f:
        json.dump(cause_output, f, indent=2)

    fig_c, axes_c = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    a_shifts = [r["interior_lab_shift"] for r in object_records_by_mode["alpha"]]
    p_shifts = [r["interior_lab_shift"] for r in object_records_by_mode["poisson"]]
    bp = axes_c[0].boxplot([a_shifts, p_shifts], tick_labels=["alpha", "poisson"], patch_artist=True)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes_c[0].set_ylabel("Interior LAB Color Shift (L2)")
    axes_c[0].set_title("Interior LAB Shift: Alpha vs Poisson")

    det_all = [r["interior_lab_shift"] for r in all_objs if r["redetected"]]
    miss_all = [r["interior_lab_shift"] for r in all_objs if not r["redetected"]]
    bp2 = axes_c[1].boxplot([det_all, miss_all], tick_labels=["Re-Detected", "Missed"], patch_artist=True)
    for patch, col in zip(bp2["boxes"], ["#66bb6a", "#ef5350"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes_c[1].set_ylabel("Interior LAB Color Shift (L2)")
    axes_c[1].set_title(f"LAB Shift vs Re-Detection (r = {pearson_r:.3f})")

    fig_c.suptitle("Color-Bleed Cause Test: Interior LAB Shift vs Teacher Re-Detection", fontsize=11.5, fontweight="bold")
    fig_c.tight_layout()
    fig_c.savefig(assets_dir / "exp_color_bleed.png", dpi=150)
    plt.close(fig_c)

    return {"exp1": output, "cause_test": cause_output}


if __name__ == "__main__":
    res = run_exp1()
    print(json.dumps(res["exp1"]["summary"], indent=2))
    print(json.dumps(res["cause_test"], indent=2))
