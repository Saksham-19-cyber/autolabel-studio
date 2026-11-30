"""Experiment 1: Alpha vs Poisson blending (re-detection recall & blend quality flags)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from core.metrics import compute_dataset_stats, compute_redetection_recall
from core.synth import generate_dataset
from experiments.common import prepare_cutouts_for_cases


def run_exp1(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
    prepared: list[dict[str, Any]] | None = None,
    backgrounds: list[np.ndarray] | None = None,
    images_per_case: int = 12,
) -> dict[str, Any]:
    """Run Alpha vs Poisson blending comparison across 3+ prompt cases (>=30 imgs/setting)."""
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

    for mode in ("alpha", "poisson"):
        all_gt = 0
        all_matched = 0
        all_flagged = 0
        all_imgs = 0
        all_fallbacks = 0
        boundary_scores: list[float] = []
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
                base_seed=100 + c_idx * 50,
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

            row = {
                "blend_mode": mode,
                "case": case["name"],
                "prompts": ", ".join(case["prompts"]),
                "num_images": stats["num_images"],
                "total_gt_objects": recall_info["total_gt_objects"],
                "redetected_objects": recall_info["redetected_objects"],
                "redetection_recall": round(recall_info["redetection_recall"], 4),
                "flagged_count": stats["blend_quality"]["flagged_count"],
                "flagged_fraction": round(stats["blend_quality"]["flagged_fraction"], 4),
                "mean_boundary_score": round(stats["blend_quality"]["mean_boundary_score"], 2),
                "poisson_fallback_images": stats["blend_quality"]["poisson_fallback_images"],
            }
            rows.append(row)
            case_details.append(row)

        overall_recall = (all_matched / all_gt) if all_gt > 0 else 0.0
        overall_flagged_frac = (all_flagged / all_imgs) if all_imgs > 0 else 0.0
        mean_b_score = float(np.mean(boundary_scores)) if boundary_scores else 0.0
        summary_by_mode[mode] = {
            "num_images": all_imgs,
            "total_gt_objects": all_gt,
            "redetected_objects": all_matched,
            "redetection_recall": round(overall_recall, 4),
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

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    modes = ["alpha", "poisson"]
    recalls = [summary_by_mode[m]["redetection_recall"] * 100.0 for m in modes]
    flagged = [summary_by_mode[m]["flagged_fraction"] * 100.0 for m in modes]
    b_scores = [summary_by_mode[m]["mean_boundary_score"] for m in modes]

    colors = ["#33b5e5", "#ff7043"]
    bars1 = axes[0].bar(modes, recalls, color=colors, edgecolor="black", width=0.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Re-Detection Recall (%)")
    axes[0].set_title("Object Re-Detection Recall (IoU >= 0.30)")
    for bar, val in zip(bars1, recalls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

    bars2 = axes[1].bar(modes, flagged, color=colors, edgecolor="black", width=0.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Flagged Blend-Artifact Rate (%)")
    axes[1].set_title("Flagged Poorly Blended Images")
    for bar, val, bs in zip(bars2, flagged, b_scores):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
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

    return output


if __name__ == "__main__":
    res = run_exp1()
    print(json.dumps(res["summary"], indent=2))
