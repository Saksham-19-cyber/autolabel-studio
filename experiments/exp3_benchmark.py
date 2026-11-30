"""Experiment 3: CPU latency and peak RSS RAM per pipeline stage."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import psutil

from core.demo_data import ensure_coco128, get_background_pool, load_rgb_image
from core.detector import detect_objects, load_detector
from core.segmenter import load_segmenter, segment_boxes
from core.synth import extract_cutouts, generate_synthetic_image
from experiments.common import EXPERIMENT_CASES, get_machine_specs


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def run_exp3(
    detector_model: Any | None = None,
    segmenter_model: Any | None = None,
) -> dict[str, Any]:
    """Measure wall-clock latency (s) and peak RSS memory (MB) per stage on CPU."""
    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    specs = get_machine_specs()
    images_dir = ensure_coco128()
    backgrounds = get_background_pool(max_count=10)

    baseline_ram_mb = _rss_mb()

    t0 = time.perf_counter()
    if detector_model is None:
        detector_model = load_detector("yolov8s-worldv2.pt")
    det_load_s = time.perf_counter() - t0
    ram_after_det_load = _rss_mb()

    t0 = time.perf_counter()
    if segmenter_model is None:
        segmenter_model = load_segmenter("FastSAM-s.pt")
    seg_load_s = time.perf_counter() - t0
    ram_after_seg_load = _rss_mb()

    detect_times: list[float] = []
    segment_times: list[float] = []
    synth_alpha_times: list[float] = []
    synth_poisson_times: list[float] = []
    detect_peak_mb: list[float] = []
    segment_peak_mb: list[float] = []
    synth_peak_mb: list[float] = []

    for idx, case in enumerate(EXPERIMENT_CASES):
        img_path = images_dir / case["filename"]
        if not img_path.exists():
            img_path = sorted(images_dir.glob("*.jpg"))[idx]
        rgb = load_rgb_image(img_path)

        # Stage 1: Detect
        t0 = time.perf_counter()
        res_rgb, dets = detect_objects(
            detector_model, rgb, prompts=case["prompts"], conf_threshold=0.25, max_dim=640
        )
        detect_times.append(time.perf_counter() - t0)
        detect_peak_mb.append(_rss_mb())

        # Stage 2: Segment
        t0 = time.perf_counter()
        masks = segment_boxes(segmenter_model, res_rgb, dets, imgsz=640)
        segment_times.append(time.perf_counter() - t0)
        segment_peak_mb.append(_rss_mb())

        cutouts = extract_cutouts(res_rgb, dets, masks)
        if cutouts:
            bg = backgrounds[idx % len(backgrounds)]
            t0 = time.perf_counter()
            generate_synthetic_image(
                cutouts, bg, blend_mode="alpha", aug_strength="medium", objects_per_image=(2, 2), seed=idx
            )
            synth_alpha_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            generate_synthetic_image(
                cutouts, bg, blend_mode="poisson", aug_strength="medium", objects_per_image=(2, 2), seed=idx
            )
            synth_poisson_times.append(time.perf_counter() - t0)
            synth_peak_mb.append(_rss_mb())

    stages = [
        {
            "stage": "Detect (YOLO-World)",
            "mean_latency_s": round(float(np.mean(detect_times)), 3),
            "std_latency_s": round(float(np.std(detect_times)), 3),
            "peak_rss_mb": round(float(max(detect_peak_mb)), 1),
        },
        {
            "stage": "Segment (FastSAM-s)",
            "mean_latency_s": round(float(np.mean(segment_times)), 3),
            "std_latency_s": round(float(np.std(segment_times)), 3),
            "peak_rss_mb": round(float(max(segment_peak_mb)), 1),
        },
        {
            "stage": "Synthesize (Alpha)",
            "mean_latency_s": round(float(np.mean(synth_alpha_times)) if synth_alpha_times else 0.0, 3),
            "std_latency_s": round(float(np.std(synth_alpha_times)) if synth_alpha_times else 0.0, 3),
            "peak_rss_mb": round(float(max(synth_peak_mb)) if synth_peak_mb else _rss_mb(), 1),
        },
        {
            "stage": "Synthesize (Poisson)",
            "mean_latency_s": round(float(np.mean(synth_poisson_times)) if synth_poisson_times else 0.0, 3),
            "std_latency_s": round(float(np.std(synth_poisson_times)) if synth_poisson_times else 0.0, 3),
            "peak_rss_mb": round(float(max(synth_peak_mb)) if synth_peak_mb else _rss_mb(), 1),
        },
    ]

    output = {
        "hardware": specs,
        "model_load": {
            "baseline_rss_mb": round(baseline_ram_mb, 1),
            "yolo_world_load_s": round(det_load_s, 3),
            "rss_after_yolo_world_mb": round(ram_after_det_load, 1),
            "fastsam_load_s": round(seg_load_s, 3),
            "rss_after_fastsam_mb": round(ram_after_seg_load, 1),
        },
        "stages": stages,
    }

    with open(results_dir / "exp3_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    with open(results_dir / "exp3_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stages[0].keys()))
        writer.writeheader()
        writer.writerows(stages)

    # Plot latency and peak RAM
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    names = [s["stage"] for s in stages]
    latencies = [s["mean_latency_s"] for s in stages]
    rams = [s["peak_rss_mb"] for s in stages]

    bars1 = axes[0].barh(names, latencies, color=["#42a5f5", "#ab47bc", "#66bb6a", "#ff7043"], edgecolor="black")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Latency per Image (s)")
    axes[0].set_title("CPU Latency by Stage (640px max)")
    for bar, val in zip(bars1, latencies):
        axes[0].text(val + max(latencies) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}s", va="center", fontsize=9)
    axes[0].set_xlim(0, max(latencies) * 1.22 if max(latencies) > 0 else 1.0)

    bars2 = axes[1].barh(names, rams, color=["#42a5f5", "#ab47bc", "#66bb6a", "#ff7043"], edgecolor="black")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Peak Process RSS (MB)")
    axes[1].set_title("Peak Memory Footprint by Stage")
    for bar, val in zip(bars2, rams):
        axes[1].text(val + max(rams) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.0f} MB", va="center", fontsize=9)
    axes[1].set_xlim(0, max(rams) * 1.22 if max(rams) > 0 else 1000.0)

    fig.suptitle(
        f"CPU Benchmark ({specs['processor']} | {specs['total_ram_gb']} GB RAM)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(assets_dir / "exp3_latency_ram.png", dpi=150)
    plt.close(fig)

    return output


if __name__ == "__main__":
    res = run_exp3()
    print(json.dumps(res, indent=2))
