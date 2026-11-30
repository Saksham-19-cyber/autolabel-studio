"""Experiment 3: CPU latency and 10ms-sampled peak RSS RAM per stage (including model load)."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import psutil

from core.demo_data import ensure_coco128, get_background_pool, load_rgb_image
from core.detector import detect_objects, load_detector, resize_max_dim
from core.segmenter import load_segmenter, segment_boxes
from core.synth import extract_cutouts, generate_synthetic_image
from experiments.common import EXPERIMENT_CASES, get_machine_specs


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _measure_stage(fn: Callable[[], Any]) -> tuple[Any, float, float, float, float]:
    """Run ``fn`` while sampling process RSS every 10 ms in a background thread.

    Returns:
        ``(result, elapsed_s, rss_before_mb, rss_after_mb, peak_rss_mb)``
    """
    proc = psutil.Process(os.getpid())
    before_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_mb = before_mb
    stop_evt = threading.Event()

    def _sampler() -> None:
        nonlocal peak_mb
        while not stop_evt.is_set():
            rss = proc.memory_info().rss / (1024.0 * 1024.0)
            if rss > peak_mb:
                peak_mb = rss
            time.sleep(0.01)

    t = threading.Thread(target=_sampler, daemon=True)
    t.start()
    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        elapsed = time.perf_counter() - t0
        stop_evt.set()
        t.join(timeout=1.0)
    after_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_mb = max(peak_mb, before_mb, after_mb)
    return result, elapsed, before_mb, after_mb, peak_mb


def run_exp3() -> dict[str, Any]:
    """Measure baseline, after-load, and 10ms-sampled peak RSS + latency per stage."""
    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    specs = get_machine_specs()
    images_dir = ensure_coco128()
    backgrounds = get_background_pool(max_count=10)

    baseline_rss_mb = round(_rss_mb(), 1)

    # Model loads measured from fresh process state
    detector_model, det_load_s, _, det_after_mb, det_load_peak_mb = _measure_stage(
        lambda: load_detector("yolov8s-worldv2.pt")
    )
    segmenter_model, seg_load_s, _, seg_after_mb, seg_load_peak_mb = _measure_stage(
        lambda: load_segmenter("FastSAM-s.pt")
    )

    # Measure uncached set_classes() vs cached prompt detection latency
    uncached_detect_times: list[float] = []
    cached_detect_times: list[float] = []
    segment_times: list[float] = []
    synth_alpha_times: list[float] = []
    synth_poisson_times: list[float] = []

    detect_peaks: list[float] = []
    segment_peaks: list[float] = []
    synth_alpha_peaks: list[float] = []
    synth_poisson_peaks: list[float] = []

    for idx, case in enumerate(EXPERIMENT_CASES):
        img_path = images_dir / case["filename"]
        if not img_path.exists():
            img_path = sorted(images_dir.glob("*.jpg"))[idx]
        rgb = load_rgb_image(img_path)

        # Cold prompt encoding (forces set_classes)
        detector_model._autolabel_prompts = None
        (res_rgb, dets), dt_cold, _, _, pk_det = _measure_stage(
            lambda: detect_objects(detector_model, rgb, prompts=case["prompts"], conf_threshold=0.25, max_dim=640)
        )
        uncached_detect_times.append(dt_cold)
        detect_peaks.append(pk_det)

        # Warm cached prompt detection (skips set_classes)
        _, dt_warm, _, _, pk_det_warm = _measure_stage(
            lambda: detect_objects(detector_model, rgb, prompts=case["prompts"], conf_threshold=0.25, max_dim=640)
        )
        cached_detect_times.append(dt_warm)
        detect_peaks.append(pk_det_warm)

        # Segment
        masks, st_s, _, _, pk_seg = _measure_stage(
            lambda: segment_boxes(segmenter_model, res_rgb, dets, imgsz=640)
        )
        segment_times.append(st_s)
        segment_peaks.append(pk_seg)

        cutouts = extract_cutouts(res_rgb, dets, masks)
        if cutouts:
            bg = backgrounds[idx % len(backgrounds)]
            _, sa_s, _, _, pk_sa = _measure_stage(
                lambda: generate_synthetic_image(
                    cutouts, bg, blend_mode="alpha", aug_strength="medium", objects_per_image=(2, 2), seed=idx
                )
            )
            synth_alpha_times.append(sa_s)
            synth_alpha_peaks.append(pk_sa)

            _, sp_s, _, _, pk_sp = _measure_stage(
                lambda: generate_synthetic_image(
                    cutouts, bg, blend_mode="poisson", aug_strength="medium", objects_per_image=(2, 2), seed=idx
                )
            )
            synth_poisson_times.append(sp_s)
            synth_poisson_peaks.append(pk_sp)

    overall_peak_mb = round(
        max([det_load_peak_mb, seg_load_peak_mb] + detect_peaks + segment_peaks + synth_alpha_peaks + synth_poisson_peaks),
        1,
    )

    stages = [
        {
            "stage": "Detect (Cold set_classes)",
            "mean_latency_s": round(float(np.mean(uncached_detect_times)), 3),
            "std_latency_s": round(float(np.std(uncached_detect_times)), 3),
            "peak_rss_mb": round(float(max(detect_peaks)), 1),
        },
        {
            "stage": "Detect (Cached Prompts)",
            "mean_latency_s": round(float(np.mean(cached_detect_times)), 3),
            "std_latency_s": round(float(np.std(cached_detect_times)), 3),
            "peak_rss_mb": round(float(max(detect_peaks)), 1),
        },
        {
            "stage": "Segment (FastSAM-s)",
            "mean_latency_s": round(float(np.mean(segment_times)), 3),
            "std_latency_s": round(float(np.std(segment_times)), 3),
            "peak_rss_mb": round(float(max(segment_peaks)), 1),
        },
        {
            "stage": "Synthesize (Alpha)",
            "mean_latency_s": round(float(np.mean(synth_alpha_times)), 3),
            "std_latency_s": round(float(np.std(synth_alpha_times)), 3),
            "peak_rss_mb": round(float(max(synth_alpha_peaks)), 1),
        },
        {
            "stage": "Synthesize (Poisson)",
            "mean_latency_s": round(float(np.mean(synth_poisson_times)), 3),
            "std_latency_s": round(float(np.std(synth_poisson_times)), 3),
            "peak_rss_mb": round(float(max(synth_poisson_peaks)), 1),
        },
    ]

    output = {
        "hardware": specs,
        "memory_summary": {
            "sampling_interval_ms": 10,
            "baseline_rss_mb": baseline_rss_mb,
            "yolo_world_load_s": round(det_load_s, 3),
            "after_yolo_world_load_mb": round(det_after_mb, 1),
            "yolo_world_load_peak_mb": round(det_load_peak_mb, 1),
            "fastsam_load_s": round(seg_load_s, 3),
            "after_fastsam_load_mb": round(seg_after_mb, 1),
            "fastsam_load_peak_mb": round(seg_load_peak_mb, 1),
            "overall_peak_rss_mb": overall_peak_mb,
            "exceeds_1gb_community_cloud": overall_peak_mb > 1024.0,
        },
        "stages": stages,
    }

    with open(results_dir / "exp3_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    with open(results_dir / "exp3_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stages[0].keys()))
        writer.writeheader()
        writer.writerows(stages)

    # Plot latency & 10ms-sampled peak RAM
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    names = [s["stage"] for s in stages]
    latencies = [s["mean_latency_s"] for s in stages]
    rams = [s["peak_rss_mb"] for s in stages]
    cols = ["#ef5350", "#42a5f5", "#ab47bc", "#66bb6a", "#ff7043"]

    bars1 = axes[0].barh(names, latencies, color=cols, edgecolor="black")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Latency per Image (s)")
    axes[0].set_title("CPU Latency (Cold vs Cached Prompts)")
    for bar, val in zip(bars1, latencies):
        axes[0].text(val + max(latencies) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}s", va="center", fontsize=9)
    axes[0].set_xlim(0, max(latencies) * 1.25)

    bars2 = axes[1].barh(names, rams, color=cols, edgecolor="black")
    axes[1].invert_yaxis()
    axes[1].axvline(1024.0, color="red", linestyle="--", linewidth=1.2, label="1 GB Community Cloud Limit")
    axes[1].set_xlabel("Peak Process RSS (MB, 10ms sampling)")
    axes[1].set_title("Peak Memory Footprint by Stage")
    axes[1].legend(loc="lower right", fontsize=8)
    for bar, val in zip(bars2, rams):
        axes[1].text(val + max(rams) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.0f} MB", va="center", fontsize=9)
    axes[1].set_xlim(0, max(max(rams), 1024.0) * 1.20)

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
