"""Experiment 4 (Domain Gap): 3 seeds x 5 conditions on leak-free, target-filtered COCO128."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

from core.demo_data import load_rgb_image
from core.synth import generate_dataset
from experiments.common import (
    COCO_TO_LOCAL,
    TARGET_CLASSES,
    prepare_large_cutout_pool,
)


def _remap_coco_label_file(src_txt: Path, dst_txt: Path) -> int:
    """Remap COCO80 labels to local 0..4 classes. Returns number of kept boxes."""
    if not src_txt.exists():
        return 0
    lines_out: list[str] = []
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        coco_cls = int(parts[0])
        if coco_cls in COCO_TO_LOCAL:
            lines_out.append(f"{COCO_TO_LOCAL[coco_cls]} {' '.join(parts[1:5])}")
    if lines_out:
        dst_txt.write_text("\n".join(lines_out), encoding="utf-8")
    return len(lines_out)


def _count_unlabeled_target_objects(bg_paths: list[Path], labels_dir: Path) -> int:
    """Count how many target-class objects exist in a candidate background list."""
    total = 0
    for p in bg_paths:
        lbl = labels_dir / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts and int(parts[0]) in COCO_TO_LOCAL:
                total += 1
    return total


def _write_yolo_split(
    root: Path,
    synth_samples: list[Any],
    real_img_paths: list[Path],
    labels_dir: Path,
    val_images_dir: Path,
) -> Path:
    """Write training images/labels (synthetic, real, or mixed) pointing val to held-out real."""
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for idx, sample in enumerate(synth_samples):
        stem = f"synth_{idx:04d}"
        bgr = cv2.cvtColor(sample.image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        lines = [
            f"{obj.class_id} {obj.yolo_box[0]:.6f} {obj.yolo_box[1]:.6f} "
            f"{obj.yolo_box[2]:.6f} {obj.yolo_box[3]:.6f}"
            for obj in sample.annotations
        ]
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    for img_p in real_img_paths:
        shutil.copy2(img_p, img_dir / img_p.name)
        _remap_coco_label_file(labels_dir / f"{img_p.stem}.txt", lbl_dir / f"{img_p.stem}.txt")

    yaml_path = root / "data.yaml"
    payload = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": str(val_images_dir.resolve()),
        "nc": len(TARGET_CLASSES),
        "names": {i: n for i, n in enumerate(TARGET_CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def run_exp4_domain_gap(
    num_synth: int = 100,
    epochs: int = 10,
    imgsz: int = 320,
    seeds: tuple[int, ...] = (42, 123, 456),
) -> dict[str, Any]:
    """Run 3-seed domain-gap experiment across 5 conditions on clean filtered backgrounds."""
    t_start = time.perf_counter()
    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    work_dir = Path("demo_cache/domain_gap_v2")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    pool = prepare_large_cutout_pool(conf_threshold=0.25, num_source_images=32)
    splits = pool["splits"]
    all_cutouts = pool["all_cutouts"]
    labels_dir = splits["labels_dir"]

    # Explicit leakage checks & print
    src_names = {p.name for p in splits["source_imgs"]}
    rt_names = {p.name for p in splits["real_train_imgs"]}
    rv_names = {p.name for p in splits["real_val_imgs"]}
    bg_names = {p.name for p in splits["clean_bg_imgs"]}
    assert src_names.isdisjoint(rv_names), "Source image found in val!"
    assert bg_names.isdisjoint(rv_names), "Background image found in val!"
    assert bg_names.isdisjoint(src_names), "Background image found in source!"
    assert rt_names.isdisjoint(rv_names), "Real train image found in val!"
    print(
        f"Leakage check PASSED: source={len(src_names)}, real_train={len(rt_names)}, "
        f"real_val={len(rv_names)}, clean_bg={len(bg_names)} (all disjoint)"
    )

    # Check how many target objects exist in clean_bg (must be 0) vs unfiltered non-val images
    unlabeled_in_clean = _count_unlabeled_target_objects(splits["clean_bg_imgs"], labels_dir)
    unfiltered_candidates = splits["source_imgs"] + splits["real_train_imgs"] + splits["clean_bg_imgs"]
    unlabeled_if_unfiltered = _count_unlabeled_target_objects(unfiltered_candidates, labels_dir)
    assert unlabeled_in_clean == 0, f"Expected 0 target objects in clean_bg, got {unlabeled_in_clean}"
    print(
        f"Background audit: {unlabeled_if_unfiltered} target-class objects in unfiltered non-val pool "
        f"vs {unlabeled_in_clean} in filtered clean_bg ({len(splits['clean_bg_imgs'])} images)."
    )

    # Prepare held-out real_val
    real_val_img = work_dir / "real_val" / "images"
    real_val_lbl = work_dir / "real_val" / "labels"
    real_val_img.mkdir(parents=True, exist_ok=True)
    real_val_lbl.mkdir(parents=True, exist_ok=True)
    for img_p in splits["real_val_imgs"]:
        shutil.copy2(img_p, real_val_img / img_p.name)
        _remap_coco_label_file(labels_dir / f"{img_p.stem}.txt", real_val_lbl / f"{img_p.stem}.txt")

    clean_bgs = [load_rgb_image(p) for p in splits["clean_bg_imgs"]]

    # Generate synthetic Alpha & Poisson datasets on clean backgrounds
    alpha_samples = generate_dataset(
        cutouts=all_cutouts,
        backgrounds=clean_bgs,
        num_images=num_synth,
        blend_mode="alpha",
        aug_strength="medium",
        objects_per_image=(1, 3),
        max_overlap_iou=0.25,
        max_dim=640,
        base_seed=1000,
    )
    poisson_samples = generate_dataset(
        cutouts=all_cutouts,
        backgrounds=clean_bgs,
        num_images=num_synth,
        blend_mode="poisson",
        aug_strength="medium",
        objects_per_image=(1, 3),
        max_overlap_iou=0.25,
        max_dim=640,
        base_seed=1000,
    )

    conditions = [
        ("Real-only", [], splits["real_train_imgs"]),
        ("Synthetic-Alpha", alpha_samples, []),
        ("Synthetic-Poisson", poisson_samples, []),
        ("Mixed (Real + Alpha)", alpha_samples, splits["real_train_imgs"]),
        ("Mixed (Real + Poisson)", poisson_samples, splits["real_train_imgs"]),
    ]

    summary_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []

    for cond_name, synth_list, real_list in conditions:
        slug = cond_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
        data_yaml = _write_yolo_split(work_dir / slug, synth_list, real_list, labels_dir, real_val_img)

        map50_vals: list[float] = []
        map_vals: list[float] = []
        for seed in seeds:
            model = YOLO("yolov8n.pt")
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=16,
                device="cpu",
                seed=seed,
                project=str(work_dir / "runs"),
                name=f"{slug}_s{seed}",
                exist_ok=True,
                plots=False,
                verbose=False,
            )
            metrics = model.val(data=str(data_yaml), imgsz=imgsz, device="cpu", plots=False, verbose=False)
            m50 = float(metrics.box.map50)
            m50_95 = float(metrics.box.map)
            map50_vals.append(m50)
            map_vals.append(m50_95)
            per_seed_rows.append(
                {
                    "condition": cond_name,
                    "seed": seed,
                    "mAP50": round(m50, 4),
                    "mAP50_95": round(m50_95, 4),
                }
            )

        summary_rows.append(
            {
                "condition": cond_name,
                "num_synth": len(synth_list),
                "num_real_train": len(real_list),
                "epochs": epochs,
                "imgsz": imgsz,
                "seeds": list(seeds),
                "mean_mAP50": round(float(np.mean(map50_vals)), 4),
                "std_mAP50": round(float(np.std(map50_vals)), 4),
                "mean_mAP50_95": round(float(np.mean(map_vals)), 4),
                "std_mAP50_95": round(float(np.std(map_vals)), 4),
            }
        )

    total_wall_s = round(time.perf_counter() - t_start, 1)

    output = {
        "target_classes": TARGET_CLASSES,
        "source_images": len(src_names),
        "distinct_cutouts": len(all_cutouts),
        "real_train_images": len(rt_names),
        "real_val_images": len(rv_names),
        "clean_bg_images": len(bg_names),
        "unlabeled_target_objects_if_unfiltered": unlabeled_if_unfiltered,
        "unlabeled_target_objects_in_clean_bg": unlabeled_in_clean,
        "total_wall_clock_s": total_wall_s,
        "summary": summary_rows,
        "per_seed": per_seed_rows,
    }

    with open(results_dir / "exp4_domain_gap.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    with open(results_dir / "exp4_domain_gap.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot mean +/- std mAP50
    fig, ax = plt.subplots(figsize=(10.0, 4.6), dpi=150)
    names = [r["condition"] for r in summary_rows]
    means = [r["mean_mAP50"] * 100.0 for r in summary_rows]
    stds = [r["std_mAP50"] * 100.0 for r in summary_rows]
    cols = ["#66bb6a", "#33b5e5", "#ff7043", "#26c6da", "#ffa726"]

    bars = ax.bar(names, means, yerr=stds, capsize=5, color=cols, edgecolor="black", width=0.55)
    ax.set_ylim(0, max(max(m + s for m, s in zip(means, stds)) * 1.25, 20.0))
    ax.set_ylabel("mAP@50 on Held-Out Real COCO128 (%)")
    ax.set_title(f"Domain Gap (3 seeds, {epochs} epochs, imgsz={imgsz}, clean filtered BGs, val={len(rv_names)} real imgs)")
    plt.xticks(rotation=15, ha="right")
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.0, f"{m:.2f}±{s:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "exp4_domain_gap.png", dpi=150)
    plt.close(fig)

    return output


if __name__ == "__main__":
    res = run_exp4_domain_gap()
    print(json.dumps(res, indent=2))
