"""Experiment 4 (Domain Gap): Train yolov8n on 200 synthetic (Alpha vs Poisson) vs real-only."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import yaml
from ultralytics import YOLO

from core.demo_data import ensure_coco128, get_background_pool, load_rgb_image
from core.detector import detect_objects, load_detector
from core.segmenter import load_segmenter, segment_boxes
from core.synth import Cutout, extract_cutouts, generate_dataset
from experiments.common import EXPERIMENT_CASES

# Mapping from COCO80 class ID -> local 0..5 class index
TARGET_CLASSES = ["bowl", "broccoli", "orange", "person", "umbrella", "horse"]
COCO_TO_LOCAL: dict[int, int] = {
    45: 0,  # bowl
    50: 1,  # broccoli
    49: 2,  # orange
    0: 3,   # person
    25: 4,  # umbrella
    17: 5,  # horse
}


def _remap_coco_label_file(src_txt: Path, dst_txt: Path) -> int:
    """Remap COCO80 labels to local 0..5 classes. Returns number of kept boxes."""
    if not src_txt.exists():
        return 0
    lines_out: list[str] = []
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        coco_cls = int(parts[0])
        if coco_cls in COCO_TO_LOCAL:
            local_cls = COCO_TO_LOCAL[coco_cls]
            lines_out.append(f"{local_cls} {' '.join(parts[1:5])}")
    if lines_out:
        dst_txt.write_text("\n".join(lines_out), encoding="utf-8")
    return len(lines_out)


def _write_yolo_dataset(
    root: Path,
    samples: list[Any],
    class_names: list[str],
    val_images_dir: Path,
    val_labels_dir: Path,
) -> Path:
    """Write synthetic samples as a YOLO dataset directory pointing val to held-out real images."""
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for idx, sample in enumerate(samples):
        stem = f"synth_{idx:04d}"
        bgr = cv2.cvtColor(sample.image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        lines = [
            f"{obj.class_id} {obj.yolo_box[0]:.6f} {obj.yolo_box[1]:.6f} "
            f"{obj.yolo_box[2]:.6f} {obj.yolo_box[3]:.6f}"
            for obj in sample.annotations
        ]
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = root / "data.yaml"
    payload = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": str(val_images_dir.resolve()),
        "nc": len(class_names),
        "names": {i: n for i, n in enumerate(class_names)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def run_exp4_domain_gap(
    num_synth: int = 200,
    epochs: int = 5,
    imgsz: int = 320,
) -> dict[str, Any]:
    """Train yolov8n on 200 Alpha, 200 Poisson, and Real-only; evaluate on held-out real COCO128."""
    results_dir = Path("results")
    assets_dir = Path("docs/assets")
    work_dir = Path("demo_cache/domain_gap")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    images_dir = ensure_coco128()
    labels_dir = images_dir.parent.parent / "labels" / "train2017"
    source_filenames = {c["filename"] for c in EXPERIMENT_CASES}

    # 1. Extract unified cutouts mapped to TARGET_CLASSES (0..5)
    det_model = load_detector("yolov8s-worldv2.pt")
    seg_model = load_segmenter("FastSAM-s.pt")
    backgrounds = get_background_pool(max_count=30)

    unified_cutouts: list[Cutout] = []
    for case in EXPERIMENT_CASES:
        rgb = load_rgb_image(images_dir / case["filename"])
        res_rgb, dets = detect_objects(det_model, rgb, prompts=case["prompts"], conf_threshold=0.25, max_dim=640)
        masks = segment_boxes(seg_model, res_rgb, dets, imgsz=640)
        for d in dets:
            d.class_id = TARGET_CLASSES.index(d.class_name)
        unified_cutouts.extend(extract_cutouts(res_rgb, dets, masks))

    # 2. Build real-train and held-out real-val splits from COCO128 (excluding 3 source images)
    real_train_img = work_dir / "real_baseline" / "images" / "train"
    real_train_lbl = work_dir / "real_baseline" / "labels" / "train"
    real_val_img = work_dir / "real_val" / "images"
    real_val_lbl = work_dir / "real_val" / "labels"
    for d in (real_train_img, real_train_lbl, real_val_img, real_val_lbl):
        d.mkdir(parents=True, exist_ok=True)

    matching_real: list[Path] = []
    for img_p in sorted(images_dir.glob("*.jpg")):
        if img_p.name in source_filenames:
            continue
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        has_target = any(
            int(line.split()[0]) in COCO_TO_LOCAL
            for line in lbl_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if has_target:
            matching_real.append(img_p)

    # Alternating split: even -> real_train, odd -> held-out real_val
    real_train_count = 0
    real_val_count = 0
    for idx, img_p in enumerate(matching_real):
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if idx % 2 == 0:
            shutil.copy2(img_p, real_train_img / img_p.name)
            _remap_coco_label_file(lbl_p, real_train_lbl / f"{img_p.stem}.txt")
            real_train_count += 1
        else:
            shutil.copy2(img_p, real_val_img / img_p.name)
            _remap_coco_label_file(lbl_p, real_val_lbl / f"{img_p.stem}.txt")
            real_val_count += 1

    # Ultralytics expects labels/ alongside images/ for val
    # Structure: work_dir/real_val/images/*.jpg and work_dir/real_val/labels/*.txt
    real_yaml = work_dir / "real_baseline" / "data.yaml"
    real_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str((work_dir / "real_baseline").resolve()),
                "train": "images/train",
                "val": str(real_val_img.resolve()),
                "nc": len(TARGET_CLASSES),
                "names": {i: n for i, n in enumerate(TARGET_CLASSES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # 3. Generate 200 synthetic Alpha and 200 synthetic Poisson images (same seed)
    alpha_samples = generate_dataset(
        cutouts=unified_cutouts,
        backgrounds=backgrounds,
        num_images=num_synth,
        blend_mode="alpha",
        aug_strength="medium",
        objects_per_image=(1, 3),
        max_overlap_iou=0.25,
        max_dim=640,
        base_seed=1000,
    )
    poisson_samples = generate_dataset(
        cutouts=unified_cutouts,
        backgrounds=backgrounds,
        num_images=num_synth,
        blend_mode="poisson",
        aug_strength="medium",
        objects_per_image=(1, 3),
        max_overlap_iou=0.25,
        max_dim=640,
        base_seed=1000,
    )

    alpha_yaml = _write_yolo_dataset(
        work_dir / "synth_alpha", alpha_samples, TARGET_CLASSES, real_val_img, real_val_lbl
    )
    poisson_yaml = _write_yolo_dataset(
        work_dir / "synth_poisson", poisson_samples, TARGET_CLASSES, real_val_img, real_val_lbl
    )

    # 4. Train yolov8n on each dataset and evaluate mAP50 on held-out real_val
    configs = [
        ("Synthetic (Alpha, n=200)", alpha_yaml, "train_alpha"),
        ("Synthetic (Poisson, n=200)", poisson_yaml, "train_poisson"),
        (f"Real Baseline (n={real_train_count})", real_yaml, "train_real"),
    ]

    rows: list[dict[str, Any]] = []
    for label, data_yaml, run_name in configs:
        model = YOLO("yolov8n.pt")
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=16,
            device="cpu",
            seed=42,
            project=str(work_dir / "runs"),
            name=run_name,
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        metrics = model.val(
            data=str(data_yaml),
            imgsz=imgsz,
            device="cpu",
            plots=False,
            verbose=False,
        )
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)

        rows.append(
            {
                "training_set": label,
                "epochs": epochs,
                "imgsz": imgsz,
                "val_real_images": real_val_count,
                "mAP50": round(map50, 4),
                "mAP50_95": round(map50_95, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            }
        )

    output = {
        "target_classes": TARGET_CLASSES,
        "source_cutouts": len(unified_cutouts),
        "real_train_images": real_train_count,
        "real_val_images": real_val_count,
        "results": rows,
    }
    with open(results_dir / "exp4_domain_gap.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    with open(results_dir / "exp4_domain_gap.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot mAP50 comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    names = [r["training_set"] for r in rows]
    maps = [r["mAP50"] * 100.0 for r in rows]
    bars = ax.bar(names, maps, color=["#33b5e5", "#ff7043", "#66bb6a"], edgecolor="black", width=0.5)
    ax.set_ylim(0, max(max(maps) * 1.3, 15.0))
    ax.set_ylabel("mAP@50 on Held-Out Real COCO128 (%)")
    ax.set_title(f"Domain Gap: yolov8n ({epochs} epochs, imgsz={imgsz}, CPU) Evaluated on {real_val_count} Real Images")
    for bar, val in zip(bars, maps):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "exp4_domain_gap.png", dpi=150)
    plt.close(fig)

    return output


if __name__ == "__main__":
    res = run_exp4_domain_gap()
    print(json.dumps(res, indent=2))
