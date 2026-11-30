"""Master runner for all headless AutoLabel Studio experiments."""

from __future__ import annotations

from experiments.common import prepare_cutouts_for_cases
from experiments.exp1_blending import run_exp1
from experiments.exp2_augmentation import run_exp2
from experiments.exp3_benchmark import run_exp3
from experiments.exp4_qualitative import run_exp4


def main() -> None:
    print("Preparing models, COCO128 demo images, and segmented cutouts...")
    detector_model, segmenter_model, prepared, backgrounds = prepare_cutouts_for_cases()
    for case in prepared:
        print(
            f"  Case '{case['name']}' ({case['filename']}): "
            f"{len(case['detections'])} detections, {len(case['cutouts'])} cutouts"
        )

    print("\n[1/4] Running Experiment 1: Alpha vs Poisson blending...")
    run_exp1(detector_model, segmenter_model, prepared, backgrounds, images_per_case=12)

    print("[2/4] Running Experiment 2: Augmentation strength sweep...")
    run_exp2(detector_model, segmenter_model, prepared, backgrounds, images_per_case=10)

    print("[3/4] Running Experiment 3: CPU latency & peak RAM benchmark...")
    run_exp3(detector_model, segmenter_model)

    print("[4/4] Running Experiment 4: Qualitative grid & failure cases...")
    run_exp4(detector_model, segmenter_model, prepared, backgrounds)

    print("\nAll experiments completed! Outputs saved to results/ and docs/assets/.")


if __name__ == "__main__":
    main()
