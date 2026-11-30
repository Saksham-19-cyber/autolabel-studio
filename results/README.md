# Experiment Results Archive (`results/`)

All numbers reported in [README.md](../README.md) are read directly from the JSON/CSV artifacts below.

| File | Producer Script | Schema / Key Fields |
| :--- | :--- | :--- |
| `poisson_audit.json` | `experiments/exp_poisson_audit.py` | 4 `seamlessClone` variants (`normal_erode0/2`, `mixed_erode0/2`): `total_gt`, `redetected`, `teacher_redetection_rate`, `mean_interior_lab_shift`, `std_interior_lab_shift` |
| `exp_diagnostic_ladder.json` / `.csv` | `experiments/exp_diagnostic_ladder.py` | `cutout_mask_breakdown`, `same_bg_poisson_control`, `ladder_by_threshold` (`0.05`, `0.1`, `0.25`) across rungs `(a)`–`(e)` with source/cutout/synth-img CIs and FastSAM vs ellipse rates |
| `exp1_blending.json` / `.csv` | `experiments/exp1_blending.py` | `alpha` vs `poisson` (`100` imgs/mode): `teacher_redetection_rate`, 3 bootstrap CIs, `flagged_fraction`, `mean_boundary_score`, `per_class` |
| `exp_color_bleed.json` | `experiments/exp1_blending.py` | `within_mode` (`alpha`, `poisson`): `mean_interior_lab_shift`, `detected_mean_lab_shift`, `missed_mean_lab_shift`, `within_mode_pearson_r` |
| `exp2_augmentation.json` / `.csv` | `experiments/exp2_augmentation.py` | `low`, `medium`, `high` (`100` imgs/level): `teacher_redetection_rate`, 3 bootstrap CIs, `mean_norm_area`, `small/medium/large_count` |
| `exp3_benchmark.json` / `.csv` | `experiments/exp3_benchmark.py` | `hardware`, `memory_summary` (10ms-sampled baseline, after-load, peak RSS), `stages` latency & RSS |
| `exp4_domain_gap.json` / `.csv` | `experiments/exp4_domain_gap.py` | `summary` (`mean_mAP50`, `std_mAP50`, `mean_mAP50_95`, `std_mAP50_95`) and `per_seed` across 5 conditions × 3 seeds + `total_wall_clock_s` |
| `exp4_failure_cases.json` | `experiments/exp4_qualitative.py` | Selected failure-case metadata (`harsh_edge_alpha`, `poisson_color_bleed`, `missed_redetection`) |
| `fast_mode_equivalence.json` | Verification check | 5-image comparison of Fast Mode (`coco80_text_cache.pt`) vs live `set_classes()`: `all_classes_matched`, `max_box_diff_px`, `max_conf_diff` |
