# AutoLabel Studio

> A reproducible CPU-first system that turns text prompts and reference photos into segmented, augmented, export-ready object-detection datasets—evaluated with diagnostic ladders and downstream domain-gap baselines.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](LICENSE)
[![CI](https://github.com/Saksham-19-cyber/autolabel-studio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Saksham-19-cyber/autolabel-studio/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://autolabel-studio-h6fdrrswgoczaxjfh8eamo.streamlit.app/)

![AutoLabel Studio App — Tab 1 Auto-Label](docs/assets/tab1_autolabel.png)

---

## Table of Contents
1. [Problem](#1-problem)
2. [Related Work](#2-related-work)
3. [Method](#3-method)
4. [System Design](#4-system-design)
5. [Implementation Notes and Debugging Stories](#5-implementation-notes-and-debugging-stories)
6. [Diagnostic Ladder](#6-diagnostic-ladder)
7. [Experiments 1–4](#7-experiments-14)
8. [What Did Not Hold Up](#8-what-did-not-hold-up)
9. [Limitations and Future Work](#9-limitations-and-future-work)
10. [Reproduce](#10-reproduce)
11. [Deployment](#11-deployment)
12. [Repo Structure](#12-repo-structure)
13. [License](#13-license)
14. [References](#14-references)

---

## 1. Problem

Training a custom object detector or instance-segmentation model usually hits the same bottleneck: **manual bounding-box and polygon annotation is slow and expensive**. Drawing tight boxes and masks for 500–2,000 images takes days of human effort before a practitioner even knows whether their class definitions or camera viewpoints generalize. When starting from a small set of reference images and a text prompt, teams need a lightweight, reproducible way to bootstrap labeled datasets, inspect composition artifacts, and measure whether synthetic data actually helps on real validation images.

---

## 2. Related Work

This project reimplements copy-paste synthetic data generation paired with zero-shot open-vocabulary auto-labeling, and **does not claim algorithmic novelty** over the foundational methods it builds on:

- **Copy-Paste Synthesis**: *Cut, Paste and Learn* (Dwibedi et al., ICCV 2017) introduced instance cut-and-paste for object detection with blending to reduce boundary artifacts; *Simple Copy-Paste* (Ghiasi et al., CVPR 2021) showed that simple random-scale jittering and pasting between real labeled images improves instance segmentation; *X-Paste* (Zhao et al., ICML 2023) scaled copy-paste using zero-shot detectors/segmenters and CLIP filtering.
- **Image Blending**: *Poisson Image Editing* (Pérez et al., SIGGRAPH 2003) formulated gradient-domain seamless cloning by solving a Poisson PDE with Dirichlet boundary conditions.
- **Open-Vocabulary Detection & Segmentation**: *YOLO-World* (Cheng et al., CVPR 2024) equips YOLOv8 with vision-language contrastive region-text matching trained using *CLIP* text embeddings (Radford et al., ICML 2021). *Segment Anything* (Kirillov et al., ICCV 2023) introduced promptable segmentation; *FastSAM* (Zhao et al., 2023) replaces the heavy ViT backbone with a YOLOv8-Seg CNN for fast CPU/GPU mask generation.
- **Benchmark Dataset**: All experiments use *COCO* / COCO128 (Lin et al., ECCV 2014).

---

## 3. Method

All equations below match the exact implementation in `core/` and the installed `ultralytics==8.4.223` package (also mirrored in [docs/METHODS.md](docs/METHODS.md)).

### Symbol Table

| Symbol | Meaning |
| :--- | :--- |
| $I \in \mathbb{R}^{H \times W \times 3}$ | RGB image resized so $\max(H, W) \le 640$ |
| $x_i \in \mathbb{R}^d$ | Image-region feature vector at spatial location $i$ |
| $w_j \in \mathbb{R}^d$ | Text embedding for class $j$ ($d = 512$ in `assets/coco80_text_cache.pt`) |
| $T \in \mathbb{R}^{1 \times 80 \times 512}$ | Precomputed COCO-80 text embedding tensor (`float32`) |
| $S = [s_1, \dots, s_k]$ | Selected class index list ($k = \lvert S \rvert$) |
| $M \in \{0, 255\}^{H \times W}$ | Binary segmentation mask (`uint8`) |
| $\Omega \subset \mathbb{R}^2$ | Foreground paste region; $\partial \Omega$ is its boundary |
| $f, f^*, g$ | Blended output, destination background `dst`, and source foreground `src` |
| $\alpha \in [0, 1]^{h \times w}$ | Gaussian-feathered alpha mask (`5x5` kernel, $\sigma_x = 1.0$) |
| $B$ | Bootstrap resamples ($B = 1000$) |

### 3.1 Open-Vocabulary Detection (`WorldDetect` / `core/detector.py`)

In Ultralytics `WorldDetect` (`BNContrastiveHead.forward`), the similarity score $s_{ij}$ between spatial feature $x_i$ and class embedding $w_j$ is:

$$
s_{ij} = \exp(\gamma) \cdot \left(\frac{w_j}{\lVert w_j \rVert_2}\right)^\top \mathrm{BN}(x_i) + b
$$

where $\gamma$ is `logit_scale` and $b$ is `bias`. In **Fast Mode** (`set_cached_classes` in `core/detector.py`), selecting $k$ classes $S$ from the precomputed matrix $T \in \mathbb{R}^{1 \times 80 \times 512}$ sets the model's `txt_feats` ($\mathbf{F}_{\text{txt}}$), `nc` ($n_c$), and `names` without importing or loading CLIP:

$$
\mathbf{F}_{\text{txt}} = T[:, S, :] \in \mathbb{R}^{1 \times k \times 512}, \quad n_c = k
$$

### 3.2 Box-Prompted Segmentation (`Segment` / `core/segmenter.py`)

Ultralytics `Segment.forward` computes $K$ prototype masks $P \in \mathbb{R}^{K \times h_p \times w_p}$ (`self.proto(x[0])`) and per-instance coefficients $c_m \in \mathbb{R}^K$, yielding candidate masks $\sigma(c_m^\top P)$ thresholded at $0.5$. In `segment_boxes_with_flags` (`core/segmenter.py`), for each detection box $B = (x_1, y_1, x_2, y_2)$, we select the candidate mask $M^*$ maximizing box-mask IoU above $0.05$:

$$
M^* = \arg\max_{M \in \mathcal{M},\; \mathrm{IoU}(B, M) > 0.05} \mathrm{IoU}(B, M)
$$

and clip $M^*$ to $B$ padded by $4\text{ px}$ (`_clip_mask_to_box`). If no candidate exceeds $0.05$ (or clipping leaves $0$ foreground pixels), `_fallback_box_mask` draws a filled axis-aligned ellipse inscribed in $B$.

### 3.3 Placement Scale Cap & Augmentations (`_transform_cutout` in `core/synth.py`)

Given cutout $(w, h)$, canvas $(W, H)$, `max_dim_frac = 0.45`, and `max_area_frac = 0.08`:

$$
s_1 = \max\!\left(0.15,\; \min\!\left(s,\; \frac{0.45\,W}{w},\; \frac{0.45\,H}{h}\right)\right)
$$

$$
s_{\text{eff}} = \begin{cases} \max\!\left(0.10,\; s_1 \sqrt{\frac{0.08\,WH}{w h s_1^2}}\right) & \text{if } \frac{w h s_1^2}{WH} > 0.08, \\ s_1 & \text{otherwise.} \end{cases}
$$

Augmentation presets (`AUG_PRESETS` in `core/synth.py`):
- `none`: scale $(1.0, 1.0)$, rotation $0^\circ$, flip prob $0.0$, color match $0.0$, brightness jitter $0.0$
- `low`: scale $(0.85, 1.15)$, rotation $[-10^\circ, 10^\circ]$, flip prob $0.3$, color match $0.5$, brightness jitter $0.05$
- `medium`: scale $(0.65, 1.35)$, rotation $[-25^\circ, 25^\circ]$, flip prob $0.5$, color match $0.7$, brightness jitter $0.12$
- `high`: scale $(0.45, 1.55)$, rotation $[-45^\circ, 45^\circ]$, flip prob $0.5$, color match $0.85$, brightness jitter $0.22$

### 3.4 LAB Color Matching (`_match_color_and_brightness` in `core/synth.py`)

Let $\bar{\mu}_{\text{fg}} \in \mathbb{R}^3$ be the mean LAB vector over foreground pixels and $\bar{\mu}_{\text{bg}} \in \mathbb{R}^3$ be the mean LAB vector over the target background patch, with match strength $\lambda$ and jitter $\delta_L \sim U(-j, j) \cdot 255$:

$$
\Delta = \lambda\,(\bar{\mu}_{\text{bg}} - \bar{\mu}_{\text{fg}}), \qquad L' = \mathrm{clip}(L + \Delta_L + \delta_L, 0, 255)
$$

$$
a' = \mathrm{clip}(a + 0.4\,\Delta_a, 0, 255), \qquad b' = \mathrm{clip}(b + 0.4\,\Delta_b, 0, 255)
$$

### 3.5 Alpha & Poisson Blending (`_alpha_composite` & `generate_synthetic_image` in `core/synth.py`)

**Alpha blending** (`_alpha_composite`):

$$
I = \alpha \odot T + (1 - \alpha) \odot B, \qquad \alpha = G_{5\times 5, \sigma_x=1.0}\!\left(\frac{M}{255}\right)
$$

**Poisson blending** (`cv2.seamlessClone`):

$$
\min_{f} \iint_{\Omega} |\nabla f - \mathbf{v}|^2 \, dx\,dy \quad \text{subject to} \quad f|_{\partial \Omega} = f^*|_{\partial \Omega}
$$

equivalent to $\Delta f = \nabla \cdot \mathbf{v}$ in $\Omega$. For `NORMAL_CLONE`, $\mathbf{v} = \nabla g$; for `MIXED_CLONE`, $\mathbf{v}(p) = \arg\max_{\mathbf{u} \in \{\nabla f^*(p), \nabla g(p)\}} |\mathbf{u}|$. Because the Dirichlet boundary condition $f|_{\partial \Omega} = f^*|_{\partial \Omega}$ anchors the perimeter to the destination background, pasting onto a mismatched background shifts interior DC color/luminance toward $f^*$—an explanation consistent with our same-background control ($9.79 \pm 14.13$ LAB shift vs. $91.83 \pm 27.01$ on mismatched backgrounds), not a proven mechanism.

### 3.6 Overlap, Diagnostics, & Evaluation (`core/synth.py`, `core/metrics.py`)

- **Overlap constraint** (`compute_box_iou`): $\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \le \tau_{\text{iou}}$ (`max_overlap_iou = 0.25`).
- **Teacher re-detection rate** (`compute_redetection_recall`): fraction of placed objects greedily matched 1-to-1 with a prediction of the same class having $\mathrm{IoU} \ge 0.30$ at `conf_threshold = 0.25`. This is a **self-consistency diagnostic**, not a realism measure, because the labels came from the same detector.
- **Interior LAB shift** (`_compute_interior_lab_shift`): mean per-pixel L2 distance in LAB between $T$ and $I$ over $M$ eroded with a $3\times 3$ kernel for $2$ iterations.
- **Boundary / edge-jump score** (`_compute_boundary_score`): $\lVert \bar{I}_{\text{inner}} - \bar{I}_{\text{outer}} \rVert_2$ in RGB between the $2$-iteration eroded inner rim and $2$-iteration dilated outer rim ($3\times 3$ kernel).
- **Cluster bootstrap CI** (`cluster_bootstrap_ci`): resample clusters (`source_image_id` or `cutout_id`) with replacement $B = 1000$ times, taking the $2.5$th and $97.5$th percentiles. Unlike per-synthetic-image resampling (which treats reused cutouts as independent), cluster resampling accounts for within-source and within-cutout correlation.
- **mAP@50 and mAP@50-95** (Ultralytics evaluator): $\mathrm{AP}$ is the area under the precision-recall curve at a given IoU threshold; $\mathrm{mAP@50\text{-}95}$ averages $\mathrm{AP}$ over IoU thresholds $0.50:0.05:0.95$.

---

## 4. System Design

```mermaid
flowchart LR
    A["Input Image (<=640px)"] --> B{"Prompt Mode"}
    B -->|"Fast Mode (Default)"| C["assets/coco80_text_cache.pt (1x80x512, no CLIP)"]
    B -->|"Custom Mode (RAM >= 900 MB)"| D["Live CLIP ViT-B/32 (set_classes)"]
    C --> E["WorldDetect (models/yolov8s-worldv2.pt)"]
    D --> E
    E -->|"Bounding Boxes"| F["FastSAM-s (models/FastSAM-s.pt)"]
    F -->|"Masks + Ellipse Fallback"| G["Cutout Extractor"]
    H["Background Pool (COCO128 / Custom)"] --> I["Compositor (Alpha / Poisson)"]
    G -->|"Scale Cap, Rotate, Flip, LAB Match"| I
    I --> J["Quality Report (IoU, Edge Jump, Teacher Rate)"]
    I --> K["ZIP Export (YOLO + COCO JSON + data.yaml)"]
```

### Worked Example (`000000000036.jpg` → Detect → FastSAM Mask → Cutout → Alpha vs. Poisson)

![Worked Example](docs/assets/worked_example.png)

---

## 5. Implementation Notes and Debugging Stories

### "Works Locally, Crashes in the Cloud"
1. **`ModuleNotFoundError: No module named 'clip'` on Streamlit Cloud**: Ultralytics lazily imports a CLIP fork inside `model.set_classes()` and attempts a runtime `pip install`, which fails in restricted cloud venvs.  
   **Fix**: Pinned `git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40`, `ftfy==6.3.1`, and `regex==2024.11.6` in [requirements.txt](requirements.txt), added `libgl1` and `libglib2.0-0` to [packages.txt](packages.txt), set Python `3.12` via [runtime.txt](runtime.txt), and added [scripts/smoke_test.sh](scripts/smoke_test.sh) to GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)).
2. **The ~1 GB Memory Problem & FAST MODE Cache Fix**: Live `set_classes()` loads CLIP ViT-B/32 and spikes peak RSS to **`1,069.2 MB`**.  
   **Fix**: Built [scripts/build_text_cache.py](scripts/build_text_cache.py) to save `assets/coco80_text_cache.pt` (`166,639` bytes). **Fast Mode** loads embeddings directly without importing CLIP (`clip_imported=False`), cutting peak RSS to **`545.2 MB`** (10 ms `psutil` sampler, fresh process, after one warm detection). **Fast Mode equivalence** across 5 COCO128 images ([fast_mode_equivalence.json](results/fast_mode_equivalence.json)): `100%` class/count match, `max_box_diff_px = 0.0001`, `max_conf_diff = 0.000002`. Fast Mode per-image latency: **not measured**. **Custom Mode** is gated by `get_memory_headroom_mb()` (`< 900 MB` disables it).
3. **Committed Checkpoints (`models/`)**: `models/yolov8s-worldv2.pt` (`25,923,032` bytes) and `models/FastSAM-s.pt` (`23,851,578` bytes) are committed unmodified from Ultralytics v8.4.0 releases (AGPL-3.0) so the app never downloads weights at runtime.
4. **Auditing Poisson's ~92 LAB shift**: Audited `NORMAL_CLONE` (`17.20%`, `78.77 ± 30.46` LAB shift) vs. `MIXED_CLONE` (`4.30%`, `85.67 ± 30.02`) vs. 2px mask erosion (`15.05%`, `80.48 ± 29.58`) across 45 images, plus a same-background control (`9.79 ± 14.13`) and 20 side-by-side crops ([poisson_debug.png](docs/assets/poisson_debug.png)). No code bug was found.

![Poisson Debug Crops](docs/assets/poisson_debug.png)

---

## 6. Diagnostic Ladder

We evaluated an 8-rung ladder across **`32` COCO128 source images (`109` distinct cutouts)** for `["person", "car", "cup", "chair", "bowl"]` and `100` synthetic images per synthetic rung (`207` placed objects). Rungs `(a)` and `(b)` at `conf = 0.25` are **partly circular** because source boxes came from the same detector at `conf = 0.25`. Mask breakdown: `103 / 109` (`94.50%`) FastSAM; **`6 / 109` (`5.50%`)** elliptical fallback.

| Rung | `conf = 0.05` (Source CI) | `conf = 0.10` (Source CI) | `conf = 0.25` [Gen Match] (Source CI) |
| :--- | :---: | :---: | :---: |
| **(a) Original source** (`32` imgs, `109` objs) | **99.08%** (`97.73%–100.00%`) | **99.08%** (`97.73%–100.00%`) | **98.17%** (`95.74%–100.00%`) |
| **(b) In-place, orig scale** (`32` imgs, `109` objs) | **99.08%** (`97.73%–100.00%`) | **99.08%** (`97.73%–100.00%`) | **98.17%** (`95.74%–100.00%`) |
| **(b2) In-place, capped scale** (`32` imgs, `109` objs) | **93.58%** (`88.29%–97.66%`) | **91.74%** (`85.59%–96.40%`) | **84.40%** (`75.73%–91.94%`) |
| **(c) Diff BG, capped scale, no aug** (`100` imgs, `207` objs) | **49.28%** (`38.50%–61.81%`) | **44.44%** (`34.11%–56.78%`) | **38.16%** (`27.90%–50.73%`) |
| **(c2) Diff BG, orig scale, no aug** (`100` imgs, `207` objs) | **50.72%** (`39.02%–64.05%`) | **44.93%** (`34.09%–57.62%`) | **37.20%** (`26.60%–50.00%`) |
| **(c3) Gray BG, capped scale, no aug** (`100` imgs, `207` objs) | **63.29%** (`50.25%–78.26%`) | **57.97%** (`45.73%–72.25%`) | **51.21%** (`39.79%–64.67%`) |
| **(d) Diff BG + aug (medium)** (`100` imgs, `207` objs) | **43.00%** (`30.41%–57.92%`) | **37.68%** (`27.06%–50.85%`) | **31.88%** (`22.51%–43.41%`) |
| **(e) Diff BG + aug + Poisson** (`100` imgs, `207` objs) | **19.32%** (`11.24%–27.71%`) | **16.43%** (`9.78%–23.90%`) | **13.04%** (`6.62%–20.10%`) |

<details>
<summary>Full FastSAM vs. Elliptical Fallback breakdown & Cutout/Synth-Image CIs (results/exp_diagnostic_ladder.json)</summary>

At `conf = 0.25`, FastSAM-mask cutouts (`196` placed) vs. elliptical-fallback cutouts (`11` placed):
- `(c)` `39.29%` vs. `18.18%` (`ci_cutout`: `29.07%–47.99%`, `ci_synth_img`: `31.71%–45.28%`)
- `(c2)` `38.27%` vs. `18.18%` (`ci_cutout`: `28.35%–46.58%`, `ci_synth_img`: `30.73%–43.92%`)
- `(c3)` `54.08%` vs. `0.00%` (`ci_cutout`: `40.95%–62.56%`, `ci_synth_img`: `43.75%–58.29%`)
- `(d)` `33.67%` vs. `0.00%` (`ci_cutout`: `22.40%–41.03%`, `ci_synth_img`: `25.62%–38.32%`)
- `(e)` `13.78%` vs. `0.00%` (`ci_cutout`: `7.44%–19.36%`, `ci_synth_img`: `8.46%–18.56%`)

</details>

![Diagnostic Ladder](docs/assets/exp_diagnostic_ladder.png)

**Plain-English Reading**: Moving from `(b2) 84.40%` to `(c) 38.16%` accounts for the largest drop (`-46.24` pp), while `(c2) 37.20%` (original scale on different backgrounds) is nearly identical to `(c)`. On a plain gray background `(c3)`, the rate is `51.21%`. This pattern is **consistent with background clutter or context**, though **clutter and context are not separated** because `(c3)` differs from COCO backgrounds in texture, clutter, color statistics, and semantic context simultaneously.

---

## 7. Experiments 1–4

> **Note on object counts**: The ladder rungs (`207` objects), Exp 1 (`202` objects), and Exp 2 (`192` objects) each generated `100` synthetic images with `objects_per_image=(1, 3)` and `max_overlap_iou=0.25`, but used different `base_seed` values (`900`, `100`, `500`), resulting in different numbers of overlap-rejected placements. Per-class percentages are omitted for classes with `< 20` distinct cutouts (`bowl`: 13, `car`: 11, `cup`: 6, `chair`: 5; only `person` has `74 >= 20`).

### Experiment 1: Alpha vs. Poisson Blending & Within-Mode Color-Bleed (`100` imgs/mode)

| Blend Mode | Teacher Rate | Source-Image 95% CI | Cutout 95% CI | Synth-Image 95% CI | Flagged Images | Mean Edge Jump |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Alpha** | **42.57%** (`86/202`) | `29.48%–57.84%` | `32.38%–52.51%` | `35.32%–49.53%` | 26 / 100 (`26.00%`) | 33.78 |
| **Poisson** | **18.32%** (`37/202`) | `8.29%–30.22%` | `10.61%–26.34%` | `13.30%–23.56%` | 0 / 100 (`0.00%`) | **5.35** |

- Paired difference (Alpha minus Poisson) with cluster-bootstrap CI: **not computed** (per-object outcomes not saved in `results/exp1_blending.json`).
- `person` (`74` distinct cutouts, `143` placed): Alpha **`53.85%`** (`77/143`) vs. Poisson **`24.48%`** (`35/143`).
- **Within-mode LAB shift** (`results/exp_color_bleed.json`): Alpha only (`n=202`): mean `36.07 ± 25.94`, `within_mode_pearson_r = -0.0791`; Poisson only (`n=202`): mean `91.83 ± 27.01`, `within_mode_pearson_r = -0.0152`.

![Alpha vs Poisson Blending](docs/assets/exp1_blending_comparison.png)
![Within-Mode Color-Bleed Analysis](docs/assets/exp_color_bleed.png)

### Experiment 2: Augmentation Strength Sweep (`100` imgs/level, `192` objs/level)

| Augmentation | Teacher Rate | Source-Image 95% CI | Cutout 95% CI | Mean Norm. Area (std) | Size Bins (S / M / L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low** | **44.79%** (`86/192`) | `33.08%–54.55%` | `34.97%–53.85%` | 0.0322 (±0.0333) | 103 / 89 / 0 |
| **Medium** | **41.67%** (`80/192`) | `30.97%–51.52%` | `32.63%–50.50%` | 0.0357 (±0.0374) | 103 / 89 / 0 |
| **High** | **33.33%** (`64/192`) | `22.89%–44.18%` | `24.18%–42.11%` | 0.0388 (±0.0417) | 100 / 86 / 6 |

![Augmentation Strength Sweep](docs/assets/exp2_aug_sweep.png)

### Experiment 3: CPU Latency & 10ms-Sampled Peak Memory

**Hardware**: Windows 11 (AMD64), `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel`, 10 physical / 12 logical cores, `7.69 GB` RAM, Python `3.12.4`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.223`.

- **FAST MODE Peak RSS** (fresh process, 10 ms `psutil` sampler, after one warm detection, `clip_imported=False`): **`545.2 MB`**. Fast Mode per-image latency: **not measured**.
- **Custom Mode Benchmark** (sequential stages in one process): Baseline `248.5 MB` → after `YOLOWorld` load `313.2 MB` (`1.092s`) → after `FastSAM-s` load `364.6 MB` (`0.492s`) → peak `1,069.2 MB`. Note that `Synthesize` RSS (`237.8–238.8 MB`) dropped below the `248.5 MB` baseline due to Windows OS working-set trimming after `Detect`/`Segment`, making the `Synthesize` RSS values unreliable as isolated memory deltas.

| Stage (Custom Mode) | Mean Latency (s) | Std Dev (s) | Peak RSS (MB) |
| :--- | :---: | :---: | :---: |
| **Detect (Cold `set_classes`)** | 24.279 | ±10.641 | **1,069.2** |
| **Detect (Cached Prompts)** | **3.435** | ±2.076 | **1,069.2** |
| **Segment (`FastSAM-s`)** | 3.050 | ±0.822 | 469.4 |
| **Synthesize (Alpha)** | 0.209 | ±0.112 | 237.8 *(trimmed)* |
| **Synthesize (Poisson)** | 0.076 | ±0.027 | 238.8 *(trimmed)* |

![CPU Latency and Peak RAM](docs/assets/exp3_latency_ram.png)

### Experiment 4: Domain Gap — 3-Seed `yolov8n` Evaluation on Held-Out Real COCO128

Disjoint splits verified by code assertions: `source=32`, `real_train=25`, `real_val=25` (`115` instances dominated by `person`), `clean_bg=46` (`0` target-class objects vs. `284` in unfiltered non-val COCO128). The `6` ellipse-fallback cutouts (`5.50%`) were **not excluded**. Undertrained regime: `3` seeds (`42, 123, 456`), `10` epochs, `imgsz=320`, CPU (`11,217.6s` = `3.12h`). Per-class AP@50: **not measured**.

| Condition | Synth Imgs | Real Train Imgs | Mean mAP@50 ± Std | Mean mAP@50-95 ± Std |
| :--- | :---: | :---: | :---: | :---: |
| **Real-only** | 0 | 25 | **59.95% ± 0.42%** | 42.37% ± 0.94% |
| **Synthetic-Alpha** | 100 | 0 | **50.41% ± 0.68%** | 33.28% ± 0.66% |
| **Synthetic-Poisson** | 100 | 0 | **52.96% ± 1.52%** | 34.69% ± 1.56% |
| **Mixed (Real + Alpha)** | 100 | 25 | **48.16% ± 3.60%** | 33.75% ± 3.08% |
| **Mixed (Real + Poisson)** | 100 | 25 | **52.48% ± 1.89%** | 34.04% ± 2.34% |

<details>
<summary>Per-seed mAP@50 and mAP@50-95 results (results/exp4_domain_gap.json)</summary>

| Condition | Seed 42 (mAP50 / 50-95) | Seed 123 (mAP50 / 50-95) | Seed 456 (mAP50 / 50-95) |
| :--- | :---: | :---: | :---: |
| **Real-only** | `60.02% / 42.09%` | `60.44% / 41.40%` | `59.40% / 43.64%` |
| **Synthetic-Alpha** | `49.97% / 32.35%` | `51.37% / 33.83%` | `49.89% / 33.65%` |
| **Synthetic-Poisson** | `55.08% / 36.46%` | `51.57% / 32.67%` | `52.24% / 34.96%` |
| **Mixed (Real + Alpha)** | `53.02% / 38.10%` | `47.02% / 31.76%` | `44.44% / 31.40%` |
| **Mixed (Real + Poisson)** | `54.98% / 37.19%` | `52.05% / 33.34%` | `50.42% / 31.60%` |

</details>

![Domain Gap Evaluation](docs/assets/exp4_domain_gap.png)

- **Synthetic-Poisson vs. Synthetic-Alpha (`52.96%` vs. `50.41%`) is inconclusive**: `n=3` seeds makes `std` unreliable and the gap is within noise.
- **Mixed < Real-only**: The naive-mix degradation may be due to the 4:1 synthetic-to-real ratio diluting real data; oversampling real images or synthetic pretraining followed by real fine-tuning were **not tested**.

---

## 8. What Did Not Hold Up

- **Pooled color-bleed correlation (`r = -0.3276`)**: Confounded by blend mode; within-mode correlations are near zero (`-0.0791` Alpha, `-0.0152` Poisson).
- **Monotone augmentation decline**: Overlaps within 95% source-image CIs (`33.08%–54.55%`, `30.97%–51.52%`, `22.89%–44.18%`).
- **Poisson boundary-shortcut explanation**: Untested hypothesis; removed.

---

## 9. Limitations and Future Work

- **Limited cutout diversity**: Synthetic images recombine `109` cutouts from `32` source images without novel 3D viewpoints, contact shadows, or lighting harmonization.
- **Undertrained Exp 4 regime**: `10` epochs at `imgsz=320` on `25` val images dominated by `person`; longer training and class-balanced evaluation are needed.
- **Mixing strategies**: Test real-image oversampling or two-stage pretrain-then-finetune instead of naive 4:1 mixing.

---

## 10. Reproduce

| Script | Output File(s) | Figure(s) |
| :--- | :--- | :--- |
| `python -m experiments.exp_poisson_audit` | `results/poisson_audit.json` | `docs/assets/poisson_debug.png` |
| `python -m experiments.exp_diagnostic_ladder` | `results/exp_diagnostic_ladder.json`, `.csv` | `docs/assets/exp_diagnostic_ladder.png` |
| `python -m experiments.exp1_blending` | `results/exp1_blending.json`, `.csv`, `exp_color_bleed.json` | `docs/assets/exp1_blending_comparison.png`, `exp_color_bleed.png` |
| `python -m experiments.exp2_augmentation` | `results/exp2_augmentation.json`, `.csv` | `docs/assets/exp2_aug_sweep.png` |
| `python -m experiments.exp3_benchmark` | `results/exp3_benchmark.json`, `.csv` | `docs/assets/exp3_latency_ram.png` |
| `python -m experiments.exp4_domain_gap` | `results/exp4_domain_gap.json`, `.csv` | `docs/assets/exp4_domain_gap.png` |
| `python -m experiments.exp4_qualitative` | `results/exp4_failure_cases.json` | `docs/assets/qualitative_grid.png`, `failure_cases.png` |
| `pytest -v && bash scripts/smoke_test.sh` | — | — |

---

## 11. Deployment

- **Live App**: [https://autolabel-studio-h6fdrrswgoczaxjfh8eamo.streamlit.app/](https://autolabel-studio-h6fdrrswgoczaxjfh8eamo.streamlit.app/)
- **Fast Mode vs. Custom Mode**: Fast Mode (`545.2 MB` peak RSS, `clip_imported=False`) is the default for Streamlit Community Cloud. Custom Mode (`1,069.2 MB` peak RSS) is automatically disabled when container headroom is `< 900 MB`; note that Streamlit Community Cloud's free-tier memory limit is **not precisely documented**.
- **Hugging Face Spaces**: Recommended for Custom Mode (CPU Basic provides `16 GB` RAM).
- **Why NOT Vercel**: 250 MB serverless bundle limit, 10–60s timeouts, and no persistent model cache make PyTorch + Ultralytics infeasible.

---

## 12. Repo Structure

```text
autolabel-studio/
├── app.py                     # 4-tab Streamlit application (Fast Mode + gated Custom Mode)
├── core/                      # detector.py, segmenter.py, synth.py, metrics.py, export.py, demo_data.py
├── models/                    # Unmodified Ultralytics yolov8s-worldv2.pt & FastSAM-s.pt (AGPL-3.0)
├── assets/                    # coco80_text_cache.pt (1x80x512 float32 embeddings)
├── scripts/                   # build_text_cache.py, smoke_test.sh
├── experiments/               # Headless benchmark, ladder, audit, and domain-gap scripts
├── results/                   # Raw JSON/CSV outputs + results/README.md schema guide
├── docs/                      # METHODS.md + docs/assets/ figures & tab screenshots
├── tests/                     # pytest unit tests (7 passed)
├── .github/workflows/ci.yml   # Ubuntu Python 3.12 CI (pytest + smoke_test.sh)
├── requirements.txt           # Pinned CPU dependencies (incl. ultralytics/CLIP commit)
├── packages.txt               # libgl1, libglib2.0-0
├── runtime.txt                # python-3.12
├── CITATION.cff               # Software citation metadata
└── LICENSE                    # AGPL-3.0
```

---

## 13. License

Licensed under **AGPL-3.0** ([LICENSE](LICENSE)) to match `ultralytics`. `models/yolov8s-worldv2.pt` and `models/FastSAM-s.pt` are unmodified pretrained checkpoints from [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt) (AGPL-3.0).

---

## 14. References

- Cheng, T., Song, L., Ge, Y., Liu, W., Wang, X., & Shan, Y. (2024). *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR.
- Dwibedi, D., Misra, I., & Hebert, M. (2017). *Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection*. ICCV.
- Ghiasi, G., Cui, Y., Srinivas, A., Qian, R., Lin, T.-Y., Cubuk, E. D., Le, Q. V., & Zoph, B. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*. CVPR.
- Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., ... & Girshick, R. (2023). *Segment Anything*. ICCV.
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.
- Pérez, P., Gangnet, M., & Blake, A. (2003). *Poisson Image Editing*. SIGGRAPH.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML.
- Zhao, X., Ding, W., An, Y., Du, Y., Yu, T., Li, M., Tang, M., & Wang, J. (2023). *Fast Segment Anything*. arXiv:2306.12156.
- Zhao, H., Sheng, D., Bao, J., Chen, D., Chen, D., Wen, F., ... & Yu, N. (2023). *X-Paste: Revisiting Scalable Copy-Paste for Instance Segmentation using CLIP and StableDiffusion*. ICML.
