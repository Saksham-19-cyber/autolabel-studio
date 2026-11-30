# Mathematical Methods & Code Mapping

This document mirrors the Method section of the main [README](../README.md), mapping each equation directly to its implementation in `core/` and `ultralytics`.

## Symbol Table

| Symbol | Meaning |
| :--- | :--- |
| $I \in \mathbb{R}^{H \times W \times 3}$ | RGB image resized so $\max(H, W) \le 640$ |
| $x_i \in \mathbb{R}^d$ | Image-region feature vector at spatial location $i$ |
| $w_j \in \mathbb{R}^d$ | Text embedding for class $j$ ($d = 512$ in `assets/coco80_text_cache.pt`) |
| $T \in \mathbb{R}^{80 \times 512}$ | Precomputed COCO-80 text embedding matrix (`float32`) |
| $S = [s_1, \dots, s_k]$ | Selected class index list ($k = \lvert S \rvert$) |
| $M \in \{0, 255\}^{H \times W}$ | Binary segmentation mask (`uint8`) |
| $\Omega \subset \mathbb{R}^2$ | Foreground paste region; $\partial \Omega$ is its boundary |
| $f, f^*, g$ | Blended output, background `dst`, and foreground `src` |
| $\alpha \in [0, 1]^{h \times w}$ | Gaussian-feathered alpha mask (`5x5`, $\sigma_x = 1.0$) |
| $B$ | Number of bootstrap resamples ($B = 1000$) |

---

## 1. Open-Vocabulary Detection (`WorldDetect` / `core/detector.py`)

In Ultralytics `WorldDetect` (`BNContrastiveHead.forward`), region-text similarity $s_{ij}$ between spatial feature $x_i$ and class embedding $w_j$ is:

$$
s_{ij} = \exp(\gamma) \cdot \left(\frac{w_j}{\lVert w_j \rVert_2}\right)^\top \mathrm{BN}(x_i) + b
$$

where $\gamma$ is `logit_scale` and $b$ is `bias`.

In **Fast Mode** (`set_cached_classes` in `core/detector.py`), selecting $k$ classes $S$ from the precomputed matrix $T \in \mathbb{R}^{80 \times 512}$ sets the model's `txt_feats` ($\mathbf{F}_{\text{txt}}$), `nc` ($n_c$), and `names` without importing or loading CLIP:

$$
\mathbf{F}_{\text{txt}} = T[:, S, :] \in \mathbb{R}^{1 \times k \times 512}, \quad n_c = k
$$

---

## 2. Box-Prompted Segmentation (`FastSAM` / `core/segmenter.py`)

Ultralytics `Segment.forward` produces $K$ prototype masks $P \in \mathbb{R}^{K \times h_p \times w_p}$ (`self.proto(x[0])`) and per-instance mask coefficients $c_m \in \mathbb{R}^K$, yielding candidate masks $\sigma(c_m^\top P)$ thresholded at $0.5$.

In `segment_boxes_with_flags` (`core/segmenter.py`), for each detection box $B = (x_1, y_1, x_2, y_2)$, we select the candidate mask $M^*$ maximizing box-mask IoU above $0.05$:

$$
M^* = \arg\max_{M \in \mathcal{M},\; \mathrm{IoU}(B, M) > 0.05} \mathrm{IoU}(B, M)
$$

and clip $M^*$ to $B$ padded by $4\text{ px}$ (`_clip_mask_to_box`). If no candidate exceeds $0.05$ (or clipping leaves $0$ pixels), `_fallback_box_mask` draws a filled axis-aligned ellipse inscribed in $B$.

---

## 3. Placement Scale Cap & Augmentations (`core/synth.py`)

In `_transform_cutout` (`core/synth.py`), given cutout $(w, h)$, canvas $(W, H)$, `max_dim_frac = 0.45`, and `max_area_frac = 0.08`:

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

---

## 4. LAB Color Matching (`_match_color_and_brightness` in `core/synth.py`)

Let $\bar{\mu}_{\text{fg}} \in \mathbb{R}^3$ be the mean LAB vector over foreground pixels and $\bar{\mu}_{\text{bg}} \in \mathbb{R}^3$ be the mean LAB vector over the target background patch, with match strength $\lambda \in [0, 1]$ and random jitter $\delta_L \sim U(-j, j) \cdot 255$:

$$
\Delta = \lambda\,(\bar{\mu}_{\text{bg}} - \bar{\mu}_{\text{fg}}), \qquad L' = \mathrm{clip}(L + \Delta_L + \delta_L, 0, 255)
$$

$$
a' = \mathrm{clip}(a + 0.4\,\Delta_a, 0, 255), \qquad b' = \mathrm{clip}(b + 0.4\,\Delta_b, 0, 255)
$$

---

## 5. Alpha & Poisson Blending (`core/synth.py`)

**Alpha blending** (`_alpha_composite`):

$$
I = \alpha \odot T + (1 - \alpha) \odot B, \qquad \alpha = G_{5\times 5, \sigma_x=1.0}\!\left(\frac{M}{255}\right)
$$

**Poisson blending** (`cv2.seamlessClone` in `generate_synthetic_image`):

$$
\min_{f} \iint_{\Omega} |\nabla f - \mathbf{v}|^2 \, dx\,dy \quad \text{subject to} \quad f|_{\partial \Omega} = f^*|_{\partial \Omega}
$$

which satisfies $\Delta f = \nabla \cdot \mathbf{v}$ in $\Omega$. For `NORMAL_CLONE`, $\mathbf{v} = \nabla g$; for `MIXED_CLONE`, $\mathbf{v}(p) = \arg\max_{\mathbf{u} \in \{\nabla f^*(p), \nabla g(p)\}} |\mathbf{u}|$. Because $f|_{\partial \Omega} = f^*|_{\partial \Omega}$ fixes the boundary to the destination background, pasting onto a mismatched background shifts interior DC color/luminance toward $f^*$—consistent with our same-background control ($9.79 \pm 14.13$ LAB shift vs. $91.83 \pm 27.01$ on mismatched backgrounds), though not a proof of mechanism.

---

## 6. Overlap, Diagnostics, & Evaluation (`core/synth.py`, `core/metrics.py`)

- **Overlap constraint** (`compute_box_iou`): $\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \le \tau_{\text{iou}}$ (default `max_overlap_iou = 0.25`).
- **Teacher re-detection rate** (`compute_redetection_recall`): fraction of placed objects greedily matched 1-to-1 with a prediction of the same class (case-insensitive) having $\mathrm{IoU} \ge 0.30$ at `conf_threshold = 0.25` (self-consistency diagnostic, not a realism measure).
- **Interior LAB shift** (`_compute_interior_lab_shift`): mean per-pixel Euclidean distance in `uint8`-scaled LAB space between $T$ and $I$ over $M$ eroded with a $3\times 3$ kernel for $2$ iterations.
- **Boundary / edge-jump score** (`_compute_boundary_score`): $\lVert \bar{I}_{\text{inner}} - \bar{I}_{\text{outer}} \rVert_2$ in RGB between the $2$-iteration eroded inner rim and $2$-iteration dilated outer rim ($3\times 3$ kernel).
- **Cluster bootstrap CI** (`cluster_bootstrap_ci`): resample clusters (`source_image_id` or `cutout_id`) with replacement $B = 1000$ times, taking the $2.5$th and $97.5$th percentiles.
- **mAP@50 and mAP@50-95** (Ultralytics evaluator): $\mathrm{AP}$ is the area under the precision-recall curve at a given IoU threshold; $\mathrm{mAP@50\text{-}95}$ averages $\mathrm{AP}$ over IoU thresholds $0.50:0.05:0.95$.
