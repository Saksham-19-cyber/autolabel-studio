# AutoLabel Studio

> Turn a text prompt and a handful of reference photos into a segmented, augmented, export-ready object-detection dataset on a standard CPU laptop.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](LICENSE)

![AutoLabel Studio Qualitative Pipeline](docs/assets/qualitative_grid.png)

---

## 1. The Problem

Training a custom object detector or instance-segmentation model usually hits the same wall first: **labeling is slow, expensive, and repetitive**. Manually drawing tight bounding boxes and polygon masks for 500–2,000 images takes days of human annotation time—before you even know whether your class definitions or camera angles generalize.

For niche objects or rapid prototypes, you often have only 1–5 example photos and a clear idea of *what* you want to detect (e.g., `"bowl, broccoli, orange"` or `"person, umbrella"`), not a pre-labeled dataset.

---

## 2. The Idea

AutoLabel Studio closes the loop from **text prompt** to **ready-to-train synthetic dataset** using zero-shot foundation models and classical computer vision—running entirely on **CPU within 8 GB RAM**, with no API keys or paid accounts:

1. **Detect**: Open-vocabulary detection with **YOLO-World** (`yolov8s-worldv2`) locates objects from any comma-separated text prompt.
2. **Segment**: Box-prompted **FastSAM-s** turns each detected box into a pixel-accurate foreground mask.
3. **Synthesize**: Segmented cutouts are augmented (scale, rotation, horizontal flip, LAB color/brightness matching) and composited onto varied backgrounds using either **feathered alpha blending** or **Poisson blending** (`cv2.seamlessClone`), enforcing a configurable maximum overlap IoU.
4. **Evaluate & Export**: A built-in Quality Report checks class balance, object-size distribution, pairwise IoU, boundary-artifact flags, and **re-detection recall** (running YOLO-World back over the synthetic images), then exports a single ZIP with `images/`, `labels/` (YOLO `.txt`), `annotations.json` (COCO polygons), and `data.yaml`.

```mermaid
flowchart LR
    A["Input Image + Text Prompts"] --> B["YOLO-World (yolov8s-worldv2)"]
    B -->|"Bounding Boxes"| C["FastSAM-s (Box-Prompted)"]
    C -->|"Pixel Masks"| D["Cutout Extractor"]
    D -->|"Scale, Rotate, Flip, LAB Match"| E["Compositor (Alpha / Poisson)"]
    F["Background Pool (COCO128 / Custom)"] --> E
    E -->|"Synthetic Images + Ground Truth"| G["Quality Report (IoU, Edge Jump, Re-Detection)"]
    E --> H["ZIP Export (YOLO + COCO JSON + data.yaml)"]
```

---

## 3. The Build: Design Decisions & Debugging History

### Key Design Choices
- **CPU-first model selection (`yolov8s-worldv2` + `FastSAM-s`)**: Chosen as the smallest Ultralytics variants that preserve open-vocabulary prompting and crisp instance masks within a ~440 MB process RSS footprint on an 8 GB RAM machine.
- **640px max-dimension cap**: Every input and background image is resized to at most 640px on its longest side (`cv2.INTER_AREA`) before inference and synthesis, keeping memory predictable and latency bounded.
- **Model caching (`@st.cache_resource`)**: Both models are loaded once per Streamlit session so UI interactions don't reload weights from disk.
- **Headless OpenCV (`opencv-python-headless`)**: Required for clean deployment on Linux containers (Streamlit Community Cloud / Hugging Face Spaces) without X11/GTK system libraries.

### Three Things That Broke First (and How We Fixed Them)

1. **`cv2.seamlessClone` crashes on boundary-touching masks**  
   Early tests with Poisson blending (`cv2.NORMAL_CLONE`) threw OpenCV assertion errors whenever a rotated cutout's mask touched the 1-pixel edge of its patch or approached the canvas border.  
   **Fix**: Added a 4-pixel zero border (`cv2.copyMakeBorder`) around every transformed cutout and mask, dynamically downscaled cutouts exceeding 75% of canvas dimensions, clamped placement coordinates, and added a `try/except cv2.error` fallback to feathered alpha blending that logs `poisson_fallback` in the quality report.

2. **The hidden 338 MB CLIP download & 13.2s `set_classes()` latency**  
   `yolov8s-worldv2.pt` (24.7 MB) and `FastSAM-s.pt` (23 MB) look tiny, so I initially expected ~1–2s per image on CPU. In practice, calling `model.set_classes(prompts)` triggers a 338 MB CLIP ViT-B/32 download on first run and averages **13.206s** per image on our CPU when re-encoding text prompts.  
   **Fix**: Documented the cold-start download explicitly, added progress bars on every multi-image loop, and kept default synthetic preview batches small (12 images, max 50).

3. **Streamlit 1.67 deprecations & `AppTest` timeout on Tab 3**  
   Running automated end-to-end verification via `streamlit.testing.v1.AppTest` surfaced `use_container_width=True` deprecation warnings across 7 widgets and hit a 120s timeout when running re-detection recall over 12 synthetic images on CPU (~13s × 12 = ~156s).  
   **Fix**: Migrated all Streamlit widgets to `width="stretch"` and verified the full 4-tab flow (`Auto-Label` → `Synthetic Generator` → `Quality Report` → `Export`) with zero exceptions.

---

## 4. Results

All experiments below were run headlessly via `python -m experiments.run_all`, saving raw outputs to `results/` and figures to `docs/assets/`.

### Experiment 1: Alpha vs. Poisson Blending (36 synthetic images per mode, 3 prompt sets)

| Blend Mode | Images | GT Objects | Re-Detected | Re-Detection Recall | Flagged Images | Mean Edge Jump | Poisson Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Alpha (feathered)** | 36 | 56 | 21 | **37.50%** | 18 / 36 (50.0%) | 45.81 | 0 |
| **Poisson (`seamlessClone`)** | 36 | 56 | 10 | **17.86%** | 0 / 36 (0.0%) | **3.99** | 0 |

![Alpha vs Poisson Blending](docs/assets/exp1_blending_comparison.png)

**Interpretation**: There is a sharp, counter-intuitive tradeoff between **visual edge smoothness** and **zero-shot detector recognizability**. Poisson blending drops the mean boundary color jump by **11.5×** (from `45.81` down to `3.99`) and eliminates all `50.0%` of boundary-artifact flags—yet re-detection recall drops from **37.50%** to **17.86%**. Because `cv2.seamlessClone` solves the Poisson equation using the background's boundary values, strongly colored or textured COCO backgrounds shift the interior hue and contrast of small/medium pasted objects (e.g., `food_bowls` fell from 5.0% to 0.0%, `street_bus` from 20.0% to 0.0%, `umbrella_person` from 100.0% to 62.5%). Alpha blending preserves object appearance for the detector, while Poisson blending prioritizes seamless background integration.

---

### Experiment 2: Augmentation Strength Sweep (30 synthetic images per level, Alpha blending)

| Augmentation Strength | Images | GT Objects | Re-Detected | Re-Detection Recall | Mean Norm. Area (std) | Size Bins (S / M / L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low** | 30 | 53 | 22 | **41.51%** | 0.1699 (±0.1647) | 8 / 20 / 25 |
| **Medium** | 30 | 54 | 19 | **35.19%** | 0.1837 (±0.1889) | 10 / 19 / 25 |
| **High** | 30 | 54 | 18 | **33.33%** | 0.1759 (±0.1881) | 13 / 14 / 27 |

![Augmentation Strength Sweep](docs/assets/exp2_aug_sweep.png)

**Interpretation**: Increasing geometric and photometric augmentation (`low` → `medium` → `high`) monotonically reduces YOLO-World re-detection recall (**41.51% → 35.19% → 33.33%**) while increasing the share of small objects (`8 → 10 → 13`) and area variance (`0.1647 → 0.1881`). Extreme rotations (±45°) and downscaling (0.45×) create harder training examples—which is useful for regularizing a downstream detector, even though the zero-shot teacher struggles to re-detect them.

---

### Experiment 3: CPU Latency & Peak Memory Benchmark

**Measured Hardware & Runtime**:
- **OS / CPU**: Windows 11 (AMD64), `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (12th Gen Intel Core i5, 10 physical / 12 logical cores)
- **System RAM**: `7.69 GB`
- **Stack**: Python `3.12.4`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.223`
- **Baseline Process RSS**: `283.6 MB`

| Pipeline Stage | Mean Latency / Image (s) | Std Dev (s) | Peak Process RSS (MB) |
| :--- | :---: | :---: | :---: |
| **Detect (`yolov8s-worldv2`)** | 13.206 | ±2.108 | 438.0 |
| **Segment (`FastSAM-s`)** | 1.956 | ±0.120 | 427.4 |
| **Synthesize (Alpha)** | 0.125 | ±0.011 | 441.1 |
| **Synthesize (Poisson)** | 0.110 | ±0.082 | 441.1 |

![CPU Latency and Peak RAM](docs/assets/exp3_latency_ram.png)

**Interpretation**: The entire pipeline peaks at **441.1 MB RSS**—well under the 8 GB RAM ceiling. Image synthesis is effectively instantaneous (~0.11–0.13s/image), FastSAM-s takes under 2 seconds, and **YOLO-World detection dominates runtime at 13.2s/image** on CPU.

---

## 5. Gallery & Failure Cases

### Qualitative Pipeline (`Input → Boxes → Masks → Alpha → Poisson`)

![Qualitative Grid](docs/assets/qualitative_grid.png)

### Failure-Case Gallery (Honest Analysis)

![Failure Cases](docs/assets/failure_cases.png)

1. **Harsh Edge / Lighting Mismatch (Alpha, boundary score = `75.25`)**: Even with LAB mean shifting and 5×5 Gaussian feathering, pasting a brightly lit cutout onto a dark, high-contrast background leaves a visible halo.
2. **Poisson Gradient Bleed / Color Shift (`boundary score = 16.22`, recall = `0%`)**: `cv2.seamlessClone` smoothly eliminates the perimeter seam, but bleeds background colors into the object interior, confusing the detector.
3. **Missed Re-Detection under High Augmentation (`0/1` recall)**: Strong rotation (±45°) and downscaling push objects outside YOLO-World's zero-shot comfort zone—demonstrating why re-detection recall should be treated as a diagnostic signal rather than a ground-truth correctness metric.

---

## 6. Limitations & What I Would Do Next

- **Copy-paste vs. generative backgrounds**: Cut-and-paste compositing cannot synthesize realistic contact shadows, perspective foreshortening, or specular lighting. Next step: add an optional GPU backend using ControlNet/inpainting to harmonize backgrounds around fixed masks.
- **Downstream training validation**: Re-detection recall measures whether *YOLO-World* still recognizes pasted objects, not whether a student detector trained on the synthetic data generalizes to real images. Next step: train a `yolov8n` model on 200 synthetic images and evaluate mAP@50 on a held-out real validation split.
- **Text-embedding caching**: Caching CLIP prompt embeddings across frames in `core/detector.py` would cut CPU detection latency significantly when running batch re-detection.

---

## 7. Try It

### Run Locally

```bash
git clone https://github.com/Saksham-19-cyber/autolabel-studio.git
cd autolabel-studio
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

On first run, the app automatically downloads `coco128.zip` (~6.7 MB), `yolov8s-worldv2.pt` (~25 MB), `FastSAM-s.pt` (~23 MB), and CLIP ViT-B/32 (~338 MB). No API keys or logins are required.

### Live Demo & Deployment

- **Live Demo**: *[Add Streamlit Community Cloud / HF Spaces URL after deploying]*
- **Streamlit Community Cloud**: Push this repo to GitHub, connect it at [share.streamlit.io](https://share.streamlit.io), set main file to `app.py`, and Python version to `3.12`.
- **Hugging Face Spaces**: Create a new **Streamlit** Space, push this repo, and it will install `requirements.txt` automatically on CPU Basic (16 GB RAM).
- **Why NOT Vercel**: Vercel serverless functions enforce a 250 MB unzipped bundle limit, 10–60s execution timeouts, and no persistent GPU/model cache—making PyTorch + Ultralytics + CLIP (>1 GB) infeasible on Vercel.

---

## 8. Repo Structure, Tests & License

```text
autolabel-studio/
├── app.py                     # 4-tab Streamlit application
├── core/
│   ├── demo_data.py           # Auto-download & cache COCO128 demo images/backgrounds
│   ├── detector.py            # YOLO-World open-vocabulary detector (<=640px, CPU)
│   ├── segmenter.py           # FastSAM-s box-prompted segmentation + polygon utils
│   ├── synth.py               # Cutout augmentation, overlap check, alpha & Poisson blending
│   ├── metrics.py             # Class balance, size dist, IoU, edge-jump flags, re-detection
│   └── export.py              # ZIP exporter (YOLO labels, COCO JSON, data.yaml)
├── experiments/               # Headless benchmark & evaluation scripts
├── tests/                     # pytest unit tests
├── results/                   # Raw JSON/CSV outputs from all experiments
├── docs/assets/               # Matplotlib plots (dpi 150) & qualitative galleries
├── requirements.txt           # Pinned dependencies (opencv-python-headless)
└── LICENSE                    # AGPL-3.0
```

Run unit tests:

```bash
pytest -v
```

### License & Acknowledgements

This project is licensed under **AGPL-3.0** ([LICENSE](LICENSE)) to match the `ultralytics` dependency. Built with [Ultralytics YOLO-World & FastSAM](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/), and the [COCO128](https://ultralytics.com/assets/coco128.zip) sample dataset.
