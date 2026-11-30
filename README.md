# AutoLabel Studio

> Turn a text prompt and a handful of reference photos into a segmented, augmented, export-ready object-detection dataset on a standard CPU laptop.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](LICENSE)

![AutoLabel Studio App — Tab 1 Auto-Label](docs/assets/tab1_autolabel.png)

---

## 1. The Problem

Training a custom object detector or instance-segmentation model usually hits the same wall first: **labeling is slow, expensive, and repetitive**. Manually drawing tight bounding boxes and polygon masks for 500–2,000 images takes days of human annotation time—before you even know whether your class definitions or camera angles generalize.

For niche objects or rapid prototypes, you often have only 1–5 example photos and a clear idea of *what* you want to detect (e.g., `"bowl, broccoli, orange"` or `"person, umbrella"`), not a pre-labeled dataset.

---

## 2. The Idea

AutoLabel Studio closes the loop from **text prompt** to **ready-to-train synthetic dataset** using zero-shot foundation models and classical computer vision—running on **CPU within 8 GB RAM**, with no API keys or paid accounts:

1. **Detect**: Open-vocabulary detection with **YOLO-World** (`yolov8s-worldv2`) locates objects from any comma-separated text prompt.
2. **Segment**: Box-prompted **FastSAM-s** turns each detected box into a pixel-accurate foreground mask.
3. **Synthesize**: Segmented cutouts are augmented (scale, rotation, horizontal flip, LAB color/brightness matching) and composited onto varied backgrounds using either **feathered alpha blending** or **Poisson blending** (`cv2.seamlessClone`), enforcing a configurable maximum overlap IoU.
4. **Diagnose & Export**: A built-in Quality Report checks class balance, object-size distribution, pairwise IoU, boundary-artifact flags, and **teacher re-detection rate** (a self-consistency diagnostic running YOLO-World back over the synthetic images), then exports a single ZIP with `images/`, `labels/` (YOLO `.txt`), `annotations.json` (COCO polygons), and `data.yaml`.

```mermaid
flowchart LR
    A["Input Image + Text Prompts"] --> B["YOLO-World (yolov8s-worldv2)"]
    B -->|"Bounding Boxes"| C["FastSAM-s (Box-Prompted)"]
    C -->|"Pixel Masks"| D["Cutout Extractor"]
    D -->|"Scale, Rotate, Flip, LAB Match"| E["Compositor (Alpha / Poisson)"]
    F["Background Pool (COCO128 / Custom)"] --> E
    E -->|"Synthetic Images + Ground Truth"| G["Quality Report (IoU, Edge Jump, Teacher Rate)"]
    E --> H["ZIP Export (YOLO + COCO JSON + data.yaml)"]
```

---

## 3. The Build: Design Decisions & Debugging History

### Key Design Choices
- **CPU-first model selection (`yolov8s-worldv2` + `FastSAM-s`)**: Chosen as the smallest Ultralytics variants that preserve open-vocabulary prompting and instance masks on an 8 GB RAM CPU machine.
- **640px max-dimension cap**: Every input and background image is resized to at most 640px on its longest side (`cv2.INTER_AREA`) before inference and synthesis, keeping memory and latency bounded.
- **Model & prompt caching (`@st.cache_resource`)**: Both models and the encoded CLIP prompt embeddings are cached across Streamlit interactions.
- **Headless OpenCV (`opencv-python-headless`)**: Required for clean deployment on Linux containers without X11/GTK system libraries.

### Three Things That Broke First (and How We Fixed Them)

1. **`cv2.seamlessClone` crashes on boundary-touching masks**  
   Early tests with Poisson blending (`cv2.NORMAL_CLONE`) threw OpenCV assertion errors whenever a rotated cutout's mask touched the 1-pixel edge of its patch or approached the canvas border.  
   **Fix**: Added a 4-pixel zero border (`cv2.copyMakeBorder`) around every transformed cutout and mask, clamped placement coordinates, and added a `try/except cv2.error` fallback to feathered alpha blending.

2. **Re-encoding CLIP text prompts on every image (`24.279s` → `3.435s`)**  
   Calling `model.set_classes(prompts)` inside `detect_objects()` re-ran CLIP ViT-B/32 text encoding on every single frame, pushing CPU detection latency to **24.279s ± 10.641s** per image (and triggering a 338 MB CLIP download + **1,069.2 MB** peak RSS on cold start).  
   **Fix**: Added `ensure_classes()` in [core/detector.py](core/detector.py) and `@st.cache_resource` keyed on the prompt tuple in [app.py](app.py) so `set_classes()` runs once per distinct prompt set. Cached-prompt detection dropped to **3.435s ± 2.076s** per image (**7.1× faster**).

3. **Oversized synthetic cutouts (~46%–50% Large objects before scale cap)**  
   Because COCO128 cutouts already occupy 25–60% of the source frame and our initial placement only capped dimensions at 75% of the canvas, our first run produced a mean normalized object area of **0.170–0.184** with roughly half of all objects in the `Large` bin (`>= 0.12`).  
   **Fix**: Capped placement in [core/synth.py](core/synth.py) (`max_area_frac=0.08`, max dimension `45%` of canvas), bringing mean normalized area down to **0.0585–0.0686** and `Large` share down to **0%–15.5%**.

---

## 4. Results

All experiments were run headlessly; raw JSON/CSV outputs live in `results/` and plots in `docs/assets/`.

> **Note on "Teacher Re-Detection Rate"**: In Experiments 1–2 and Tab 3, we report **teacher re-detection rate**—the fraction of pasted objects re-detected by YOLO-World (`IoU >= 0.30`). Because the source labels came from YOLO-World itself, this is a **self-consistency diagnostic, not a realism or downstream-quality measure** (as confirmed in Experiment 4 below).

### Experiment 1: Alpha vs. Poisson Blending (102 images/mode, 95% Bootstrap CI)

| Blend Mode | Images | GT Objects | Re-Detected | Teacher Re-Detection Rate (95% CI) | Flagged Images | Mean Edge Jump |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Alpha (feathered)** | 102 | 186 | 89 | **47.85%** (`38.25%–57.00%`) | 39 / 102 (38.24%) | 38.11 |
| **Poisson (`seamlessClone`)** | 102 | 186 | 28 | **15.05%** (`9.05%–21.62%`) | 0 / 102 (0.00%) | **4.14** |

Per-case breakdown (each case has `>= 59` GT objects):
- **Alpha**: `food_bowls` (`bowl, broccoli, orange`) **3.23%** (`2/62`, CI `0.00%–8.33%`); `umbrella_person` (`person, umbrella`) **93.85%** (`61/65`, CI `86.30%–100.00%`); `street_bus` (`horse, person`) **44.07%** (`26/59`, CI `32.14%–54.39%`).
- **Poisson**: `food_bowls` **1.61%** (`1/62`, CI `0.00%–5.36%`); `umbrella_person` **38.46%** (`25/65`, CI `24.99%–52.86%`); `street_bus` **3.39%** (`2/59`, CI `0.00%–8.70%`).

![Alpha vs Poisson Blending](docs/assets/exp1_blending_comparison.png)

**Interpretation**: Across 102 synthetic images per mode (186 objects each), Poisson blending reduced mean boundary discontinuity from `38.11` to `4.14` and eliminated all `38.24%` of boundary-artifact flags, while teacher re-detection rate was substantially lower under Poisson (`15.05%`, CI `9.05%–21.62%`) than under Alpha (`47.85%`, CI `38.25%–57.00%`). One untested hypothesis for the per-class spread (e.g., `food_bowls` at `3.23%` vs `umbrella_person` at `93.85%`) is that small food items lose discriminative context when isolated from plates/tables; we directly test the blending color-shift hypothesis next.

---

### Color-Bleed Cause Test: Interior LAB Shift vs. Teacher Re-Detection

To test whether Poisson blending's drop in teacher re-detection rate is associated with interior color distortion, we measured the mean per-pixel L2 shift in LAB space inside the eroded object mask across all `372` placed objects from Experiment 1:

| Blend Mode | Objects | Mean Interior LAB Shift (std) | Detected Mean Shift | Missed Mean Shift |
| :--- | :---: | :---: | :---: | :---: |
| **Alpha** | 186 | **38.20** (±28.03) | 33.37 | 42.63 |
| **Poisson** | 186 | **97.66** (±25.25) | 97.04 | 97.77 |

- **Pooled Pearson correlation** (interior LAB shift vs. re-detection success across `n = 372` objects): ***r* = `-0.3276`**.

![Color-Bleed Cause Test](docs/assets/exp_color_bleed.png)

**Interpretation**: The data supports the color-shift hypothesis: Poisson blending produces **2.56× larger interior LAB distortion** (`97.66` vs `38.20`) than Alpha blending, and higher interior LAB shift correlates negatively with teacher re-detection (*r* = `-0.3276`). Within Alpha alone, missed objects also had higher mean LAB shift (`42.63` vs `33.37` for detected objects).

---

### Experiment 2: Augmentation Strength Sweep & Placement Scale Fix (102 images/level)

| Augmentation | Images | GT Objects | Teacher Re-Detection Rate (95% CI) | Mean Norm. Area (std) | Size Bins (S / M / L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low** | 102 | 200 | **45.00%** (`35.82%–54.19%`) | 0.0585 (±0.0328) | 39 / 161 / 0 |
| **Medium** | 102 | 200 | **42.50%** (`33.16%–52.26%`) | 0.0636 (±0.0377) | 39 / 150 / 11 |
| **High** | 102 | 200 | **40.00%** (`30.39%–49.75%`) | 0.0686 (±0.0431) | 41 / 128 / 31 |

**Before vs. After Placement Scale Cap**:
- **Before cap** (`75%` max dim, `n=30` images/level): mean normalized area was `0.1699–0.1837` (`±0.165–0.189`), with `46%–50%` of objects in `Large`.
- **After cap** (`max_area_frac=0.08`, `45%` max dim, `n=102` images/level): mean normalized area is **`0.0585–0.0686`** (`±0.033–0.043`), with `0%–15.5%` in `Large` and `64%–80.5%` in `Medium`.

![Augmentation Strength Sweep](docs/assets/exp2_aug_sweep.png)

**Interpretation**: Teacher re-detection point estimates decline slightly from `45.00%` (`low`) to `42.50%` (`medium`) to `40.00%` (`high`), but the 95% bootstrap confidence intervals overlap substantially across all three levels—so this dataset does not establish a statistically significant separation between augmentation levels.

---

### Experiment 3: CPU Latency & 10ms-Sampled Peak Memory

**Hardware & Runtime**: Windows 11 (AMD64), `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (12th Gen Intel Core i5, 10 physical / 12 logical cores), `7.69 GB` RAM, Python `3.12.4`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.223`.

**Memory Breakdown (10 ms background `psutil` sampling thread from fresh process)**:
- **Baseline RSS**: `248.5 MB`
- **After `YOLOWorld` load** (`1.092s`): `313.2 MB` (peak `313.2 MB`)
- **After `FastSAM-s` load** (`0.492s`): `364.6 MB` (peak `364.6 MB`)
- **Overall Peak RSS** (during `Detect` / CLIP text encoding): **`1,069.2 MB` (`1.04 GB`)**

| Pipeline Stage | Mean Latency / Image (s) | Std Dev (s) | Peak Process RSS (MB) |
| :--- | :---: | :---: | :---: |
| **Detect (Cold `set_classes`)** | 24.279 | ±10.641 | **1,069.2** |
| **Detect (Cached Prompts)** | **3.435** | ±2.076 | **1,069.2** |
| **Segment (`FastSAM-s`)** | 3.050 | ±0.822 | 469.4 |
| **Synthesize (Alpha)** | 0.209 | ±0.112 | 237.8 |
| **Synthesize (Poisson)** | 0.076 | ±0.027 | 238.8 |

![CPU Latency and Peak RAM](docs/assets/exp3_latency_ram.png)

**Deployment Memory Note**: Because the 10 ms-sampled peak RSS reaches **1,069.2 MB (> 1 GB)** when CLIP ViT-B/32 encodes text prompts, the app **exceeds Streamlit Community Cloud's ~1 GB free-tier RAM ceiling** and may OOM on Community Cloud during cold prompt encoding. It fits comfortably within **Hugging Face Spaces CPU Basic (16 GB RAM)** and local 8 GB laptops.

---

### Experiment 4: Domain Gap — Training `yolov8n` on Synthetic vs. Real COCO128

To measure real downstream utility rather than teacher self-consistency, we trained `yolov8n` (`5` epochs, `imgsz=320`, CPU, `seed=42`) on three training sets for the 6 target classes (`bowl`, `broccoli`, `orange`, `person`, `umbrella`, `horse`) and evaluated all three on the **exact same 33 held-out real COCO128 images** (`141` ground-truth instances, excluding the 3 source images used for cutouts):

| Training Set | Images | Val Real Images | Precision | Recall | **mAP@50** | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic (Alpha)** | 200 (12 cutouts) | 33 (141 inst.) | 0.1122 | 0.2181 | **13.84%** | 9.22% |
| **Synthetic (Poisson)** | 200 (12 cutouts) | 33 (141 inst.) | 0.1877 | 0.2488 | **17.26%** | 10.37% |
| **Real Baseline** | 34 | 33 (141 inst.) | 0.3579 | 0.4426 | **44.55%** | 31.14% |

![Domain Gap Evaluation](docs/assets/exp4_domain_gap.png)

**Interpretation**:
1. **Large synthetic-to-real gap**: Training `yolov8n` on 200 synthetic images derived from only 12 cutouts reaches `13.84%–17.26%` mAP@50 on real images, trailing 34 real training images (`44.55%` mAP@50) by **27–31 percentage points**.
2. **Teacher diagnostic vs. downstream reality**: Even though Poisson scored much *lower* than Alpha on teacher re-detection (`15.05%` vs `47.85%`), **Poisson outperformed Alpha on real held-out `mAP@50` (`17.26%` vs `13.84%`)**. One untested hypothesis is that Poisson's seamless edges reduce boundary shortcut features that hurt generalization to real scenes. Either way, this confirms that teacher re-detection rate cannot be used as a proxy for downstream synthetic data quality.

---

## 5. App UI & Qualitative Gallery

### Streamlit Tabs (Captured via Headless Chromium)

| Tab 1: Auto-Label | Tab 2: Synthetic Generator |
| :---: | :---: |
| ![Tab 1 Auto-Label](docs/assets/tab1_autolabel.png) | ![Tab 2 Synthetic Generator](docs/assets/tab2_generator.png) |
| **Tab 3: Quality Report** | **Tab 4: Export** |
| ![Tab 3 Quality Report](docs/assets/tab3_quality.png) | ![Tab 4 Export](docs/assets/tab4_export.png) |

### Qualitative Pipeline (`Input → Boxes → Masks → Alpha → Poisson`)

![Qualitative Grid](docs/assets/qualitative_grid.png)

### Failure-Case Gallery

![Failure Cases](docs/assets/failure_cases.png)

1. **Harsh Edge / Lighting Mismatch (Alpha, boundary score = `103.07`)**: Even with LAB mean shifting and 5×5 Gaussian feathering, pasting a brightly lit cutout onto a dark background leaves a visible seam.
2. **Poisson Color Shift (`boundary score = 16.22`, teacher rate = `0%`)**: `cv2.seamlessClone` eliminates the perimeter seam but shifts interior object colors (`97.66` mean LAB shift), reducing zero-shot teacher recognition.
3. **Missed Teacher Re-Detection (`0/1`)**: Extreme rotation (±45°) and downscaling push objects outside YOLO-World's zero-shot comfort zone.

---

## 6. Limitations & What I Would Do Next

- **Copy-paste vs. generative backgrounds**: Cut-and-paste compositing cannot synthesize contact shadows, perspective foreshortening, or realistic scene lighting, which limits synthetic-only `yolov8n` performance (`13.84%–17.26%` vs `44.55%` mAP@50). Next step: add an optional GPU backend using ControlNet/inpainting to harmonize backgrounds around fixed masks.
- **Mixed real + synthetic training**: Evaluate mixing 34 real images + 200 synthetic images to test whether synthetic augmentation improves over the `44.55%` real-only baseline.
- **Reducing CLIP memory spike**: Offloading CLIP text encoding or using a lighter quantized text encoder would bring peak RSS below 1 GB so the app fits Streamlit Community Cloud's free tier.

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

- **Live Demo**: *[Add Hugging Face Spaces URL after deploying]*
- **Hugging Face Spaces (Recommended)**: Create a new **Streamlit** Space on CPU Basic (16 GB RAM), push this repo, and it will install `requirements.txt` cleanly.
- **Streamlit Community Cloud**: Note that peak RSS reaches `1,069.2 MB` during cold CLIP prompt encoding (Experiment 3), which exceeds Community Cloud's ~1 GB free-tier RAM limit.
- **Why NOT Vercel**: Vercel serverless functions enforce a 250 MB unzipped bundle limit, 10–60s execution timeouts, and no persistent model cache—making PyTorch + Ultralytics + CLIP (>1 GB) infeasible on Vercel.

---

## 8. Repo Structure, Tests & License

```text
autolabel-studio/
├── app.py                     # 4-tab Streamlit application
├── core/
│   ├── demo_data.py           # Auto-download & cache COCO128 demo images/backgrounds
│   ├── detector.py            # YOLO-World detector + cached set_classes (<=640px, CPU)
│   ├── segmenter.py           # FastSAM-s box-prompted segmentation + polygon utils
│   ├── synth.py               # Cutout augmentation, scale cap, overlap check, alpha/Poisson
│   ├── metrics.py             # Class balance, size dist, IoU, LAB shift, bootstrap CIs
│   └── export.py              # ZIP exporter (YOLO labels, COCO JSON, data.yaml)
├── experiments/               # Headless benchmark, cause-test, and domain-gap scripts
├── tests/                     # pytest unit tests
├── results/                   # Raw JSON/CSV outputs from all experiments
├── docs/assets/               # Matplotlib plots (dpi 150), galleries, & tab screenshots
├── requirements.txt           # Pinned dependencies (opencv-python-headless)
└── LICENSE                    # AGPL-3.0
```

Run unit tests:

```bash
pytest -v
```

### License & Acknowledgements

This project is licensed under **AGPL-3.0** ([LICENSE](LICENSE)) to match the `ultralytics` dependency. Built with [Ultralytics YOLO-World & FastSAM](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/), and the [COCO128](https://ultralytics.com/assets/coco128.zip) sample dataset.
