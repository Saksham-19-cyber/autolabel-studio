"""AutoLabel Studio: Open-vocabulary detection, FastSAM segmentation, and synthetic dataset generation."""

from __future__ import annotations

import io
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.demo_data import get_background_pool, list_demo_images, load_rgb_image
from core.detector import (
    DEFAULT_DETECTOR_WEIGHTS,
    DEFAULT_TEXT_CACHE_PATH,
    detect_objects,
    draw_detections,
    ensure_classes,
    get_memory_headroom_mb,
    load_detector,
    load_text_cache,
    parse_prompts,
)
from core.export import export_dataset_zip
from core.metrics import compute_dataset_stats, compute_redetection_recall
from core.segmenter import DEFAULT_SEGMENTER_WEIGHTS, load_segmenter, segment_boxes
from core.synth import extract_cutouts, generate_dataset

CUSTOM_MODE_MIN_HEADROOM_MB = 900.0

st.set_page_config(
    page_title="AutoLabel Studio",
    page_icon="ðŸ·ï¸",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLO-World (yolov8s-worldv2) on CPU...")
def get_detector() -> Any:
    return load_detector(DEFAULT_DETECTOR_WEIGHTS)


@st.cache_resource(show_spinner="Loading precomputed COCO-80 text cache...")
def get_text_cache() -> tuple[list[str], Any]:
    return load_text_cache(DEFAULT_TEXT_CACHE_PATH)


@st.cache_resource(show_spinner="Encoding text prompts for YOLO-World...")
def get_detector_for_prompts(prompts_tuple: tuple[str, ...], use_fast_cache: bool = True) -> Any:
    model = get_detector()
    tc = get_text_cache() if use_fast_cache else None
    ensure_classes(model, list(prompts_tuple), text_cache=tc)
    return model


@st.cache_resource(show_spinner="Loading FastSAM-s on CPU...")
def get_segmenter() -> Any:
    return load_segmenter(DEFAULT_SEGMENTER_WEIGHTS)


@st.cache_data(show_spinner="Downloading/loading demo images (COCO128)...")
def get_demo_image_paths() -> list[str]:
    return [str(p) for p in list_demo_images(limit=16)]


def _decode_uploaded_image(uploaded_file: Any) -> np.ndarray | None:
    """Safely decode an uploaded image file to an HxWx3 uint8 RGB numpy array."""
    if uploaded_file is None:
        return None
    raw = uploaded_file.getvalue()
    if not raw:
        return None
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def _init_session_state() -> None:
    defaults = {
        "source_rgb": None,
        "detections": [],
        "masks": [],
        "prompts": [],
        "use_fast_cache": True,
        "cutouts": [],
        "synthetic_samples": [],
        "quality_stats": None,
        "redetection_report": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    _init_session_state()

    st.title("AutoLabel Studio")
    st.caption(
        "Open-vocabulary detection (YOLO-World) + box-prompted segmentation (FastSAM-s) "
        "+ synthetic data generation on CPU."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["1. Auto-Label", "2. Synthetic Generator", "3. Quality Report", "4. Export"]
    )

    # ------------------------------------------------------------------
    # TAB 1: AUTO-LABEL
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Open-Vocabulary Detection & Segmentation")
        col_left, col_right = st.columns([1, 2])

        with col_left:
            input_mode = st.radio(
                "Image Source",
                options=["Demo Image (COCO128)", "Upload Image"],
                horizontal=True,
            )

            source_rgb: np.ndarray | None = None
            if input_mode == "Demo Image (COCO128)":
                try:
                    demo_paths = get_demo_image_paths()
                    if demo_paths:
                        selected_demo = st.selectbox(
                            "Select a demo image",
                            options=demo_paths,
                            format_func=lambda p: p.replace("\\", "/").split("/")[-1],
                        )
                        source_rgb = load_rgb_image(selected_demo)
                    else:
                        st.warning("No demo images found in cache.")
                except Exception as exc:
                    st.error(f"Could not load demo images: {exc}")
            else:
                uploaded = st.file_uploader(
                    "Upload an image (JPG, PNG, WEBP)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded is not None:
                    try:
                        source_rgb = _decode_uploaded_image(uploaded)
                        if source_rgb is None:
                            st.error("Uploaded file is empty.")
                    except Exception as exc:
                        st.error(f"Could not decode uploaded image: {exc}")

            prompt_mode = st.radio(
                "Prompt Mode",
                options=[
                    "Fast Mode (80 COCO classes, no CLIP)",
                    "Custom Mode (Free-text via live CLIP)",
                ],
                index=0,
                help="Fast Mode uses precomputed COCO-80 embeddings to stay lightweight in cloud containers.",
            )
            use_fast_mode = prompt_mode.startswith("Fast Mode")

            selected_prompts: list[str] = []
            custom_blocked_reason: str | None = None
            if use_fast_mode:
                try:
                    coco_classes, _ = get_text_cache()
                    selected_prompts = st.multiselect(
                        "Select Object Classes",
                        options=coco_classes,
                        default=["person", "bowl", "broccoli", "orange", "cup", "chair"],
                    )
                except Exception as exc:
                    st.error(f"Could not load precomputed text cache: {exc}")
            else:
                headroom_mb = get_memory_headroom_mb()
                if headroom_mb < CUSTOM_MODE_MIN_HEADROOM_MB:
                    custom_blocked_reason = (
                        f"Custom Mode (live CLIP) requires ~{CUSTOM_MODE_MIN_HEADROOM_MB:.0f} MB free RAM, "
                        f"but only {headroom_mb:.0f} MB is available in this container. "
                        "Use Fast Mode here, or run locally / on Hugging Face Spaces (16 GB RAM)."
                    )
                    st.warning(custom_blocked_reason)
                prompt_text = st.text_input(
                    "Object Prompts (comma-separated)",
                    value="person, bowl, banana, cup, dog, bicycle",
                    help="Enter any object classes you want YOLO-World to detect.",
                    disabled=custom_blocked_reason is not None,
                )

            conf_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.05,
                max_value=0.90,
                value=0.25,
                step=0.05,
            )

            run_btn = st.button(
                "Run Auto-Label",
                type="primary",
                width="stretch",
                disabled=custom_blocked_reason is not None,
            )

        with col_right:
            if run_btn:
                if source_rgb is None:
                    st.error("Please select a demo image or upload a valid image first.")
                else:
                    prompts: list[str] = []
                    if use_fast_mode:
                        if not selected_prompts:
                            st.error("Please select at least one class from the Fast Mode list.")
                        else:
                            prompts = list(selected_prompts)
                    else:
                        try:
                            prompts = parse_prompts(prompt_text)
                        except ValueError as err:
                            st.error(str(err))

                    if prompts:
                        progress = st.progress(0, text="Running YOLO-World detection...")
                        try:
                            tc = get_text_cache() if use_fast_mode else None
                            detector = get_detector_for_prompts(tuple(prompts), use_fast_cache=use_fast_mode)
                            resized_rgb, detections = detect_objects(
                                detector,
                                source_rgb,
                                prompts=prompts,
                                conf_threshold=conf_threshold,
                                max_dim=640,
                                text_cache=tc,
                            )
                        except ModuleNotFoundError as exc:
                            progress.empty()
                            st.error(
                                f"Missing dependency ({exc.name}) required for Custom Mode. "
                                "Switch to Fast Mode or install all packages from requirements.txt."
                            )
                            detections = []
                            resized_rgb = source_rgb
                        except MemoryError:
                            progress.empty()
                            st.error("Out of memory during detection. Switch to Fast Mode or reduce image count.")
                            detections = []
                            resized_rgb = source_rgb
                        except Exception as exc:
                            progress.empty()
                            st.error(f"Detection failed: {exc}")
                            detections = []
                            resized_rgb = source_rgb
                        else:
                            progress.progress(50, text="Running FastSAM-s segmentation...")
                            if not detections:
                                progress.empty()
                                st.session_state["source_rgb"] = resized_rgb
                                st.session_state["detections"] = []
                                st.session_state["masks"] = []
                                st.session_state["cutouts"] = []
                                st.session_state["prompts"] = prompts
                                st.session_state["use_fast_cache"] = use_fast_mode
                                st.warning(
                                    "No objects detected for the given prompts and confidence threshold. "
                                    "Try lowering the confidence slider or broadening your prompts."
                                )
                            else:
                                try:
                                    segmenter = get_segmenter()
                                    masks = segment_boxes(segmenter, resized_rgb, detections, imgsz=640)
                                    cutouts = extract_cutouts(resized_rgb, detections, masks)
                                    progress.progress(100, text="Done!")
                                    progress.empty()

                                    st.session_state["source_rgb"] = resized_rgb
                                    st.session_state["detections"] = detections
                                    st.session_state["masks"] = masks
                                    st.session_state["cutouts"] = cutouts
                                    st.session_state["prompts"] = prompts
                                    st.session_state["use_fast_cache"] = use_fast_mode
                                    st.session_state["synthetic_samples"] = []
                                    st.session_state["quality_stats"] = None
                                    st.session_state["redetection_report"] = None
                                except Exception as exc:
                                    progress.empty()
                                    st.error(f"Segmentation failed: {exc}")

            if st.session_state["source_rgb"] is not None and st.session_state["detections"]:
                overlay = draw_detections(
                    st.session_state["source_rgb"],
                    st.session_state["detections"],
                    st.session_state["masks"],
                )
                st.image(overlay, caption="Detections + FastSAM Masks", width="stretch")

                rows = []
                for idx, (det, mask) in enumerate(
                    zip(st.session_state["detections"], st.session_state["masks"])
                ):
                    x1, y1, x2, y2 = [round(v, 1) for v in det.bbox_xyxy]
                    rows.append(
                        {
                            "ID": idx + 1,
                            "Class": det.class_name,
                            "Confidence": round(det.confidence, 3),
                            "Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                            "Mask Pixels": int(np.count_nonzero(mask)),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            elif source_rgb is not None:
                st.image(source_rgb, caption="Input Preview", width="stretch")
            else:
                st.info("Select a demo image or upload one to begin.")

    # ------------------------------------------------------------------
    # TAB 2: SYNTHETIC GENERATOR
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Synthetic Dataset Generator")
        cutouts = st.session_state["cutouts"]
        if not cutouts:
            st.info("Run **Auto-Label** in Tab 1 first to extract segmented object cutouts.")
        else:
            st.success(f"Ready with **{len(cutouts)}** segmented object cutout(s).")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                num_images = st.slider("Number of synthetic images", min_value=1, max_value=50, value=12)
            with c2:
                bg_source = st.selectbox(
                    "Background Source",
                    options=["COCO128 Background Pool", "Upload Custom Backgrounds"],
                )
            with c3:
                blend_mode = st.selectbox("Blending Mode", options=["alpha", "poisson"])
            with c4:
                aug_strength = st.selectbox("Augmentation Strength", options=["low", "medium", "high"], index=1)

            c5, c6 = st.columns(2)
            with c5:
                max_objs = st.slider("Max objects per image", min_value=1, max_value=6, value=3)
            with c6:
                max_iou = st.slider("Max overlap IoU between objects", min_value=0.05, max_value=0.60, value=0.25, step=0.05)

            custom_bgs: list[np.ndarray] = []
            if bg_source == "Upload Custom Backgrounds":
                bg_files = st.file_uploader(
                    "Upload 1 or more background images",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                )
                for f in bg_files or []:
                    try:
                        img = _decode_uploaded_image(f)
                        if img is not None:
                            custom_bgs.append(img)
                    except Exception:
                        pass

            gen_btn = st.button("Generate Synthetic Dataset", type="primary")
            if gen_btn:
                if bg_source == "Upload Custom Backgrounds" and not custom_bgs:
                    st.error("Please upload at least one valid background image.")
                else:
                    backgrounds = custom_bgs if custom_bgs else get_background_pool(max_count=30)
                    pbar = st.progress(0, text="Synthesizing images...")

                    def _on_prog(done: int, total: int) -> None:
                        pbar.progress(int(done * 100 / total), text=f"Generated {done}/{total} images...")

                    samples = generate_dataset(
                        cutouts=cutouts,
                        backgrounds=backgrounds,
                        num_images=num_images,
                        blend_mode=blend_mode,  # type: ignore[arg-type]
                        aug_strength=aug_strength,  # type: ignore[arg-type]
                        objects_per_image=(1, max_objs),
                        max_overlap_iou=max_iou,
                        max_dim=640,
                        base_seed=42,
                        progress_callback=_on_prog,
                    )
                    pbar.empty()
                    st.session_state["synthetic_samples"] = samples
                    st.session_state["quality_stats"] = compute_dataset_stats(samples)
                    st.session_state["redetection_report"] = None

            samples = st.session_state["synthetic_samples"]
            if samples:
                show_boxes = st.checkbox("Overlay ground-truth YOLO boxes in preview", value=False)
                st.write(f"Showing preview of **{min(12, len(samples))}** of **{len(samples)}** generated images:")
                cols = st.columns(3)
                for idx, sample in enumerate(samples[:12]):
                    img_vis = sample.image_rgb
                    if show_boxes and sample.annotations:
                        from core.detector import Detection

                        gt_dets = [
                            Detection(
                                bbox_xyxy=o.bbox_xyxy,
                                confidence=1.0,
                                class_id=o.class_id,
                                class_name=o.class_name,
                            )
                            for o in sample.annotations
                        ]
                        img_vis = draw_detections(img_vis, gt_dets)
                    with cols[idx % 3]:
                        st.image(
                            img_vis,
                            caption=f"synth_{idx:04d} | objs={len(sample.annotations)} | edge_jump={sample.boundary_discontinuity:.1f}",
                            width="stretch",
                        )

    # ------------------------------------------------------------------
    # TAB 3: QUALITY REPORT
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Synthetic Dataset Quality Report")
        samples = st.session_state["synthetic_samples"]
        stats = st.session_state["quality_stats"]
        if not samples or stats is None:
            st.info("Generate synthetic images in Tab 2 to inspect quality metrics.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Synthetic Images", stats["num_images"])
            m2.metric("Total Placed Objects", stats["total_objects"])
            m3.metric("Mean Pairwise IoU", f"{stats['overlap_stats']['mean_iou']:.3f}")
            m4.metric(
                "Flagged Blend Images",
                f"{stats['blend_quality']['flagged_count']} / {stats['num_images']}",
            )

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Class Balance**")
                cls_counts = stats["class_counts"]
                if cls_counts:
                    df_cls = pd.DataFrame(
                        {"Class": list(cls_counts.keys()), "Count": list(cls_counts.values())}
                    )
                    st.bar_chart(df_cls.set_index("Class"))
                else:
                    st.warning("No objects placed.")

            with c_right:
                st.markdown("**Object-Size Distribution (Normalized Area)**")
                areas = stats["size_distribution"]["normalized_areas"]
                if areas:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    ax.hist(areas, bins=15, color="#33b5e5", edgecolor="black", alpha=0.8)
                    ax.set_xlabel("Normalized BBox Area (w * h)")
                    ax.set_ylabel("Object Count")
                    ax.set_title(
                        f"Small: {stats['size_distribution']['small_count']} | "
                        f"Med: {stats['size_distribution']['medium_count']} | "
                        f"Large: {stats['size_distribution']['large_count']}"
                    )
                    st.pyplot(fig)
                    plt.close(fig)

            st.markdown("**Overlap & Blend Diagnostics**")
            st.write(
                f"- Max pairwise IoU between placed objects: **{stats['overlap_stats']['max_iou']:.3f}** "
                f"(across {stats['overlap_stats']['pairs_count']} pairs)\n"
                f"- Mean boundary color jump: **{stats['blend_quality']['mean_boundary_score']:.1f}** "
                f"(flag threshold: {stats['blend_quality']['boundary_threshold']})\n"
                f"- Poisson fallback count: **{stats['blend_quality']['poisson_fallback_images']}** image(s)"
            )

            flagged = stats["blend_quality"]["flagged_indices"]
            if flagged:
                st.warning(f"Flagged {len(flagged)} image(s) with high boundary discontinuity or blend fallback:")
                f_cols = st.columns(min(4, len(flagged)))
                for i, img_idx in enumerate(flagged[:4]):
                    with f_cols[i]:
                        st.image(
                            samples[img_idx].image_rgb,
                            caption=f"synth_{img_idx:04d} (score={samples[img_idx].boundary_discontinuity:.1f})",
                            width="stretch",
                        )

            st.divider()
            st.markdown("**Diagnostic: Teacher Re-Detection Rate**")
            st.caption(
                "Runs the teacher detector (YOLO-World) on the generated synthetic images and reports "
                "the fraction of pasted objects re-detected (IoU >= 0.30). Note: this is a self-consistency "
                "diagnostic, not a realism measure, since the labels came from the same model."
            )
            if st.button("Compute Teacher Re-Detection Rate", type="primary"):
                try:
                    use_fc = bool(st.session_state.get("use_fast_cache", True))
                    detector = get_detector_for_prompts(tuple(st.session_state["prompts"]), use_fast_cache=use_fc)
                    pbar = st.progress(0, text="Evaluating teacher re-detection rate...")

                    def _on_eval(done: int, total: int) -> None:
                        pbar.progress(int(done * 100 / total), text=f"Evaluated {done}/{total} images...")

                    report = compute_redetection_recall(
                        samples=samples,
                        detector_model=detector,
                        prompts=st.session_state["prompts"],
                        conf_threshold=0.25,
                        iou_threshold=0.30,
                        max_dim=640,
                        progress_callback=_on_eval,
                    )
                    pbar.empty()
                    st.session_state["redetection_report"] = report
                except Exception as exc:
                    st.error(f"Teacher re-detection check failed: {exc}")

            report = st.session_state["redetection_report"]
            if report is not None:
                st.metric(
                    "Teacher Re-Detection Rate",
                    f"{report['redetection_recall'] * 100:.1f}%",
                    help=(
                        f"{report['redetected_objects']} / {report['total_gt_objects']} pasted objects "
                        f"re-detected (95% CI: {report['ci_95_low']*100:.1f}%–{report['ci_95_high']*100:.1f}%)"
                    ),
                )
                if report["per_class_recall"]:
                    df_rec = pd.DataFrame(
                        [
                            {"Class": k, "Teacher Re-Detection Rate": round(v, 3)}
                            for k, v in report["per_class_recall"].items()
                        ]
                    )
                    st.dataframe(df_rec, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: EXPORT
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Export Labeled Dataset (ZIP)")
        samples = st.session_state["synthetic_samples"]
        prompts = st.session_state["prompts"]
        if not samples:
            st.info("Generate synthetic images in Tab 2 before exporting.")
        else:
            st.write(
                f"Archive includes `images/`, `labels/` (YOLO `.txt`), `annotations.json` (COCO polygons), "
                f"and `data.yaml` for **{len(samples)}** synthetic images."
            )
            zip_bytes = export_dataset_zip(samples, class_names=prompts)
            st.download_button(
                label="Download AutoLabel Studio Dataset (.zip)",
                data=zip_bytes,
                file_name="autolabel_studio_dataset.zip",
                mime="application/zip",
                type="primary",
            )


if __name__ == "__main__":
    main()
