#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" -c '
import sys
import numpy as np
from core.detector import DEFAULT_DETECTOR_WEIGHTS, DEFAULT_TEXT_CACHE_PATH, detect_objects, load_detector, load_text_cache
from core.segmenter import DEFAULT_SEGMENTER_WEIGHTS, load_segmenter, segment_boxes

det = load_detector(DEFAULT_DETECTOR_WEIGHTS)
seg = load_segmenter(DEFAULT_SEGMENTER_WEIGHTS)
tc = load_text_cache(DEFAULT_TEXT_CACHE_PATH)

img = np.zeros((320, 480, 3), dtype=np.uint8)
img[60:240, 120:320] = (200, 140, 90)
res_rgb, dets = detect_objects(det, img, prompts=["person", "bowl"], conf_threshold=0.05, max_dim=640, text_cache=tc)
clip_loaded = "clip" in sys.modules
assert not clip_loaded, "FAST MODE must not import clip!"
masks = segment_boxes(seg, res_rgb, dets, imgsz=640)
print(f"Smoke test PASSED: dets={len(dets)}, masks={len(masks)}, clip_imported={clip_loaded}")
'
