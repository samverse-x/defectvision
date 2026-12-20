"""DefectVision detector: golden-template differencing + contour analysis.

Pipeline (classic machine vision, no deep learning):
  1. Compare the board photo with a clean 'golden template' reference.
  2. Absolute difference -> grayscale -> threshold -> morphological cleanup.
  3. Find contours of differing regions; ignore tiny noise specks.
  4. Classify each region by shape/position:
       - long & thin (high aspect ratio)          -> scratch
       - fills a known component slot             -> missing_component
       - roundish blob anywhere else              -> discoloration
This mirrors how real AOI (automated optical inspection) systems start,
before ML models are added for harder variation.
"""
import cv2
import numpy as np

from board import SLOTS, golden_template

MIN_AREA = 120          # ignore difference specks smaller than this (px^2)
DIFF_THRESHOLD = 42     # grayscale difference needed to count as "changed"


def _overlap_fraction(bbox, slot):
    x, y, w, h = bbox
    sx, sy, sw, sh = slot
    ix = max(0, min(x + w, sx + sw) - max(x, sx))
    iy = max(0, min(y + h, sy + sh) - max(y, sy))
    return (ix * iy) / (sw * sh) if sw * sh else 0


def classify_contour(contour):
    x, y, w, h = cv2.boundingRect(contour)
    area = cv2.contourArea(contour)
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    aspect = max(rw, rh) / max(1.0, min(rw, rh))
    if aspect >= 4.0:
        return "scratch", (x, y, w, h), area
    for name, kind, sx, sy, sw, sh in SLOTS:
        if _overlap_fraction((x, y, w, h), (sx, sy, sw, sh)) >= 0.55 and area <= 1.8 * sw * sh:
            return "missing_component", (x, y, w, h), area
    return "discoloration", (x, y, w, h), area


def detect(image, template=None):
    """Return list of detections: [{type, bbox, area}], largest first."""
    template = golden_template() if template is None else template
    diff = cv2.absdiff(image, template)
    # Max per-channel difference: a brown stain on green board barely changes
    # grayscale brightness but shifts colour channels a lot.
    gray = np.max(diff, axis=2)
    _, mask = cv2.threshold(gray, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)     # remove noise specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)   # join broken regions
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        dtype, bbox, area = classify_contour(c)
        detections.append({"type": dtype, "bbox": bbox, "area": float(area)})
    return sorted(detections, key=lambda d: -d["area"])


def annotate(image, detections):
    out = image.copy()
    colors = {"scratch": (0, 165, 255), "missing_component": (0, 0, 255), "discoloration": (255, 0, 255)}
    for d in detections:
        x, y, w, h = d["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), colors[d["type"]], 2)
        cv2.putText(out, d["type"], (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[d["type"]], 2)
    if not detections:
        cv2.putText(out, "PASS - no defect", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    return out


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_images/board_031_missing_component.jpg"
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    dets = detect(img)
    print(path, "->", dets if dets else "no defect detected")
    cv2.imwrite("outputs/annotated_example.png", annotate(img, dets))
    print("Annotated image: outputs/annotated_example.png")
