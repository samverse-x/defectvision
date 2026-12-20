"""Evaluate the detector against ground-truth labels, honestly.

Reports image-level defect detection precision/recall/F1, per-type accuracy,
and a confusion table. Saves annotated images for every defect board.
Run:  python evaluate.py
"""
import csv
import os
from collections import Counter

import cv2

from detector import annotate, detect


def main(labels_path="data/labels.csv", image_dir="data/sample_images"):
    os.makedirs("outputs/annotated", exist_ok=True)
    with open(labels_path) as f:
        rows = list(csv.DictReader(f))
    tp = fp = fn = tn = 0
    type_correct = type_total = 0
    confusion = Counter()
    for row in rows:
        img = cv2.imread(os.path.join(image_dir, row["image"]))
        dets = detect(img)
        predicted = dets[0]["type"] if dets else "none"
        actual = row["defect_type"]
        confusion[(actual, predicted)] += 1
        if actual != "none" and predicted != "none":
            tp += 1
            type_total += 1
            type_correct += int(predicted == actual)
        elif actual == "none" and predicted != "none":
            fp += 1
        elif actual != "none" and predicted == "none":
            fn += 1
        else:
            tn += 1
        if actual != "none":
            cv2.imwrite(f"outputs/annotated/{row['image']}", annotate(img, dets))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"Images evaluated: {len(rows)}  (TP={tp} FP={fp} FN={fn} TN={tn})")
    print(f"Defect detection  precision={precision:.3f}  recall={recall:.3f}  F1={f1:.3f}")
    print(f"Defect-type accuracy (on detected defect boards): "
          f"{type_correct}/{type_total} = {type_correct / type_total:.1%}" if type_total else "no defects detected")
    print("\nConfusion (actual -> predicted):")
    types = ["none", "missing_component", "scratch", "discoloration"]
    print("actual\\pred".ljust(20) + "".join(t[:12].ljust(14) for t in types))
    for a in types:
        print(a.ljust(20) + "".join(str(confusion.get((a, p), 0)).ljust(14) for p in types))
    print("\nAnnotated defect boards saved to outputs/annotated/")


if __name__ == "__main__":
    main()
