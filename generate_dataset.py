"""Generate the synthetic PCB dataset with ground-truth labels.

90 images: 30 clean, 20 missing-component, 20 scratch, 20 discoloration.
Labels go to data/labels.csv. Run:  python generate_dataset.py
"""
import csv
import os

import cv2
import numpy as np

from board import render_board

PLAN = [("none", 30), ("missing_component", 20), ("scratch", 20), ("discoloration", 20)]


def main(outdir="data/sample_images", seed=42):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, idx = [], 0
    for defect, count in PLAN:
        for _ in range(count):
            idx += 1
            img, gt = render_board(rng, defect=None if defect == "none" else defect)
            name = f"board_{idx:03d}_{defect}.jpg"
            cv2.imwrite(os.path.join(outdir, name), img)
            bbox = gt["bbox"] or ("", "", "", "")
            rows.append({"image": name, "defect_type": defect,
                         "bbox_x": bbox[0], "bbox_y": bbox[1], "bbox_w": bbox[2], "bbox_h": bbox[3]})
    with open("data/labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic board images to {outdir} and labels to data/labels.csv")


if __name__ == "__main__":
    main()
