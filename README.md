# DefectVision — Industrial Visual Inspection with OpenCV

**Problem:** Electronics factories inspect PCB (printed circuit board) assemblies for missing components, scratches and heat/chemical discoloration. Manual inspection is slow and inconsistent. DefectVision is a classic machine-vision inspector: compare each board photo against a clean "golden template", find differing regions with contour analysis, and classify the defect by shape and position.

> ⚠️ Board images are **synthetic**, generated programmatically by `board.py` with known ground truth (90 boards: 30 clean, 20 missing-component, 20 scratch, 20 discoloration). This makes honest precision/recall measurement possible. Real factory images add lighting variation, rotation and reflections — see Limitations.

## How it works
1. **Golden-template differencing** — absolute difference between the board image and a clean reference board.
2. **Max per-channel difference** — a brown stain on a green board barely changes grayscale brightness but shifts colour channels strongly (this single change took discoloration recall from 3/20 to 17/20).
3. **Threshold + morphology** — binarise the difference, opening removes noise specks, closing joins broken regions.
4. **Contour analysis** — ignore regions under 120 px²; classify each remaining contour:
   - long & thin (aspect ratio ≥ 4) → **scratch**
   - fills a known component slot → **missing component**
   - roundish blob elsewhere → **discoloration**
5. **Annotated output** — bounding boxes + labels drawn on the board; PASS/FAIL verdict.

## Measured results (synthetic test set, 90 boards)
| Metric | Value |
|---|---|
| Defect-detection precision | **1.000** (0 false alarms on 30 clean boards) |
| Defect-detection recall | **0.983** (59/60 defect boards caught) |
| F1 | **0.992** |
| Defect-type accuracy | **96.6%** (57/59 detected boards classified correctly) |

Errors are instructive: 2 discoloration blobs overlapping component slots were labelled "missing component", and 1 faint stain was missed. Full confusion table prints from `evaluate.py`; annotated images land in `outputs/annotated/`.

## Tech stack
Python · OpenCV · NumPy · Streamlit (demo UI)

## How to run
```bash
pip install -r requirements.txt
python generate_dataset.py                       # 90 synthetic boards + labels.csv
python evaluate.py                               # precision/recall + confusion table
python detector.py data/sample_images/board_051_scratch.jpg   # single board
streamlit run app.py                             # interactive demo
```

## Screenshots
<!-- Add screenshots here, e.g. an annotated board from outputs/annotated/ -->
_Placeholder — copy a good annotated board image here before sharing publicly._

## Project structure
```
board.py             synthetic PCB renderer + defect injection (ground truth)
generate_dataset.py  builds the 90-image labelled dataset
detector.py          template differencing, contour analysis, classification, annotation
evaluate.py          precision/recall/F1, confusion table, annotated outputs
app.py               Streamlit demo (pick/upload a board, see verdict)
data/                sample_images/ + labels.csv
outputs/             annotated defect boards
LEARN.md             code walkthrough + interview Q&A
```

## What I learned
- Colour-space thinking matters: grayscale differencing missed brown-on-green stains; per-channel max difference fixed it.
- Morphological opening/closing order and kernel size directly trade noise vs broken regions.
- Ground truth with bounding boxes makes evaluation honest — precision/recall beats "it looks like it works".
- Shape rules (aspect ratio, slot overlap) classify defects without any ML model.

## Limitations / next steps
- Assumes fixed camera, fixed board layout and aligned template — real lines need alignment (feature matching/homography) and lighting control.
- Synthetic defects are cleaner than real ones; thresholds tuned here would need re-tuning on real images.
- Next steps: template alignment with ORB features, per-slot colour checks, then a small CNN classifier on cropped defect regions once real labelled data exists.
