# DefectVision — Learn the code (walkthrough)

Simple English, konjam Tanglish. Computer-vision interview-ku idhu dhaan un strong project — nalla purinjukko.

## 1. board.py — synthetic PCB factory
- Fixed layout: 3 ICs, 6 capacitors, 16 resistors in known `SLOTS`, plus traces, silkscreen labels, mounting holes.
- Defects injected with ground truth: missing component = simply don't draw it; scratch = bright thin line; discoloration = brown translucent circle (`addWeighted` alpha blend).
- Camera realism: ±3% brightness variation + Gaussian noise (sigma 3). Perfect images-la detector work aana use illa.

## 2. detector.py — the inspection pipeline
1. `cv2.absdiff(image, template)` — pixel-by-pixel difference from the golden (clean) board.
2. `np.max(diff, axis=2)` — **most important line.** Brown stain on green board: grayscale brightness almost same, aana colour channels perusa maarum. Grayscale use pannapo discoloration recall 3/20; max-channel-ku maathina 17/20. Interview-la indha story sollu — debugging thinking kaattum.
3. Threshold at 42 → binary mask of "changed" pixels.
4. Morphology: `MORPH_OPEN` (3×3) removes noise specks; `MORPH_CLOSE` (7×7) joins broken pieces of one defect into one region.
5. `findContours` → each changed region; ignore area < 120 px².
6. Classification rules:
   - `minAreaRect` aspect ratio ≥ 4 (long & thin) → scratch.
   - Contour overlaps ≥55% of a known component slot → missing component.
   - Anything else roundish → discoloration.
7. `annotate()` draws boxes/labels; no detections = PASS.

## 3. evaluate.py — honest measurement
- Image-level TP/FP/FN/TN → precision, recall, F1.
- Precision 1.000 = clean board-a oru thadavaiyum FAIL sollala (false alarm factory-la romba costly).
- Recall 0.983 = 60 defect boards-la 59 catch pannichu.
- Confusion table shows *which* types get mixed up (discoloration over a slot → called missing component).

## 4. app.py — Streamlit demo
- Pick a sample board or upload one → side-by-side original vs annotated + PASS/FAIL. Demo-ku perfect.

## Interview Q&A (honest answers)
1. **"Why template differencing instead of deep learning?"** — With a fixed camera and known board layout, template comparison is what real AOI (automated optical inspection) systems start with: no training data needed, fully explainable, fast. Deep learning earns its place when variation (lighting, rotation, board revisions) breaks alignment — I'd add it then, on cropped defect regions.
2. **"Are these real factory images?"** — No, I generated them programmatically with known ground truth so I could measure precision/recall honestly. Real images would need alignment and threshold re-tuning; I documented that in the README.
3. **"What was your hardest bug?"** — Discoloration detection: grayscale differencing missed brown stains on green boards because brightness barely changes. Switching to max per-channel colour difference took recall from 3/20 to 17/20 on that defect type.
4. **"Precision or recall — which matters more here?"** — Both, differently: a missed defect (recall) ships a faulty board to a customer; false alarms (precision) stop the line and waste operator time. I report both plus F1 instead of hiding behind accuracy.
5. **"How would you handle boards photographed at an angle?"** — Align first: detect board corners or use ORB feature matching + homography to warp the photo onto the template, then run the same differencing. Lighting changes would need colour normalisation or per-slot statistical checks.

## Try it yourself
- Lower `DIFF_THRESHOLD` to 25 and watch false positives appear on clean boards; raise to 60 and watch recall drop. Indha trade-off dhaan threshold tuning.
- Add a fourth defect: solder bridge (small bright blob between two pins) and a rule to classify it.
- Rotate a board image by 2 degrees and see the detector fail — then think about alignment.
