"""Synthetic PCB (printed circuit board) image generator.

Draws a fixed-layout board with OpenCV: green substrate, copper traces,
silkscreen labels and components (ICs, capacitors, resistors) in known
slots. Defects can be injected with known ground truth:
  - missing_component : a component is simply not drawn
  - scratch           : a bright thin line across the board
  - discoloration     : a brown translucent blob (heat/chemical damage look)

These are synthetic images for learning/demo - real factory images are
messier (lighting, rotation, reflections), which the README discusses.
"""
import cv2
import numpy as np

W, H = 640, 480
BOARD = (45, 115, 45)        # BGR green substrate
TRACE = (70, 155, 70)        # lighter green traces
SILK = (230, 230, 230)       # white silkscreen text
IC_COLOR = (35, 35, 35)
CAP_COLOR = (170, 90, 30)    # blue capacitor
RES_COLOR = (90, 160, 205)   # tan resistor

# Component slots: (name, kind, x, y, w, h)
SLOTS = (
    [(f"U{i+1}", "ic", 70 + i * 200, 70, 110, 56) for i in range(3)] +
    [(f"C{i+1}", "cap", 80 + i * 95, 200, 36, 36) for i in range(6)] +
    [(f"R{i+1}", "res", 70 + i * 70, 320, 46, 18) for i in range(8)] +
    [(f"R{i+9}", "res", 70 + i * 70, 400, 46, 18) for i in range(8)]
)


def _draw_component(img, kind, x, y, w, h):
    if kind == "ic":
        cv2.rectangle(img, (x, y), (x + w, y + h), IC_COLOR, -1)
        for i in range(6):  # pins
            px = x + 10 + i * (w - 20) // 5
            cv2.rectangle(img, (px, y - 6), (px + 5, y), (180, 180, 180), -1)
            cv2.rectangle(img, (px, y + h), (px + 5, y + h + 6), (180, 180, 180), -1)
        cv2.circle(img, (x + 14, y + 14), 5, SILK, -1)  # pin-1 marker
    elif kind == "cap":
        cv2.circle(img, (x + w // 2, y + h // 2), w // 2, CAP_COLOR, -1)
        cv2.circle(img, (x + w // 2, y + h // 2), w // 2, (200, 200, 200), 2)
        cv2.line(img, (x + 6, y + h // 2), (x + w - 6, y + h // 2), SILK, 2)
    else:  # resistor
        cv2.rectangle(img, (x, y), (x + w, y + h), RES_COLOR, -1)
        for i, col in enumerate([(0, 0, 180), (0, 140, 140), (140, 60, 0)]):  # colour bands
            bx = x + 10 + i * 10
            cv2.rectangle(img, (bx, y), (bx + 4, y + h), col, -1)


def render_board(rng=None, defect=None):
    """Return (image, ground_truth_dict). defect in {None,'missing_component','scratch','discoloration'}."""
    rng = rng or np.random.default_rng(0)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BOARD
    # Traces: horizontal/vertical lines connecting rows of components.
    for y in (98, 218, 329, 409):
        cv2.line(img, (30, y), (W - 30, y), TRACE, 3)
    for x in range(90, W - 60, 95):
        cv2.line(img, (x, 50), (x, H - 40), TRACE, 2)
    # Mounting holes
    for cx, cy in [(25, 25), (W - 25, 25), (25, H - 25), (W - 25, H - 25)]:
        cv2.circle(img, (cx, cy), 10, (160, 160, 160), -1)
        cv2.circle(img, (cx, cy), 5, (60, 60, 60), -1)

    gt = {"defect_type": defect or "none", "bbox": None}
    missing_slot = None
    if defect == "missing_component":
        missing_slot = SLOTS[int(rng.integers(0, len(SLOTS)))]
        gt["bbox"] = missing_slot[2:]
        gt["slot"] = missing_slot[0]

    for name, kind, x, y, w, h in SLOTS:
        cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, SILK, 1)
        if missing_slot and name == missing_slot[0]:
            # Empty pads where the component should be.
            cv2.rectangle(img, (x, y), (x + w, y + h), (90, 140, 90), 1)
            continue
        _draw_component(img, kind, x, y, w, h)

    if defect == "scratch":
        x1, y1 = int(rng.integers(40, W - 240)), int(rng.integers(40, H - 160))
        x2, y2 = x1 + int(rng.integers(140, 260)), y1 + int(rng.integers(-70, 120))
        cv2.line(img, (x1, y1), (x2, y2), (215, 225, 225), 3)
        gt["bbox"] = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
    elif defect == "discoloration":
        cx, cy = int(rng.integers(90, W - 90)), int(rng.integers(90, H - 90))
        r = int(rng.integers(26, 42))
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), r, (25, 65, 125), -1)  # brownish burn stain
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        gt["bbox"] = (cx - r, cy - r, 2 * r, 2 * r)

    # Camera realism: slight brightness variation + sensor noise.
    img = np.clip(img.astype(float) * rng.uniform(0.97, 1.03), 0, 255)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, gt


def golden_template():
    """Clean reference board with no noise - the 'golden sample' factories compare against."""
    img, _ = render_board(np.random.default_rng(0), defect=None)
    return img
