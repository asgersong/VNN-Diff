"""Hallucination labels for SIMPLE SHAPES.

The paper (Sec. 5.2) labels a sample as hallucinated "if more than one shape of the same type
occurs in the generated image". The authors' code (supplementary/Shapes/analyse.py) counts
shapes in two ways, and both are ported here.

  count_px  pixels above 180 per 21-px column, divided by 65 and rounded (classify_image).
            Assumes each shape stays in its own column. The original crops [1:64, 1:64],
            one pixel off from where the data is drawn ([0:63, 0:63]). Here the crop matches.
  count_cv  external contours of the thresholded image, classified by the number of
            vertices of approxPolyDP (3/4/5 = triangle/square/pentagon, else unknown).
            Column-agnostic (classify_simple_shapes_cv).

Our label: hallucinated if either method counts two or more of any one shape type.
For comparison, `paper_code_hall` reproduces the logged ratio_hall of the authors' code
(filter_gen_images_cv), which also counts blank images and any "2"/"3" in the contour
string, e.g. two unknown blobs, as hallucinations.
"""
import cv2
import numpy as np

SHAPES = ("triangle", "square", "pentagon")


def count_px(img):
    a = np.asarray(img)[0:63, 0:63]
    white = a > 180
    return {s: int(round(white[:, 21 * i:21 * (i + 1)].sum() / 65)) for i, s in enumerate(SHAPES)}


def count_cv(img):
    _, thresh = cv2.threshold(np.ascontiguousarray(img, dtype=np.uint8), 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = dict.fromkeys(SHAPES + ("unknown",), 0)
    for c in contours:
        v = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
        out[{3: "triangle", 4: "square", 5: "pentagon"}.get(v, "unknown")] += 1
    return out


def cv_string(c):
    """The authors' contour label, e.g. '1_triangle_2_square'."""
    return "_".join(f"{c[s]}_{s}" for s in SHAPES + ("unknown",) if c[s])


def label(images):
    """images: uint8, n x 64 x 64. Returns a dict of per-image arrays."""
    px = [count_px(im) for im in images]
    cv = [count_cv(im) for im in images]
    hall_px = np.array([max(p.values()) >= 2 for p in px])
    hall_cv = np.array([max(c[s] for s in SHAPES) >= 2 for c in cv])
    names = [cv_string(c) for c in cv]
    return dict(
        hall=hall_px | hall_cv,
        hall_px=hall_px,
        hall_cv=hall_cv,
        blank=np.array([not n for n in names]),
        unknown=np.array([c["unknown"] > 0 for c in cv]),
        paper_code_hall=np.array([(not n) or ("2" in n) or ("3" in n) for n in names]),
        px=np.array([[p[s] for s in SHAPES] for p in px]),
        cv=np.array([[c[s] for s in SHAPES + ("unknown",)] for c in cv]),
    )


def summary(lab):
    return {k: float(v.mean()) for k, v in lab.items() if v.dtype == bool}
