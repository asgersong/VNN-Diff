"""Re-score the existing det post-hoc Hal under labeller / denominator variants (CPU only)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, json
import numpy as np
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
from vnndiff import metrics as pm
import labels
SH = ("triangle", "square", "pentagon")

def classify_image_orig(img):
    """authors' classify_image incl. the [1:64,1:64] crop, on a copy."""
    a = img.copy()[1:64, 1:64]; a[a > 180] = 255
    return [int(round(np.count_nonzero(a[:, 21*i:21*(i+1)] == 255) / 65)) for i in range(3)]

def variants(S):
    X = S["X"]
    px_orig = np.array([classify_image_orig(x) for x in X])
    names = [labels.cv_string(dict(zip(SH + ("unknown",), c))) for c in S["lab_cv"]]
    # authors' name strings for px (classify_image -> filter_gen_images_new compare)
    px_names = ["_".join(f"{c}_{s}" for s, c in zip(SH, p) if c) for p in px_orig]
    ours = S["lab_hall"]
    blank = S["lab_blank"]
    paper_code = S["lab_paper_code_hall"]
    hall_px_orig = px_orig.max(1) >= 2
    # filter_gen_images_new: clean iff px non-empty, px max<=1 and px name == cv name
    clean_new = np.array([(p.max() >= 1) and (p.max() <= 1) and (pn == cn) for p, pn, cn in zip(px_orig, px_names, names)])
    # unambiguous subset: px and cv agree exactly on counts, no unknown, not blank
    agree = (S["lab_px"] == S["lab_cv"][:, :3]).all(1) & (S["lab_cv"][:, 3] == 0) & ~blank
    out = {
        "ours(px|cv)": (ours, None),
        "px_only": (S["lab_hall_px"], None),
        "cv_only": (S["lab_hall_cv"], None),
        "px_authors_crop": (hall_px_orig, None),
        "paper_code_ratio(cv,str,+blank)": (paper_code, None),
        "not filter_gen_images_new": (~clean_new, None),
        "ours, blanks excluded": (ours, ~blank),
        "ours, px==cv agree only": (ours, agree),
    }
    return out, dict(n=len(X), blank=int(blank.sum()), agree=int(agree.sum()))

if __name__ == "__main__":
    res = {}
    for s in range(3):
        S = dict(np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz")))
        V, info = variants(S)
        res[s] = {"info": info}
        for name, (lab, mask) in V.items():
            h = S["hal"]; l = lab
            if mask is not None:
                h, l = h[mask], lab[mask]
            r = pm.report(h, l.astype(bool))
            res[s][name] = dict(rate=100 * float(l.mean()), n_hall=int(l.sum()), auroc=r["auroc"],
                                keep95=r["keep95"]["removed"], youden=(r["youden"]["removed"], r["youden"]["kept"]))
    for name in res[0]:
        if name == "info": continue
        print(f"{name:35s}", " | ".join(f"s{s}: {res[s][name]['rate']:.2f}% n={res[s][name]['n_hall']} AUC {res[s][name]['auroc']:.3f} k95 {res[s][name]['keep95']:.0f} J {res[s][name]['youden'][0]:.0f}/{res[s][name]['youden'][1]:.0f}" for s in range(3)))
    print({s: res[s]["info"] for s in range(3)})
    json.dump(res, open(os.path.join(HERE, "labvariants.json"), "w"), indent=1)
