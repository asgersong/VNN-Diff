"""Control for the Shapes count bias: drop the top q of each score (no replacement) and compare the kept set.
Scores: hal, spread (VNN), hal / foreground fraction (pixels > 180), spread / foreground fraction."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import sys
import numpy as np
import labels as L
import ug_shapes as G

_, tl = G.train_stats()
for stem in sys.argv[1:]:
    P = np.load(f"out/{stem}_plain.npz")
    X = P["X"]; lab = L.label(X)
    fg = np.maximum((X > 180).mean((1, 2)), 1e-3)
    sc = {k: P[k] for k in ("hal", "spread") if k in P.files}
    sc.update({k + "/fg": v / fg for k, v in list(sc.items())})
    for q in (0.05, 0.1):
        for k, s in sc.items():
            keep = s <= np.quantile(s, 1 - q)
            sub = {kk: v[keep] for kk, v in lab.items()}
            m = G.shape_metrics(X[keep], sub, tl)
            print(f"{stem} q{q} {k:10s} hall {m['hall']:.2f}% blank {m['blank']:.2f} countTV {m['count_tv']:.3f} "
                  f"comboTV {m['combo_tv']:.3f} H {m['combo_entropy']:.3f}")
    m = G.shape_metrics(X, lab, tl)
    print(f"{stem} all hall {m['hall']:.2f}% countTV {m['count_tv']:.3f} comboTV {m['combo_tv']:.3f} H {m['combo_entropy']:.3f}")
