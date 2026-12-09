"""Exact bar heights of the paper's Fig. 7c (Shapes Hal histogram), read from the vector PDF
(arXiv 2406.09358v? page 8, pdftocairo -svg; x calibrated on the 0.01..0.04 grid lines, y on 0..100).
Density histograms: count = height * bin_width * N, N fixed by sum = 1."""
import numpy as np
B = [(0.00179, 3.617), (0.00313, 20.399), (0.00446, 42.607), (0.00579, 69.436), (0.00713, 88.126), (0.00846, 98.578),
     (0.00980, 100.587), (0.01113, 89.835), (0.01246, 75.766), (0.01380, 55.267), (0.01513, 40.094), (0.01646, 25.526),
     (0.01780, 16.383), (0.01913, 11.356), (0.02047, 5.226), (0.02180, 3.823), (0.02313, 2.114), (0.02447, 0.505),
     (0.02580, 0.306), (0.02713, 0.100)]
O = [(0.01720, 61.042), (0.01843, 40.692), (0.01965, 101.734), (0.02088, 101.734), (0.02211, 40.692), (0.02334, 101.734),
     (0.02457, 61.042), (0.02580, 81.391), (0.02825, 20.349), (0.02948, 81.391), (0.03071, 61.042), (0.03194, 20.349),
     (0.03440, 20.349), (0.04054, 20.349)]
wB, wO = 0.0013338, 0.0012280
if __name__ == "__main__":
    hB = np.array([h for _, h in B]); hO = np.array([h for _, h in O])
    print("blue area", (hB * wB).sum(), "orange area", (hO * wO).sum())
    nO = 1 / (hO.min() * wO); nB = 1 / (hB.min() * wB)
    cO = np.round(hO * wO * nO).astype(int); cB = np.round(hB * wB * nB).astype(int)
    print("n_hall ~", nO, cO.sum(), "n_in ~", nB, cB.sum(), "rate %.2f%%" % (100 * cO.sum() / (cO.sum() + cB.sum())))
    # sweep thresholds at bin edges: flag >= edge
    edges = sorted(set([round(x, 5) for x, _ in B] + [round(x, 5) for x, _ in O] + [round(x + wB, 5) for x, _ in B]))
    for e in edges:
        rem = cO[np.array([x for x, _ in O]) >= e - 1e-6].sum() / cO.sum()
        kept = cB[np.array([x for x, _ in B]) < e - 1e-6].sum() / cB.sum()
        if 0.015 < e < 0.024: print(f"thr {e:.4f}: removed {100 * rem:.1f}%  kept {100 * kept:.1f}%  (bins straddle)")
    # AUROC lower/upper bounds from bins (ties within overlap treated as 0.5)
    xsO = np.repeat([x + wO / 2 for x, _ in O], cO); xsB = np.repeat([x + wB / 2 for x, _ in B], cB)
    auc = (xsO[:, None] > xsB[None]).mean() + 0.5 * (xsO[:, None] == xsB[None]).mean()
    print("AUROC from bin centres ~ %.3f" % auc)
