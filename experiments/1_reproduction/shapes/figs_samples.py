"""Sample grids and Hal histograms from the existing det runs (CPU only)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
from vnndiff import metrics as pm
SH = ("tri", "sq", "pent")

def combo(px):
    return "+".join(f"{c}{s}" for s, c in zip(SH, px) if c) or "blank"

def grid(ax_rows, imgs, titles, fig, path, suptitle):
    n = len(imgs); cols = 10; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.25))
    for a in np.ravel(axes): a.axis("off")
    for a, im, t in zip(np.ravel(axes), imgs, titles):
        a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=6)
    fig.suptitle(suptitle, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

if __name__ == "__main__":
    summ = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for s in range(3):
        S = np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz"))
        X, h, lab, px = S["X"], S["hal"], S["lab_hall"], S["lab_px"]
        thr = pm.at_keep(h, lab)[0]
        c = Counter(combo(p) for p in px[lab]); summ[s] = dict(hall_combos=c.most_common(12))
        # which shape type is doubled
        dbl = Counter(SH[i] for p in px[lab] for i in range(3) if p[i] >= 2); summ[s]["doubled"] = dict(dbl)
        # all-sample combos (in-support distribution)
        summ[s]["all_combos"] = Counter(combo(p) for p in px).most_common(10)
        missed = np.where(lab & (h <= thr))[0]; caught = np.where(lab & (h > thr))[0]
        fa = np.where(~lab & (h > thr))[0]
        summ[s].update(missed=len(missed), caught=len(caught), false_alarm=len(fa), thr=thr)
        summ[s]["missed_combos"] = Counter(combo(p) for p in px[missed]).most_common(8)
        summ[s]["fa_combos"] = Counter(combo(p) for p in px[fa]).most_common(8)
        if s == 0:
            rng = np.random.default_rng(0)
            o = np.argsort(-h[lab]); idx = np.where(lab)[0][o]
            sel = idx[np.linspace(0, len(idx) - 1, 40).astype(int)]
            grid(None, X[sel], [f"{combo(px[i])}\nHal {h[i]*1e3:.1f}" for i in sel], None,
                 os.path.join(HERE, "fig_hallucinated_s0.png"), "det_s0: hallucinated samples (labels.py), sorted by post-hoc Hal (x1e-3), keep95 threshold %.1f" % (thr * 1e3))
            nsel = rng.choice(np.where(~lab)[0], 40, replace=False)
            grid(None, X[nsel], [f"{combo(px[i])}\nHal {h[i]*1e3:.1f}" for i in nsel], None,
                 os.path.join(HERE, "fig_normal_s0.png"), "det_s0: random in-support samples, post-hoc Hal (x1e-3)")
            m = missed[np.argsort(h[missed])][:30]
            f = fa[np.argsort(-h[fa])][:30]
            grid(None, np.concatenate([X[m], X[f]]), [f"MISS {combo(px[i])}\n{h[i]*1e3:.1f}" for i in m] + [f"FA {combo(px[i])}\n{h[i]*1e3:.1f}" for i in f], None,
                 os.path.join(HERE, "fig_errors_s0.png"), "det_s0 at keep95: lowest-Hal missed hallucinations (MISS) and highest-Hal in-support (FA)")
        ax = axes[s]
        b = np.linspace(np.quantile(h, 0.001), np.quantile(h, 0.999), 80)
        ax.hist(h[~lab], b, density=True, alpha=0.6, label=f"in-support (n={int((~lab).sum())})")
        ax.hist(h[lab], b, density=True, alpha=0.6, label=f"hallucinated (n={int(lab.sum())})")
        ax.axvline(thr, color="k", ls="--", lw=1, label="keep95 threshold")
        ax.set_title(f"det_s{s} post-hoc Hal, AUROC {pm.auroc(h, lab):.3f}", fontsize=9); ax.set_xlabel("Hal(x)")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_hal_hist.png"), dpi=130); plt.close(fig)
    for s in summ: print(s, summ[s])
    json.dump({s: {k: v for k, v in d.items()} for s, d in summ.items()}, open(os.path.join(HERE, "sample_summary.json"), "w"), indent=1, default=str)
