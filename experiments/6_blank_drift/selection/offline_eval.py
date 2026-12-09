"""Step 1: evaluate every rule in rules.py on the stored generated sets (no training).

For each set and rule, the kept set's: hallucination rate (lab_hall), authors' logged ratio (lab_paper_code_hall),
blank rate (lab_blank), true shape-count histogram (lab_px summed, bins 0,1,2,3,4+), its TV to the training set, and
the share of the set's hallucinations removed. Labels are used only to score a kept set, never to choose it.

Usage: python offline_eval.py  -> writes offline.json and prints tables.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import glob
import json
import os
import re
import sys

import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/selection")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import labels  # noqa: E402
import rules  # noqa: E402

TRAIN = f"{RES}/shapes_study/data/train.npz"
KEEP = 5000


def inventory():
    """(arm, seed, gen, path); gen 1 = trained on real data (the arms' g0)."""
    S = f"{RES}/shapes_study/runs"
    O = f"{RES}/overnight"
    inv = []
    for s in range(5):
        p = f"{S}/mid/vnn_mid_s{s}_samples.npz" if s < 3 else f"{O}/seeds5/runs/vnn_mid_s{s}_samples.npz"
        inv.append(("vnn_mid", s, 1, p))
        inv.append(("det", s, 1, f"{S}/jspread_g0/det_s{s}_samples.npz"))
    inv.append(("vnn_mid_ap", 0, 1, f"{O}/seeds5/runs/vnn_mid_ap_s0_samples.npz"))
    for d in (f"{S}/recursive_mid", f"{O}/blank_mitigation/data/scylla_npz/recursive_mid",
              f"{O}/blank_mitigation/data/scylla_npz/recursive"):
        for p in sorted(glob.glob(f"{d}/*_g[1-9]_samples.npz")):
            m = re.match(r"(\w+?)_s(\d)_g(\d)_samples", os.path.basename(p))
            if m and "smoke" not in p:
                inv.append((m.group(1) + ("" if "recursive_mid" in d or m.group(1).startswith("mid") else "_old"),
                            int(m.group(2)), int(m.group(3)) + 1, p))
    return [x for x in inv if os.path.exists(x[3])]


def counts(lab_px):
    c = np.minimum(lab_px.sum(1), 4)
    return np.bincount(c, minlength=5) / len(c)


def metrics(S, idx, tr_hist):
    h = S["lab_hall"]
    hist = counts(S["lab_px"][idx])
    return dict(hall=float(h[idx].mean()), paper=float(S["lab_paper_code_hall"][idx].mean()),
                blank=float(S["lab_blank"][idx].mean()), tv=float(0.5 * np.abs(hist - tr_hist).sum()),
                removed=float(1 - h[idx].sum() / max(h.sum(), 1)), hist=hist.round(4).tolist())


def main():
    tr_hist = counts(labels.label(np.load(TRAIN)["X"])["px"])
    print("training count hist", tr_hist.round(3), "proxy strata", rules.train_strata(TRAIN).round(3))
    out = []
    for arm, seed, gen, p in inventory():
        S = dict(np.load(p))
        st = rules.image_stats(S["X"])
        bases = ["hal"] + (["spread"] if "spread" in S else [])
        gen_m = metrics(S, np.arange(len(S["X"])), tr_hist)
        # proxy quality: agreement of ncc with the true count, and blank recall
        true_c = S["lab_px"].sum(1)
        proxy = dict(acc=float((np.minimum(st["ncc"], 4) == np.minimum(true_c, 4)).mean()),
                     blank_recall=float((st["ncc"][S["lab_blank"]] == 0).mean()) if S["lab_blank"].any() else None)
        for base in bases:
            D = dict(score=S[base], hal=S["hal"])
            D["fgm"] = rules.masked_mean(S[base + "_map"].astype(np.float32)[:, 0], S["X"])
            for r in rules.RULES:
                idx = rules.select(r, D, st, KEEP, TRAIN, np.random.default_rng(seed + 1000 * gen))
                assert len(np.unique(idx)) == KEEP
                out.append(dict(arm=arm, seed=seed, gen=gen, base=base, rule=r, generated=gen_m, proxy=proxy,
                                **metrics(S, idx, tr_hist)))
        print(f"{arm} s{seed} g{gen} n={len(S['X'])} hall {gen_m['hall']:.3f} blank {gen_m['blank']:.3f} "
              f"proxy acc {proxy['acc']:.3f} blank recall {proxy['blank_recall']}", flush=True)
    json.dump(dict(train_hist=tr_hist.tolist(), rows=out), open(f"{HERE}/offline.json", "w"))


if __name__ == "__main__":
    main()
