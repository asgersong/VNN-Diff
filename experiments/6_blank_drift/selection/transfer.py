"""How a kept set's composition carries into the next generation's generated set, over the stored VNN and det arms.
For each arm/seed/gen g with gen g+1 available: the kept set is rebuilt with the arm's own filter (as recursive.py),
and its true-count histogram (0,1,2,3+) is paired with the generated histogram of gen g+1.
Prints the pairs and least-squares fits of next-gen blank share on kept blank share and kept 3+ share.
Usage: python transfer.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys
from collections import defaultdict

import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/selection")
import offline_eval as o  # noqa: E402


def h4(lab_px):
    c = np.minimum(lab_px.sum(1), 3)
    return np.bincount(c, minlength=4) / len(c)


def main():
    by = defaultdict(dict)
    for arm, seed, gen, p in o.inventory():
        by[(arm, seed)][gen] = p
    # gen-1 sets are shared by every arm of a seed
    g1 = {("vnn", s): by[("vnn_mid", s)][1] for s in range(5)}
    g1.update({("det", s): by[("det", s)][1] for s in range(5)})
    rows = []
    for (arm, seed), gens in sorted(by.items()):
        if "_" not in arm or arm.startswith("vnn_mid") or arm.endswith("_old"):
            continue
        filt = arm.split("_")[1]
        fam = "vnn" if arm.startswith("mid") else "det"
        gens = {1: g1[(fam, seed)], **gens}
        for g in sorted(gens):
            if g + 1 not in gens:
                continue
            S = np.load(gens[g])
            n = len(S["X"])
            if filt == "random":
                idx = np.random.default_rng(seed + 1000 * (g - 1)).choice(n, 5000, replace=False)
            else:
                idx = np.argsort(S[filt], kind="stable")[:5000]
            kept = h4(S["lab_px"][idx])
            nxt = h4(np.load(gens[g + 1])["lab_px"])
            rows.append((arm, seed, g, kept, nxt))
            print(f"{arm} s{seed} g{g}->g{g + 1}: kept {np.round(100 * kept, 1)} -> generated {np.round(100 * nxt, 1)}")
    for fam in ("mid", "det"):
        R = [r for r in rows if r[0].startswith(fam)]
        A = np.array([[1, r[3][0], r[3][3], r[3][1]] for r in R])
        for j, nm in ((0, "blank"), (3, "3+"), (1, "one-shape")):
            y = np.array([r[4][j] for r in R])
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            pred = A @ c
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            print(f"{fam}: next {nm} = {c[0]:.3f} + {c[1]:.2f} kept_blank + {c[2]:.2f} kept_3plus + {c[3]:.2f} kept_1  "
                  f"(R2 {r2:.2f}, n={len(R)})")
            for k, nm2 in ((1, "kept_blank"), (2, "kept_3plus"), (3, "kept_1")):
                print(f"    corr(next {nm}, {nm2}) = {np.corrcoef(A[:, k], y)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
