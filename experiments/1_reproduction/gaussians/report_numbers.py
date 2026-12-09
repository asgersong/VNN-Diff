"""Print the markdown tables used in REPORT.md from out/summary.json (analyse.py) and out/trend.json."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os

import numpy as np

HERE = layout.workdir("overnight/repro_gauss")
S = json.load(open(os.path.join(HERE, "out", "summary.json")))


def f(m, d=1):
    return f"{m[0]:.{d}f} ± {m[1]:.{d}f}"


def per_seed(tag, k):
    print(f"\n#### {tag}, window {k}\n")
    print("| seed | n | hallucinations | rate (%) | between adjacent modes | AUROC | keep95 removed/kept | Youden removed/kept | removed 95%: kept |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in S[tag]["runs"]:
        d = r["detect"][k]
        w = r["where"]
        btw = w["between"] if "between" in w else w["edge"]
        seed = r["file"].split("_s")[1][0]
        print(f"| {seed} | {r['n']:,} | {r['n_hall']} | {100 * r['rate']:.4f} | {btw}/{r['n_hall']} | {d['auroc']:.3f} | "
              f"{d['keep95']['removed']:.1f}/{d['keep95']['kept']:.1f} | {d['youden']['removed']:.1f}/{d['youden']['kept']:.1f} | "
              f"{d['rem95']['kept']:.1f} |")
    m = S[tag][k]
    print(f"| mean ± sd | | | {f(m['rate'], 4)} | | {f(m['auroc'], 3)} | {f(m['keep95_removed'])}/95 | "
          f"{f(m['youden_removed'])}/{f(m['youden_kept'])} | {f(m['rem95_kept'])} |")


def windows(tag):
    print(f"\n#### {tag}: window sensitivity (mean ± sd over seeds)\n")
    print("| window (last k steps) | AUROC | keep95 removed | Youden removed/kept | kept at 95% removed |")
    print("|---|---|---|---|---|")
    for k in ("k5", "k8", "k9", "k15", "k20"):
        if k in S[tag]:
            m = S[tag][k]
            print(f"| {k[1:]} | {f(m['auroc'], 3)} | {f(m['keep95_removed'])} | {f(m['youden_removed'])}/{f(m['youden_kept'])} | {f(m['rem95_kept'])} |")


def where():
    print("\n#### Location of hallucinations in the training-time evaluations (sample seed 0)\n")
    for tag, rows in S["where_trainingeval"].items():
        tot = {}
        for r in rows:
            for kk, v in r.items():
                if isinstance(v, int):
                    tot[kk] = tot.get(kk, 0) + v
        print(f"- {tag}: " + ", ".join(f"{kk} {v}" for kk, v in tot.items()) +
              "  per seed rate % " + " ".join(f"{100 * r['n_hall'] / r['n']:.4f}" for r in rows))


def vnn():
    print("\n#### VNN (phase 1 spread JSONs, both sampling seeds pooled per model)\n")
    groups = {}
    for name, runs in S["vnn"].items():
        if name.endswith("_e3000"):
            continue
        g = "g1d" if name.startswith("g1d") else "g25"
        for sd, r in runs.items():
            groups.setdefault(g, []).append((name, r))
    for g, rows in groups.items():
        win = "aithal_x0|t<15" if g == "g1d" else "aithal_x0|t<=8"
        rate = [100 * r["rate"] for _, r in rows]
        au = [r[win]["auroc"] for _, r in rows if win in r and np.isfinite(r[win]["auroc"])]
        k95 = [r[win]["keep95"]["removed"] for _, r in rows if win in r and "keep95" in r[win]]
        yd = [(r[win]["youden"]["removed"], r[win]["youden"]["kept"]) for _, r in rows if win in r and "youden" in r[win]]
        sp = [r["x0_spread|t<=8"]["auroc"] for _, r in rows if "x0_spread|t<=8" in r]
        print(f"- {g}: {len(set(n for n, _ in rows))} models, {len(rows)} sample sets; rate {np.mean(rate):.4f} ± {np.std(rate, ddof=1):.4f} %; "
              f"Hal ({win}) AUROC {np.mean(au):.3f} ± {np.std(au, ddof=1):.3f}, keep95 removed {np.mean(k95):.1f} ± {np.std(k95, ddof=1):.1f}, "
              f"Youden {np.mean([a for a, _ in yd]):.1f}/{np.mean([b for _, b in yd]):.1f}; x0-spread t<=8 AUROC {np.mean(sp):.3f}")


if __name__ == "__main__":
    for tag, k in (("g1d_e10000", "k15"), ("g1d_e3000", "k15"), ("g25_e10000", "k9")):
        if tag in S:
            per_seed(tag, k)
            windows(tag)
    where()
    vnn()
    print("\n#### Recursive g0 (Gaussian25, T = 500, det, Hal t <= 8)\n")
    for j in S["recursive_g0_T500"]:
        h = j["scores"]["hal"]
        print(f"- n {j['n']} hall {j['n_hall']} ({100 * j['n_hall'] / j['n']:.3f}%), AUROC {h['auroc']:.3f}, keep95 {h['keep95']['removed']:.1f}/95, Youden {h['youden']['removed']:.1f}/{h['youden']['kept']:.1f}")
