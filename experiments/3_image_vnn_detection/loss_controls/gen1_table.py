"""One table of every generation-1 bottleneck VNN run on SIMPLE SHAPES with the one-pass hybrid loss (ledger H2, C2).
For each run: server, date group, coefficient precision of the vb term, last-step term, hallucination rate, blank
rate, one-draw Hal AUROC, spread AUROC with a bootstrap interval (2,000 resamples, rng seed 0), spread minus Hal,
held-out error. Then group summaries and exact rank-sum tests. Runs that are not finished are skipped.
Writes gen1_table.md and gen1_table.json next to this file.
Usage: python gen1_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np
from scipy.stats import rankdata, mannwhitneyu

HERE = layout.workdir("loss_audit"); RES = os.path.dirname(HERE)
MID = [f"{RES}/shapes_study/runs/mid", f"{RES}/overnight/seeds5/runs"]
EV = [f"{HERE}/eval", f"{RES}/overnight/seeds5/eval", f"{HERE}/eval_dtl"]
# name shown, file stem, directories, server, month, coefficients, last-step term
RUNS = ([(f"vnn_mid_s{s}", f"vnn_mid_s{s}", MID, "1080 Ti", "Nov", "float32", "continuous") for s in range(5)] +
        [(f"vnn_mid_s{s}_rep", f"vnn_mid_s{s}_rep", [f"{HERE}/runs"], "1080 Ti", "Dec", "float32", "continuous") for s in (1, 2, 0, 3, 4)] +
        [("vnn_mid_s5", "vnn_mid_s5", [f"{HERE}/runs"], "A40", "Dec", "float32", "continuous")] +
        [(f"vnn_midn_s{s}", f"vnn_midn_s{s}", [f"{HERE}/runs"], "A40", "Dec", "float32", "continuous") for s in range(5)] +
        [(f"vnn_disc_s{s}", f"vnn_disc_s{s}", [f"{HERE}/rec_disc/g0"], "1080 Ti" if s == 1 else "A40", "Dec", "float64", "discretised")
         for s in range(5)] +
        [("vnn_c64_s1", "vnn_c64_s1", [f"{HERE}/runs"], "1080 Ti", "Dec", "float64", "continuous"),
         ("vnn_c64_s2 (1080 Ti)", "vnn_c64_s2", [f"{HERE}/runs"], "1080 Ti", "Dec", "float64", "continuous"),
         ("vnn_c64_s5", "vnn_c64_s5", [f"{HERE}/runs"], "A40", "Dec", "float64", "continuous")] +
        [(f"vnn_c64_s{s}" + (" (A40)" if s == 2 else ""), f"vnn_c64_s{s}", [f"{HERE}/runs_dtl"], "A40", "Dec", "float64", "continuous")
         for s in (0, 2, 3, 4)])


def auroc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot(cols, y, f):
    rng = np.random.default_rng(0); n = len(y); B = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        B.append(f(*[c[i] for c in cols], y[i]))
    return float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))


rows = []
for shown, stem, dirs, server, month, coef, term in RUNS:
    pre = next((f"{d}/{stem}" for d in dirs if os.path.exists(f"{d}/{stem}.json") and os.path.exists(f"{d}/{stem}_samples.npz")), None)
    if pre is None:
        continue
    d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]
    y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64); sp = S["spread"].astype(np.float64)
    ev = [f"{e}/{stem}.json" for e in EV if os.path.exists(f"{e}/{stem}.json")]
    if "runs_dtl" in pre:
        ev = [e for e in ev if "eval_dtl" in e]
    elif shown.endswith("(1080 Ti)"):
        ev = [e for e in ev if "eval_dtl" not in e]
    lo, hi = boot([sp], y, auroc); dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
    rows.append(dict(name=shown, server=server, month=month, coef=coef, term=term, seed=int(stem.split("_s")[1][0]),
                     hall=100 * L["hall"], n_hall=int(y.sum()), blank=100 * L["blank"], hal_auroc=float(auroc(h, y)),
                     spread_auroc=float(auroc(sp, y)), lo=lo, hi=hi, diff=float(auroc(sp, y) - auroc(h, y)), dlo=dlo, dhi=dhi,
                     spread_in=float(sp[~y].mean()), ratio=float(sp[y].mean() / sp[~y].mean()),
                     heldout=json.load(open(ev[0]))["val"]["mse_of_mean"] if ev else None, src=os.path.relpath(pre, RES)))

md = ["| run | server | trained | vb coefficients | last-step term | hall % (n) | blank % | Hal AUROC | spread AUROC [95%] | spread − Hal [95%] | held-out error |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| `{r['name'].split(' ')[0]}`{' ' + ' '.join(r['name'].split(' ')[1:]) if ' ' in r['name'] else ''} | {r['server']} | {r['month']} | {r['coef']} | {r['term']} | "
              f"{r['hall']:.1f} ({r['n_hall']}) | {r['blank']:.1f} | {r['hal_auroc']:.3f} | {r['spread_auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
              f"{r['diff']:+.3f} [{r['dlo']:+.3f}, {r['dhi']:+.3f}] | {r['heldout']:.5f} |" if r["heldout"] is not None else
              f"| `{r['name']}` | {r['server']} | {r['month']} | {r['coef']} | {r['term']} | {r['hall']:.1f} ({r['n_hall']}) | {r['blank']:.1f} | "
              f"{r['hal_auroc']:.3f} | {r['spread_auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {r['diff']:+.3f} [{r['dlo']:+.3f}, {r['dhi']:+.3f}] | |")
G = {"float32, November (1080 Ti)": lambda r: r["coef"] == "float32" and r["month"] == "Nov",
     "float32, December (all)": lambda r: r["coef"] == "float32" and r["month"] == "Dec",
     "float32, December, A40": lambda r: r["coef"] == "float32" and r["month"] == "Dec" and r["server"] == "A40",
     "float32, December, 1080 Ti": lambda r: r["coef"] == "float32" and r["month"] == "Dec" and r["server"] == "1080 Ti",
     "float32, all": lambda r: r["coef"] == "float32",
     "float64 (all, December)": lambda r: r["coef"] == "float64",
     "float64, A40": lambda r: r["coef"] == "float64" and r["server"] == "A40",
     "float64, continuous term (vnn_c64)": lambda r: r["coef"] == "float64" and r["term"] == "continuous",
     "float64, discretised term (vnn_disc)": lambda r: r["term"] == "discretised",
     "December, all": lambda r: r["month"] == "Dec"}
summ = {}
md += ["", "| group | n | spread AUROC mean ± sd | range | Hal AUROC | spread − Hal | hall % |", "|---|---|---|---|---|---|---|"]
ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
for g, f in G.items():
    R = [r for r in rows if f(r)]
    if not R:
        continue
    a = [r["spread_auroc"] for r in R]; summ[g] = a
    md.append(f"| {g} | {len(R)} | {ms(a)} | {min(a):.3f} to {max(a):.3f} | {ms([r['hal_auroc'] for r in R])} | {ms([r['diff'] for r in R])} | "
              f"{np.mean([r['hall'] for r in R]):.1f} ± {np.std([r['hall'] for r in R], ddof=1) if len(R) > 1 else 0:.1f} |")
tests = {}
md += ["", "| comparison (spread AUROC) | n | difference of means | exact rank-sum p (two-sided) |", "|---|---|---|---|"]
for a, b in [("float32, November (1080 Ti)", "float32, December (all)"), ("float32, November (1080 Ti)", "December, all"),
             ("float32, all", "float64 (all, December)"), ("float32, December (all)", "float64 (all, December)"),
             ("float32, December, A40", "float64, A40"), ("float64, continuous term (vnn_c64)", "float64, discretised term (vnn_disc)")]:
    if a in summ and b in summ and len(summ[a]) > 1 and len(summ[b]) > 1:
        p = float(mannwhitneyu(summ[a], summ[b], alternative="two-sided", method="exact").pvalue)
        tests[f"{a} vs {b}"] = p
        md.append(f"| {a} against {b} | {len(summ[a])} and {len(summ[b])} | {np.mean(summ[a]) - np.mean(summ[b]):+.3f} | {p:.3f} |")
# same seed on the A40 server: float32 (vnn_midn, vnn_mid_s5) against float64 (vnn_disc, vnn_c64)
pairs = []
by = {(r["name"].split(" ")[0], r["server"]): r for r in rows}
md += ["", "| seed (A40) | float32 `mid` run | float64, discretised | float64, continuous |", "|---|---|---|---|"]
for s in (0, 2, 3, 4, 5):
    a = by.get((f"vnn_midn_s{s}" if s < 5 else "vnn_mid_s5", "A40")); b = by.get((f"vnn_disc_s{s}", "A40")); c = by.get((f"vnn_c64_s{s}", "A40"))
    md.append(f"| {s} | " + " | ".join(f"{x['spread_auroc']:.3f}" if x else "" for x in (a, b, c)) + " |")
    pairs.append(dict(seed=s, mid=a and a["spread_auroc"], disc=b and b["spread_auroc"], c64=c and c["spread_auroc"]))
open(f"{HERE}/gen1_table.md", "w").write("\n".join(md) + "\n")
json.dump(dict(rows=rows, groups=summ, tests=tests, pairs=pairs), open(f"{HERE}/gen1_table.json", "w"), indent=1)
print("\n".join(md))
