"""Recursive-training result tables for the report, computed from the result files only.
Writes <out>/recursion_tables.md and <out>/recursion_tables.json (default out: results/tables).
Rerun whenever a run finishes: python build_tables.py [out_dir]

Generations are numbered as in the paper: generation 1 is trained on real data (g0 in file names).
An arm's mean at a generation uses every seed that reached that generation (n is printed).
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import re
import sys
import time

import numpy as np

RES = os.path.dirname(layout.workdir("report_handover"))
OUT = sys.argv[1] if len(sys.argv) > 1 else layout.workdir("tables")
os.makedirs(OUT, exist_ok=True)
TRAIN_MIX = np.array([0, 42, 44, 14, 0.0])      # SIMPLE SHAPES training set, % of images with 0/1/2/3/4+ shapes
md, J = [], {}


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"


def table(head, rows):
    md.append("| " + " | ".join(head) + " |")
    md.append("|" + "---|" * len(head))
    md.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    md.append("")


md.append("# Recursive-training tables (generated, do not edit)\n")
md.append(f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `analysis/build_tables.py`. "
          "Cells are mean ± sd over seeds (sd with ddof=1), n = seeds that reached that generation. "
          "Generation 1 is the model trained on real data.\n")

# ---------------------------------------------------------------------------------------------- (a) Gaussian25
g25 = json.load(open(f"{RES}/overnight/compare/out/g25_recursive.json"))
NAMES_A = {"det_random": "det, random filtering", "det_hal": "det, Hal(x) filtering, t <= 8 (the paper's window)",
           "det_halw5": "det, Hal(x) filtering, last 5 steps", "det_jspread3": "det, spread filtering (control), t < 3",
           "vnn_random": "VNN, random filtering", "vnn_hal": "VNN, Hal(x) filtering, t <= 8",
           "vnn_spread": "VNN, spread filtering, t <= 8", "vnn_spread5": "VNN, spread filtering, t < 5"}
md.append("## (a) 2D Gaussian grid (25 modes)\n")
md.append("Source: `results/overnight/compare/out/g25_recursive.json` (keys `hall %`, `removed %`). 3 seeds per arm, "
          "102,500 samples generated and 100,000 kept per generation, T = 500. The figure `fig9a` shows det/VNN random, "
          "det/VNN Hal t <= 8, VNN spread t <= 8 and the det spread control t < 3. The two other rows are window variants.\n")
J["g25"] = {}
for key, title in [("hall %", "% hallucinated samples in the generated set"),
                   ("removed %", "% of the generated hallucinations that the filter removes")]:
    md.append(f"### {title}\n")
    rows = []
    for k, lab in NAMES_A.items():
        H = np.array(g25[k][key], float)           # [generation][seed]
        J["g25"].setdefault(k, {})[key] = H.tolist()
        rows.append([lab, H.shape[1]] + [ms(h) if key == "removed %" else f"{h.mean():.2f} ± {h.std(ddof=1):.2f}" for h in H])
    table(["arm", "n"] + [f"gen {g + 1}" for g in range(len(g25["det_hal"]["hall %"]))], rows)
other = [k for k in g25 if k not in NAMES_A]
md.append(f"Other arms in the file: {', '.join(other) if other else 'none'}.\n")

# ---------------------------------------------------------------------------------------------- (b) SIMPLE SHAPES
NAMES_B = {"det_random": "det, random filtering", "det_hal": "det, Hal(x) filtering",
           "det_hal8": "det, Hal(x) filtering, mean of 8 draws",
           "det_spread": "det, spread filtering (control)", "mid_random": "VNN, random filtering",
           "mid_hal": "VNN, Hal(x) filtering", "mid_spread": "VNN, spread filtering",
           "mid_spread_rerun": "VNN, spread filtering, reruns of seeds 0 to 3 (added 12 December)",
           "disc_spread": "VNN with the reference last-step term, spread filtering (added 11 December)"}
PAT = re.compile(r"(det_hal8|det_hal|det_random|det_spread|mid_spread|mid_hal|mid_random|disc_spread)_s(\d)_g(\d)")
lab_files, npz_files = {}, {}
for f in (glob.glob(f"{RES}/supervisor_update/data/shapes_scylla/*/*_g?.json") +
          glob.glob(f"{RES}/overnight/compare/shapes_recursive/det_hal8_s?_g?.json") +   # 8-draw Hal filter (A40, seed 0 2080 Ti)
          glob.glob(f"{RES}/loss_audit/rec_disc/runs/disc_spread_s?_g?.json") +          # reference last-step term (H2, D2)
          glob.glob(f"{RES}/shapes_study/runs/recursive_mid/*_g?.json")):            # local copies last, so they win
    m = PAT.match(os.path.basename(f))
    if m:
        lab_files[(m.group(1), int(m.group(2)), int(m.group(3)))] = f
for f in (glob.glob(f"{RES}/overnight/blank_mitigation/data/scylla_npz/**/*_samples.npz", recursive=True) +
          glob.glob(f"{RES}/overnight/compare/shapes_recursive/det_hal8_s?_g?_samples.npz") +
          glob.glob(f"{RES}/loss_audit/rec_disc/runs/disc_spread_s?_g?_samples.npz") +
          glob.glob(f"{RES}/shapes_study/runs/recursive_mid/*_samples.npz")):
    m = PAT.match(os.path.basename(f))
    if m:
        npz_files[(m.group(1), int(m.group(2)), int(m.group(3)))] = f
G0 = {"det": [f"{RES}/shapes_study/runs/p3/det_s{{s}}_samples.npz", f"{RES}/overnight/seeds5/runs/det_s{{s}}_samples.npz"],
      "mid": [f"{RES}/shapes_study/runs/mid/vnn_mid_s{{s}}_samples.npz", f"{RES}/overnight/seeds5/runs/vnn_mid_s{{s}}_samples.npz"],
      "disc": [f"{RES}/loss_audit/rec_disc/g0/vnn_disc_s{{s}}_samples.npz"]}
for (arm, s, g) in list(lab_files):                    # generation-1 samples live with the generation-1 models
    if g == 0 and (arm, s, g) not in npz_files:
        for f in G0[arm.split("_")[0]]:
            if os.path.exists(f.format(s=s)):
                npz_files[(arm, s, g)] = f.format(s=s)
# Reruns of the arm "VNN, spread filtering" (ledger D2, E3): replicates on the 1080 Ti server on seeds 0 to 2 and the rerun with
# TF32 off on the A40 server on seed 3. Each starts from the generation-1 model of the original arm on its seed.
RERUN = {0: "overnight/blank_mitigation/rep_cerb/runs/spread_s0_rc/spread_s0_rc",
         1: "overnight/blank_mitigation/rep_cerb/runs/spread_s1_rc/spread_s1_rc",
         2: "overnight/blank_mitigation/rep_cerb/runs/spread_s2_rc/spread_s2_rc",
         3: "overnight/blank_mitigation/notf32/runs/spread_s3_nt/spread_s3_nt"}
for s, base in RERUN.items():
    for g in range(5):
        if os.path.exists(f"{RES}/{base}_g{g}.json"):
            lab_files[("mid_spread_rerun", s, g)] = f"{RES}/{base}_g{g}.json"
        if os.path.exists(f"{RES}/{base}_g{g}_samples.npz"):
            npz_files[("mid_spread_rerun", s, g)] = f"{RES}/{base}_g{g}_samples.npz"
counts_json = json.load(open(f"{RES}/overnight/blank_mitigation/data/shape_counts.json"))
S = {}                                                # arm -> seed -> gen -> dict
for (arm, s, g), f in lab_files.items():
    L = json.load(open(f))["labels"]
    d = dict(hall=100 * L["hall"], blank=100 * L["blank"], ratio=100 * L["paper_code_hall"], src=os.path.relpath(f, RES))
    c = None
    if (arm, s, g) in npz_files:
        n = np.load(npz_files[(arm, s, g)])["lab_px"].sum(1)
        c = np.bincount(np.clip(n, 0, 4), minlength=5) / len(n) * 100
    elif str(g) in counts_json.get(arm, {}).get(str(s), {}):
        c = np.array(counts_json[arm][str(s)][str(g)], float)
    if c is not None:
        d.update(tv=0.5 * np.abs(c - TRAIN_MIX).sum(), counts=[round(float(x), 1) for x in c])
    S.setdefault(arm, {}).setdefault(s, {})[g] = d
J["shapes"] = S
md.append("## (b) SIMPLE SHAPES\n")
md.append("Sources: per-generation `*_g?.json` files in `results/shapes_study/runs/recursive_mid/` (runs on the 1080 Ti server), "
          "`results/supervisor_update/data/shapes_scylla/` (copies of runs on the 2080 Ti server) and "
          "`results/overnight/compare/shapes_recursive/` (the 8-draw Hal(x) filter) and "
          "`results/loss_audit/rec_disc/runs/` (the VNN with the reference last-step term, seeds 1 to 3 on the 1080 Ti server, "
          "seeds 0 and 4 on the A40 server with TF32 off), field `labels`. "
          "The reruns of the arm \"VNN, spread filtering\" are in `results/overnight/blank_mitigation/rep_cerb/runs/` "
          "(seeds 0 to 2, 1080 Ti) and `results/overnight/blank_mitigation/notf32/runs/` (seed 3, the A40 server with "
          "TF32 off). Each starts from the generation-1 model of the original arm on its seed, so their generation 1 is that of "
          "the original arm (no shape counts are stored for it in the rerun folders). "
          "Shape counts from `lab_px` in the `*_samples.npz` files. 5,500 samples per generation.\n")
md.append("Four measures. **hall** is our label (two or more shapes of one type, blanks not counted). **blank** is the share of "
          "empty images. **authors' ratio** is the ratio the authors' code logs (`paper_code_hall`), which counts blanks. "
          "**count TV** is the total-variation distance (in % points) between the generated shape-count mix (0/1/2/3/4+ shapes) "
          "and the training mix (0/42/44/14/0).\n")
for key, title in [("hall", "% hallucinated (our label)"), ("ratio", "authors' logged ratio, %"), ("blank", "% empty images"),
                   ("tv", "shape-count TV to the training mix")]:
    md.append(f"### {title}\n")
    rows = []
    for arm, lab in NAMES_B.items():
        if arm not in S:
            continue
        r = [lab]
        for g in range(5):
            v = [S[arm][s][g][key] for s in sorted(S[arm]) if g in S[arm][s] and key in S[arm][s][g]]
            r.append(f"{ms(v)} (n={len(v)})" if v else "")
        rows.append(r)
    table(["arm"] + [f"gen {g + 1}" for g in range(5)], rows)
md.append("### Per seed at generation 5\n")
rows = []
for arm, lab in NAMES_B.items():
    for s in sorted(S.get(arm, {})):
        d = S[arm][s].get(4)
        if d:
            rows.append([lab, s, f"{d['hall']:.1f}", f"{d['blank']:.1f}", f"{d['ratio']:.1f}",
                         f"{d['tv']:.1f}" if "tv" in d else "", "/".join(f"{c:.0f}" for c in d["counts"]) if "counts" in d else "",
                         f"`{d['src']}`"])
table(["arm", "seed", "hall %", "blank %", "authors' ratio %", "count TV", "0/1/2/3/4+ shapes %", "file (under results/)"], rows)
unfinished = [f"{a} s{s} (at generation {max(S[a][s]) + 1})" for a in S for s in S[a] if max(S[a][s]) < 4]
md.append("Not yet at generation 5: " + (", ".join(unfinished) if unfinished else "none") + ".\n")

# ---------------------------------------------------------------------------------------------- (c) MNIST
NAMES_C = {"det_random": "det, random filtering", "det_hal": "det, Hal(x) filtering",
           "det_spread": "det, spread filtering (control)", "vnn_mid_random": "VNN, random filtering",
           "vnn_mid_hal": "VNN, Hal(x) filtering", "vnn_mid_spread": "VNN, spread filtering"}
PATC = re.compile(r"(det_random|det_hal|det_spread|vnn_mid_random|vnn_mid_hal|vnn_mid_spread)_s(\d)_g(\d)\.json$")
M = {}
for f in (glob.glob(f"{RES}/mnist_study/runs/recursive*/*_g?.json") +
          glob.glob(f"{RES}/supervisor_update/data/mnist_dtl/recursive*/*_g?.json")):  # A40 copies last, so they win
    m = PATC.match(os.path.basename(f))
    if m:
        d = json.load(open(f))
        if "metrics" in d:
            M.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = dict(
                d["metrics"], src=os.path.relpath(f, RES))
J["mnist"] = M
md.append("## (c) MNIST\n")
md.append("Sources: `*_g?.json` in `results/mnist_study/runs/recursive*/` and "
          "`results/supervisor_update/data/mnist_dtl/` (copies of the runs on the A40 server), field `metrics`. "
          "FID uses our own LeNet features. 2 seeds per arm, so the ± is the sd of two values.\n")
for key, title, fmt in [("fid", "LeNet FID (lower is better)", 1), ("precision", "precision", 100), ("recall", "recall", 100)]:
    md.append(f"### {title}{' (%)' if fmt == 100 else ''}\n")
    rows = []
    for arm, lab in NAMES_C.items():
        if arm not in M:
            continue
        r = [lab]
        for g in range(5):
            v = [fmt * M[arm][s][g][key] for s in sorted(M[arm]) if g in M[arm][s] and key in M[arm][s][g]]
            r.append(f"{ms(v)} (n={len(v)})" if v else "")
        rows.append(r)
    table(["arm"] + [f"gen {g + 1}" for g in range(5)], rows)
md.append("### Per seed at generation 5\n")
rows = [[lab, s, f"{M[arm][s][4]['fid']:.1f}", f"{100 * M[arm][s][4]['precision']:.1f}", f"{100 * M[arm][s][4]['recall']:.1f}",
         M[arm][s][4].get("n", ""), f"`{M[arm][s][4]['src']}`"]
        for arm, lab in NAMES_C.items() for s in sorted(M.get(arm, {})) if 4 in M[arm][s]]
table(["arm", "seed", "FID", "precision %", "recall %", "n samples", "file (under results/)"], rows)

open(f"{OUT}/recursion_tables.md", "w").write("\n".join(md))
json.dump(J, open(f"{OUT}/recursion_tables.json", "w"), indent=1, default=float)
print("\n".join(md))
