"""Markdown tables for ledger G from runs/es_*.json, post_eval*.json, boot.json and the one-pass references.
Usage: python ledger_tables.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os

import numpy as np

HERE = layout.workdir("overnight/energy")
RES = os.path.abspath(os.path.join(HERE, "..", ".."))
PE = {}
for f in sorted(glob.glob(f"{HERE}/post_eval*.json")):
    PE.update(json.load(open(f)))
BOOT = json.load(open(f"{HERE}/boot.json"))
DET = {f"det_s{s}": json.load(open(f"{RES}/overnight/seeds5/eval/det_s{s}.json")) for s in (0, 1)}
ORDER = ["es_mid_s0", "es_mid_s1", "es_dec_s0", "es_dec_s1", "es_dec_mse_s0", "vnn_mid_s0", "vnn_mid_s1", "dec_mid_s0", "det_s0", "det_s1"]
PATH = {**{n: f"{HERE}/runs/{n}.json" for n in ORDER if n.startswith("es_")},
        **{f"vnn_mid_s{s}": f"{RES}/shapes_study/runs/mid/vnn_mid_s{s}.json" for s in (0, 1)},
        **{f"det_s{s}": f"{RES}/shapes_study/runs/p3/det_s{s}.json" for s in (0, 1)},
        "dec_mid_s0": f"{RES}/overnight/seeds5/runs/dec_mid_s0.json"}
WHAT = {"es_mid": "energy score, bottleneck noise", "es_dec": "energy score, decoder noise", "es_dec_mse": "energy score + MSE, decoder noise",
        "vnn_mid": "one-pass, bottleneck noise (`mid`, C2)", "dec_mid": "one-pass, decoder noise (C7)", "det": "det (C2)"}
print("| run | training | hall % | blank % | authors' ratio % | hallucinated samples | held-out eps error, mean of 10 passes | one pass | noise off |")
print("|---|---|---|---|---|---|---|---|---|")
agg = {}
for n in ORDER:
    d = json.load(open(PATH[n])); L = d["labels"]
    if n in PE:
        h = PE[n]["heldout"]; ho = "%.5f | %.5f | %.5f" % (h["mse_of_mean"], h["mse_mean_loss"], h["mse_noise_off"])
        agg.setdefault(n[:-3], []).append((h["mse_of_mean"], h["mse_mean_loss"], h["mse_noise_off"]))
    else:
        v = DET[n].get("val", DET[n]); ho = "%.5f | same | n/a" % v["mse_of_mean"]
    print("| `%s` | %s | %.2f | %.2f | %.2f | %d | %s |" % (n, WHAT[n[:-3]], 100 * L["hall"], 100 * L["blank"], 100 * L["paper_code_hall"], d["n_hall"], ho))
print()
print("| run | Hal AUROC [95% interval] | Hal keep95 | spread AUROC [95% interval] | spread keep95 | spread minus Hal [95% interval] | mean spread, in-support / hallucinated (ratio) |")
print("|---|---|---|---|---|---|---|")
for n in ORDER:
    d = json.load(open(PATH[n])); S = d["scores"]; b = BOOT[n]
    hal = "%.3f [%.3f, %.3f] | %.1f" % (b["hal"]["auroc"], b["hal"]["lo"], b["hal"]["hi"], S["hal"]["keep95"]["removed"])
    if "spread" in S:
        sp = S["spread"]
        rest = "%.3f [%.3f, %.3f] | %.1f | %+.3f [%+.3f, %+.3f] | %.2e / %.2e (%.2f) |" % (
            b["spread"]["auroc"], b["spread"]["lo"], b["spread"]["hi"], sp["keep95"]["removed"], b["spread_minus_hal"]["diff"],
            b["spread_minus_hal"]["lo"], b["spread_minus_hal"]["hi"], sp["mean_in"], sp["mean_hall"], sp["mean_hall"] / sp["mean_in"])
    else:
        rest = "n/a | n/a | n/a | n/a |"
    print("| `%s` | %s | %s" % (n, hal, rest))
print()
print("| run | t | epoch 25 | epoch 50 | epoch 75 | epoch 100 |")
print("|---|---|---|---|---|---|")
for n in ORDER:
    if n not in PE:
        continue
    for t in ("200", "800"):
        e = PE[n]["by_epoch"]
        fmt = (lambda v: "%.2g" % v) if n.startswith("vnn") else (lambda v: "%.2f" % v if v > 0.095 else "%.3f" % v)
        print("| `%s` | %s | %s |" % (n, t, " | ".join("%.2e / %.2e = %s" % (e[k][t]["spread"], e[k][t]["mse"], fmt(e[k][t]["spread"] / e[k][t]["mse"])) for k in ("25", "50", "75", "100"))))
print()
es = [n for n in ORDER if n.startswith("es_")]
J = {n: json.load(open(PATH[n])) for n in ORDER}
for k in ("hal", "spread"):
    a = [J[n]["scores"][k]["auroc"] for n in es]; kk = [J[n]["scores"][k]["keep95"]["removed"] for n in es]
    print(k, "five es runs: auroc mean %.3f range %.3f-%.3f | keep95 mean %.1f range %.1f-%.1f" % (np.mean(a), min(a), max(a), np.mean(kk), min(kk), max(kk)))
print("hal_traj es:", ["%.3f" % J[n]["scores"]["hal_traj"]["auroc"] for n in es], "mid:", ["%.3f" % J[n]["scores"]["hal_traj"]["auroc"] for n in ("vnn_mid_s0", "vnn_mid_s1") if "hal_traj" in J[n]["scores"]])
for t in ("200", "800"):
    r = [PE[n]["by_epoch"]["100"][t]["spread"] / PE[n]["by_epoch"]["100"][t]["mse"] for n in es]
    r25 = [PE[n]["by_epoch"]["25"][t]["spread"] / PE[n]["by_epoch"]["25"][t]["mse"] for n in es]
    allr = [PE[n]["by_epoch"][k][t]["spread"] / PE[n]["by_epoch"][k][t]["mse"] for n in es for k in ("25", "50", "75", "100")]
    print("t", t, "es var/err epoch 100 range %.2f-%.2f | epoch 25 range %.2f-%.2f | all checkpoints %.2f-%.2f" % (min(r), max(r), min(r25), max(r25), min(allr), max(allr)))
    m = [PE[n]["by_epoch"][k][t]["spread"] / PE[n]["by_epoch"][k][t]["mse"] for n in ("vnn_mid_s0", "vnn_mid_s1") for k in ("25", "50", "75", "100")]
    print("   mid all checkpoints %.1e-%.1e" % (min(m), max(m)))
for n in es:
    h = PE[n]["heldout"]; print(n, "one pass / mean of 10 = %.2f, noise off / mean of 10 = %.2f, heldout spread %.2e" % (h["mse_mean_loss"] / h["mse_of_mean"], h["mse_noise_off"] / h["mse_of_mean"], h["spread"]))
