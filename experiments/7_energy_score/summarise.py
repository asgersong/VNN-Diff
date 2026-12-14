"""Table rows for ledger G from the energy-score runs (runs/es_*.json) and post_eval*.json, next to the one-pass
references of the same seeds (det, vnn_mid). Usage: python summarise.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os

HERE = layout.workdir("overnight/energy")
RES = os.path.abspath(os.path.join(HERE, "..", ".."))
PE = {}
for f in sorted(glob.glob(f"{HERE}/post_eval*.json")):
    PE.update(json.load(open(f)))
REF = {"det_s0": f"{RES}/shapes_study/runs/p3/det_s0.json", "det_s1": f"{RES}/shapes_study/runs/p3/det_s1.json",
       "vnn_mid_s0": f"{RES}/shapes_study/runs/mid/vnn_mid_s0.json", "vnn_mid_s1": f"{RES}/shapes_study/runs/mid/vnn_mid_s1.json"}
runs = {os.path.basename(f)[:-5]: f for f in sorted(glob.glob(f"{HERE}/runs/es_*_s?.json"))}
print("| run | hall % | blank % | authors' ratio % | held-out eps error (mean of 10 passes / one pass / noise off) | Hal AUROC "
      "(keep95) | spread AUROC (keep95) | mean spread, in-support / hallucinated | var / err at t = 200 | at t = 800 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, f in {**runs, **REF}.items():
    d = json.load(open(f)); L, S = d["labels"], d["scores"]
    pe = PE.get(name, {})
    h = pe.get("heldout")
    ho = "%.5f / %.5f / %.5f" % (h["mse_of_mean"], h["mse_mean_loss"], h["mse_noise_off"]) if h else ""
    e = pe.get("by_epoch", {}).get("100") or d.get("eval_spread")
    r = lambda t: "%.2e / %.2e = %.2g" % (e[t]["spread"], e[t]["mse"], e[t]["spread"] / e[t]["mse"]) if e and "mse" in e[t] else ""
    sp = S.get("spread")
    print("| `%s` | %.2f | %.2f | %.2f | %s | %.3f (%.1f) | %s | %s | %s | %s |" % (
        name, 100 * L["hall"], 100 * L["blank"], 100 * L["paper_code_hall"], ho, S["hal"]["auroc"], S["hal"]["keep95"]["removed"],
        "%.3f (%.1f)" % (sp["auroc"], sp["keep95"]["removed"]) if sp else "", "%.2e / %.2e" % (sp["mean_in"], sp["mean_hall"]) if sp else "",
        r("200"), r("800")))
for name in runs:
    d = json.load(open(runs[name])); c = d["loss_curve"][-1]
    print(name, "final epoch:", {k: round(v, 5) for k, v in c.items() if k not in ("epoch", "elapsed_s")}, "| train h %.1f sample h %.1f" % (d["train_s"] / 3600, d["sample_s"] / 3600))
