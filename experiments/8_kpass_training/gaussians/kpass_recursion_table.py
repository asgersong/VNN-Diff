"""Per-generation table of the Gaussian25 recursion with K = 8 pass VNNs (seed 0) against the one-pass arms of
exp_recursive.py. Reads results/vnnk8_{spread,random}_s0.json (rsynced from the A40 server,
code/results/recursive_kpass) and param_study/results/recursive/*.json.
Usage: python kpass_recursion_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os

HERE = layout.workdir("overnight/g25rec_k8")
D1 = os.path.join(HERE, "..", "..", "param_study", "results", "recursive")
ARMS = [("K = 8 spread", os.path.join(HERE, "results", "vnnk8_spread_s0.json")),
        ("K = 8 random", os.path.join(HERE, "results", "vnnk8_random_s0.json")),
        ("one-pass spread", os.path.join(D1, "vnn_spread_s0.json")),
        ("one-pass random", os.path.join(D1, "vnn_random_s0.json")),
        ("det random", os.path.join(D1, "det_random_s0.json"))]


def row(lab, p):
    g = json.load(open(p))["generations"]
    j = lambda xs: " / ".join(xs)
    hall = j("%.2f" % (100 * x["metrics"]["hall"]) for x in g)
    kld = j("%.2f" % x["metrics"]["kld"] for x in g)
    modes = j(str(x["metrics"]["modes_covered"]) for x in g)
    auc = j("%.3f" % x["scores"]["spread"]["auroc"] if "spread" in x["scores"] else "-" for x in g)
    rem = j("%.0f" % (100 * x["kept"]["removed"]) for x in g)
    return f"  | {lab} | {hall} | {kld} | {modes} | {auc} | {rem} |"


tab = "\n".join(["  | arm, seed 0 | hallucinations, % (generations 1 to 5) | histogram KL | modes | spread AUROC | hallucinations removed by the filter, % |",
                 "  |---|---|---|---|---|---|"] + [row(l, p) for l, p in ARMS])
d1 = {a: [json.load(open(os.path.join(D1, f"{a}_s{s}.json")))["generations"][-1]["metrics"] for s in range(3)]
      for a in ("vnn_spread", "vnn_random", "det_random")}
d1txt = ". ".join(a + ": " + ", ".join("%.2f%% (KL %.2f)" % (100 * m["hall"], m["kld"]) for m in d1[a]) for a in d1)
print(tab)
print("one-pass arms at generation 5, seeds 0 to 2: " + d1txt)
