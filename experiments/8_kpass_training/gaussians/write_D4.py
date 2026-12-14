"""Ledger block D4 of the results ledger: Gaussian25 recursion with K = 8 pass VNNs (seed 0) against the one-pass D1 arms.
Reads results/vnnk8_{spread,random}_s0.json (rsynced from the A40 server, code/results/recursive_kpass) and
param_study/results/recursive/*.json (D1). Inserted before "## E." or replaced in place.
Usage: python write_D4.py "<reading>" """
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys, time

HERE = layout.workdir("overnight/g25rec_k8")
D1 = os.path.join(HERE, "..", "..", "param_study", "results", "recursive")
R = os.environ.get("VNNDIFF_LEDGER")  # a copy of the results ledger to update in place; unset: print the block only
ARMS = [("K = 8 spread", os.path.join(HERE, "results", "vnnk8_spread_s0.json")),
        ("K = 8 random", os.path.join(HERE, "results", "vnnk8_random_s0.json")),
        ("one-pass spread (D1)", os.path.join(D1, "vnn_spread_s0.json")),
        ("one-pass random (D1)", os.path.join(D1, "vnn_random_s0.json")),
        ("det random (D1)", os.path.join(D1, "det_random_s0.json"))]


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
reading = sys.argv[1].strip() if len(sys.argv) > 1 else ""
now = time.strftime("%H:%M UTC on %d December", time.gmtime())
head = "### D4. Gaussian grid with VNNs trained on K = 8 passes (added on 12 December"
blk = f"""{head}, finished about 10:37 UTC on 13 December, one seed)

- Protocol of D1 (T = 500, 100k training points, 102,500 samples per generation, 100,000 kept, 10,000 epochs per
  generation, batch 10k, five generations counting generation 0, fresh model per generation), with the D1 VNN (eps,
  hybrid loss, prior KL 0.01 with prior std 0.3) trained on the mean of 8 passes in every generation (report Eq.
  eq:loss_k, the training of B5). Sampling and scoring as in D1 (one pass per step, x0 spread over 16 passes in the
  window t <= 8). Two arms sharing generation 0: spread filter (keep the 100,000 points with the lowest spread) and
  random subset. Seed 0 only (one seed for lack of time). Run on A40s with TF32 off
  (`overnight/g25rec_k8/`, code `code/exp_recursive_kpass.py`, which adds the model `vnnk8` to
  `experiments/4_recursive_training/gaussians/exp_recursive.py`), 23:21 UTC on 12 December to 10:42 UTC on 13 December, about 2 h 15 min per
  generation. D1 ran on 1080 Tis, so the comparison is of rates only, never of single samples.
- Values per generation, 1 to 5 (`experiments/8_kpass_training/gaussians/write_D4.py`):

{tab}

- D1 at generation 5, seeds 0 to 2, for reference: {d1txt}.
{('- Reading: ' + reading + chr(10)) if reading else ''}
"""
print(blk)
if not R:
    sys.exit(0)
s = open(R).read()
if head in s:
    i = s.index(head); j = s.index("\n## E.", i)
    s = s[:i] + blk + s[j + 1:]
else:
    j = s.index("## E. The empty-image drift")
    s = s[:j] + blk + "\n" + s[j:]
open(R, "w").write(s)
