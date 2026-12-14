"""Replicates on the 1080 Ti server (11 December) of the original VNN spread-filter recursion arm of ledger D2 (`mid_spread`),
seeds 0, 1 and 2, which ran on the 1080 Ti server in November. Why: the valid rerun of seed 3 on the A40 server ended generation 5 at
25.8% hallucinations where the original has 1.7% (ledger E3), and the arm with the reference last-step term ends at
57, 10 and 48% (seeds 1 to 3). These runs repeat the arm on the server, seeds and generation-1 models of the
originals.
  spread_s<seed>_rc   plain lowest-spread selection (rule "base"), 5,000 of 5,500 kept, 5 generations
Same code path and settings as notf32/configs.py (selection/rec_select.py, micro_batch 32, sample_batch 200,
posthoc_batch 100, as the original arms of overnight/recmid). Generation 1 is read from shapes_study/runs/mid.
Usage: python configs.py spread_s<seed>_rc[_smoke]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/6_blank_drift/selection")
import json
import os
import sys

HERE = layout.workdir("overnight/blank_mitigation/rep_cerb")
from configs import MID, RES  # noqa: E402

SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100, posthoc_batch=100)
if __name__ == "__main__":
    name = sys.argv[1]
    smoke = name.endswith("_smoke")
    arm = name.removesuffix("_smoke")
    assert arm.startswith("spread_s") and arm.endswith("_rc"), arm
    seed = int(arm[len("spread_s"):-len("_rc")])
    g0 = f"{RES}/shapes_study/runs/mid/vnn_mid_s{seed}"
    if not os.path.exists(g0 + ".json"):
        g0 = f"{RES}/overnight/seeds5/runs/vnn_mid_s{seed}"
    assert os.path.exists(g0 + ".json") and os.path.exists(g0 + "_samples.npz"), g0
    cfg = {**MID, "micro_batch": 32, "sample_batch": 200, "posthoc_batch": 100, "name": name, "seed": seed, "filter": "base",
           "base": "spread", "g0": g0, **(SMOKE if smoke else {})}
    print(json.dumps(cfg))
