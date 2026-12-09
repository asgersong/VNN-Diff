"""Shape-count metrics (as noise_sample.metrics) of existing *_samples.npz files, all 5500 and the spread-kept 5000.
Usage: python existing_stats.py <samples.npz> ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import sys
import numpy as np
import noise_sample as ns
for p in sys.argv[1:]:
    S = np.load(p)
    lab = {k[4:]: S[k] for k in S.files if k.startswith("lab_")}
    print(ns.fmt(p.split("/")[-1].replace("_samples.npz", "") + " all", ns.metrics(S["X"], lab)))
    if "spread" in S.files:
        idx = np.argsort(S["spread"], kind="stable")[:5000]
        print(ns.fmt("   kept(spread)", ns.metrics(S["X"][idx], {k: v[idx] for k, v in lab.items()})))
