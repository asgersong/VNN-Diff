"""Metrics of kept sets (npz with X). Usage: python kept_stats.py <kept.npz> ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import sys
import numpy as np
import noise_sample as ns
for p in sys.argv[1:]:
    print(ns.fmt(p.split("/")[-1].replace(".npz", ""), ns.metrics(np.load(p)["X"])))
