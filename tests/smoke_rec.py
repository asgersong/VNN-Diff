"""Smoke test of g25_recursive.py: 2 generations, 300 epochs, 10k points, output in a scratch dir."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/4_recursive_training/gaussians")
import sys, functools
import g25_recursive as GR
GR.OUT = sys.argv[1]
R = GR.R
R.GENERATIONS, R.N_SAMPLE, R.N_KEEP = 2, 10_250, 10_000
_tc = R.train_cfg
R.train_cfg = lambda m, s, g, name, df=None: _tc(m, s, g, name, df, epochs=300)
GR.arm("jspread3", 0, int(sys.argv[2]))
print("SMOKE OK")
