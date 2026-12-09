from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch
from exp_e3b_extend import long, more_seeds
which, gpus = sys.argv[1], [int(g) for g in sys.argv[2].split(",")]
if which == "long":
    launch(long, "results/e3_long", gpus, slots=1)
else:
    launch(more_seeds, "results/e3_params", gpus, slots=2)
