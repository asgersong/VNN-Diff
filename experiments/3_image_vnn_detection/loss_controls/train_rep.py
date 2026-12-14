"""Exact replicate of an existing SIMPLE SHAPES run with the current code: the config is read from the run's json,
only the name changes (<name>_rep). Same seed, so on the same GPU model the initialisation, the data order and all
noise draws start out the same. Tells how far two runs of one config drift apart (ledger H2).

Usage: python train_rep.py <path prefix of the original run, without .json> <out_dir>   (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

HERE = layout.workdir("loss_audit")
import train  # noqa: E402

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(src + ".json"))["config"]
    cfg["name"] = cfg["name"] + "_rep"
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js):
        print("exists, skipping:", js)
        sys.exit(0)
    print("replicate of", src, "as", cfg["name"], flush=True)
    train.run(cfg, out)
