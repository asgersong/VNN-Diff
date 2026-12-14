"""Generation-1 inputs for rec_disc.py: g0/vnn_disc_s<seed>.json and _samples.npz from loss_audit/runs.
For a run that was scored on the A40 server (TF32 on, ledger H3) the `spread` array is replaced by the rescoring with TF32 off
(tf32/full_s<seed>_vnn_disc_s<seed>_tf32_off.npz). The `spread_map` of such a run is left as stored and must not be
used (the plain lowest-spread rule does not use it). Usage: python make_g0.py <seed> [<seed> ...]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import shutil
import sys

import numpy as np

HERE = layout.workdir("loss_audit/rec_disc")
LA = os.path.dirname(HERE)
os.makedirs(f"{HERE}/g0", exist_ok=True)
for s in sys.argv[1:]:
    name = f"vnn_disc_s{s}"
    d = json.load(open(f"{LA}/runs/{name}.json"))
    S = dict(np.load(f"{LA}/runs/{name}_samples.npz"))
    on_dtl = "asgerp" in d["config"]["data"]
    src = "stored (scored without TF32)"
    if on_dtl:
        r = np.load(f"{LA}/tf32/full_s{s}_{name}_tf32_off.npz")
        assert len(r["spread"]) == len(S["spread"]) and np.corrcoef(r["hal"], S["hal"])[0, 1] > 0.9999
        S["spread"] = r["spread"].astype(S["spread"].dtype)
        src = "rescored with TF32 off"
    y = S["lab_hall"].astype(bool)
    np.savez_compressed(f"{HERE}/g0/{name}_samples.npz", **S)
    shutil.copy(f"{LA}/runs/{name}.json", f"{HERE}/g0/{name}.json")
    print(name, src, "| mean in-support spread %.2e" % S["spread"][~y].astype(float).mean(), "| n", len(y), "hall", int(y.sum()))
