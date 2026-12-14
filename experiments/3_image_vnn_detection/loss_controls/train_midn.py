"""vnn_midn_s<seed>: the bottleneck VNN of ledger C2 (config of vnn_mid_s<seed>) trained again on 11 December 2026.

Why: an exact replicate of vnn_mid_s1 on the 1080 Ti server gave a spread AUROC of 0.841 against 0.905 for the original of
13 November, and every nominally similar run since 10 December (vnn_disc, vnn_c64, the replicate) is below every
vnn_mid run of November. These runs give (a) the spread of the AUROC between nominally equal runs, (b) a partner
for vnn_disc_s<seed> on the same GPU model, seed and code (seeds 0, 2, 3, 4 of vnn_disc ran on the A40 server), and (c) a
one-pass baseline from the same server and week for the K-mean runs (overnight/ktrain/kmean).

The config is train_ctrl's vnn_disc config with the name replaced and train.vb_term untouched, as train_mid.py.
The family name differs from vnn_mid so that nothing can mistake these for the runs of November.

Usage: python train_midn.py vnn_midn_s<seed> [out_dir]      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys

HERE = layout.workdir("loss_audit")
import train_ctrl  # noqa: E402  (puts shapes_study on the path)

if __name__ == "__main__":
    name = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "runs")
    fam, seed = name.rsplit("_s", 1)
    assert fam == "vnn_midn", name
    import train  # noqa: E402
    cfg = train_ctrl.config(f"vnn_disc_s{seed}")
    cfg["name"] = name
    if out == "dry":
        import json
        print(json.dumps(cfg, sort_keys=True))
        sys.exit(0)
    js = os.path.join(out, name + ".json")
    if os.path.exists(js):
        print("exists, skipping:", js)
        sys.exit(0)
    print("t = 0 term: continuous Gaussian density, float32 coefficients (shapes_study.diffusion.vb_term)", flush=True)
    train.run(cfg, out)
