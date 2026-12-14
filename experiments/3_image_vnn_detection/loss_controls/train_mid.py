"""vnn_mid_s<seed> with the current code, for seeds beyond the five of ledger C2.

The config is train_ctrl's (identical to overnight/seeds5 and shapes_study/runs/mid apart from the name, checked
against vnn_mid_s1 and vnn_mid_s3): bottleneck VNN, hybrid loss with our continuous last-step term and the float32
coefficients of shapes_study.diffusion.vb_term. Used with train_c64.py on the same seed and GPU to see how much the
spread AUROC differs between nominally equal runs (ledger H2).

Usage: python train_mid.py vnn_mid_s<seed> [out_dir]      (GPU via CUDA_VISIBLE_DEVICES)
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
    assert fam == "vnn_mid", name
    import train  # noqa: E402
    cfg = train_ctrl.config(f"vnn_disc_s{seed}")
    cfg["name"] = name
    js = os.path.join(out, name + ".json")
    if os.path.exists(js):
        print("exists, skipping:", js)
        sys.exit(0)
    print("t = 0 term: continuous Gaussian density, float32 coefficients (shapes_study.diffusion.vb_term)", flush=True)
    train.run(cfg, out)
