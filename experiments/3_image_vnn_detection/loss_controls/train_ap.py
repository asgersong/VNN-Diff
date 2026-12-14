"""vnn_midap_s<seed>: the bottleneck VNN of ledger C2 (config of vnn_mid_s<seed>) with attn_prior = True, one pass.

Why: experiments/8_kpass_training/shapes/train_k.py runs the attention blocks without the authors' gradient checkpoint (it needs two
backward passes), so in every K-pass run (kmean8, kpp8, klik8) the prior KL also acts on the noise scales inside
attention. That is the attn_prior option of train.py (ledger C8), which the one-pass runs vnn_mid and vnn_midn
leave off. These runs are the one-pass baseline with the same treatment of the prior, from the same server and week
as the K-pass runs. One run of this kind exists from 3 December (overnight/seeds5/runs/vnn_mid_ap_s0).

The config is train_ctrl's vnn_disc config with the name replaced, attn_prior switched on and train.vb_term
untouched, as train_midn.py.

Usage: python train_ap.py vnn_midap_s<seed> [out_dir | dry]      (GPU via CUDA_VISIBLE_DEVICES)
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
    assert fam == "vnn_midap", name
    import train  # noqa: E402
    cfg = train_ctrl.config(f"vnn_disc_s{seed}")
    cfg["name"] = name
    cfg["attn_prior"] = True
    if out == "dry":
        import json
        print(json.dumps(cfg, sort_keys=True))
        sys.exit(0)
    js = os.path.join(out, name + ".json")
    if os.path.exists(js):
        print("exists, skipping:", js)
        sys.exit(0)
    print("one pass, attn_prior = True, t = 0 term: continuous Gaussian density, float32 coefficients", flush=True)
    train.run(cfg, out)
