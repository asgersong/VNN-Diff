"""Shapes recursion with the bottleneck VNN trained with the discretised last-step term of Improved DDPM (the
`vnn_disc` control of train_ctrl.py), filtered on its own spread. It is the arm `mid_spread` of ledger D2 with the
reference last-step term (ledger H2).

experiments/6_blank_drift/selection/rec_select.py is run unchanged, with train.vb_term replaced by
train_ctrl.vb_term_disc, as train_ctrl.py does for the *_disc runs. Settings as the original arms (micro_batch 32,
sample_batch 200, posthoc_batch 100), plain lowest-spread selection, 5,000 of 5,500 kept, 5 generations.

Generation 1 is the control run loss_audit/runs/vnn_disc_s<seed>. Its samples are read from g0/ (written by
make_g0.py): for the runs scored on the A40 server with TF32 on, the spread there is the rescoring with TF32 off (ledger H3).
TF32 is switched off here as well, so the script is safe on the A40s.

Usage: python rec_disc.py <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/6_blank_drift/selection", "vnndiff/shapes", "experiments/3_image_vnn_detection/loss_controls")
import os
import sys

import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("loss_audit/rec_disc")
RES = os.path.abspath(os.path.join(HERE, "..", ".."))
SEL = os.path.join(RES, "overnight", "blank_mitigation", "selection")
import rec_select  # noqa: E402  (puts shapes_study on the path and imports train)
import train  # noqa: E402
import train_ctrl  # noqa: E402
from configs import MID  # noqa: E402  (selection/configs.py)

SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100, posthoc_batch=100)
if __name__ == "__main__":
    arg, out = sys.argv[1], sys.argv[2]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    name = f"disc_spread_s{seed}" + ("_smoke" if smoke else "")
    cfg = {**MID, "micro_batch": 32, "sample_batch": 200, "posthoc_batch": 100, "name": name, "seed": seed,
           "filter": "base", "base": "spread", "g0": os.path.join(HERE, "g0", f"vnn_disc_s{seed}"), **(SMOKE if smoke else {})}
    train.vb_term = train_ctrl.vb_term_disc
    assert rec_select.train.vb_term is train_ctrl.vb_term_disc
    print(f"[{name}] t = 0 term: discretised Gaussian likelihood (Improved DDPM). cudnn.allow_tf32 =",
          torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec_select.run(cfg, out)
