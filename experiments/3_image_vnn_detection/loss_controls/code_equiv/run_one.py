"""One short CPU run of the `mid` config with a given copy of the shapes_study code (ledger H2, code equivalence).
Usage: python run_one.py <lib dir> <out dir>
The config is that of vnn_mid_s1 (13 November) with a 256-image training file, 1 epoch, 4 samples, 8 sampling steps,
3 post-hoc time steps and K = 2, so that it finishes on the CPU. CPU runs are deterministic, so two code copies that
compute the same thing give bit-identical weights, samples and scores."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, os, sys
import numpy as np
import torch
lib, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
HERE = layout.workdir("loss_audit/code_equiv"); RES = os.path.dirname(os.path.dirname(HERE))
torch.set_num_threads(8)
import train
assert os.path.dirname(os.path.abspath(train.__file__)) == lib, train.__file__
import vnn_unet, posthoc, diffusion, unets
for m in (vnn_unet, posthoc, diffusion, unets):
    assert os.path.dirname(os.path.abspath(m.__file__)) == lib, m.__file__
os.makedirs(out, exist_ok=True)
small = os.path.join(HERE, "train256.npz")
if not os.path.exists(small):
    np.savez(small, X=np.load(f"{RES}/shapes_study/data/train.npz")["X"][:256])
cfg = json.load(open(f"{RES}/shapes_study/runs/mid/vnn_mid_s1.json"))["config"]
cfg.update(data=small, epochs=1, n_samples=4, sample_batch=4, steps=8, posthoc=[700, 850, 3], K=2, save_every=0, name="equiv")
print("lib", lib, "| config", json.dumps(cfg, sort_keys=True), flush=True)
train.run(cfg, out, device="cpu")
