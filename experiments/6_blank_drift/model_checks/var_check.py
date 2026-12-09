"""Learned variance of the Shapes VNNs relative to the fixed beta_tilde, on noised training images, CPU.
On the respaced 250-step grid (as at sampling): log(std_learned / sqrt(beta_tilde)) averaged over pixels and images, and frac.
Usage: python var_check.py <model.pt>:<run.json> ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import json, sys
import numpy as np, torch
import noise_sample as ns
torch.set_num_threads(8)
diff = ns.GaussianDiffusion(1000, "cpu")
ts, s = diff.respaced(250)
X = np.load(ns.os.path.join(ns.SH, "data", "train.npz"))["X"][:16]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 127.5 - 1
for arg in sys.argv[1:]:
    pt, js = arg.split(":")
    cfg = {**ns.train.DEFAULTS, **json.load(open(js))["config"]}
    m = ns.train.make_model(cfg); m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    row = []
    with torch.no_grad():
        for i in [2, 10, 25, 60, 125, 200, 245]:
            t = int(ts[i]); torch.manual_seed(i)
            xt, _ = diff.q_sample(x0, torch.full((16,), t))
            out = m(xt, torch.full((16,), t))
            frac = (out[:, 1:] + 1) / 2
            b, bt = s["beta"][i], s["beta_tilde"][i]
            lr = 0.5 * (frac * b.log() + (1 - frac) * bt.log()) - 0.5 * bt.log()
            row.append(f"t{t}: frac {frac.mean():.3f} dlogstd {lr.mean():+.3f}")
    print(pt.split("/")[-1], " | ".join(row), flush=True)
