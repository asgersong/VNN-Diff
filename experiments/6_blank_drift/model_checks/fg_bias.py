"""Foreground bias of each Shapes model at high noise, CPU, bottleneck noise off: mean of the predicted x0 (in [-1, 1])
on noised training images at t = 999, 900, 800, 700, against the true mean of the clean images. A model whose
high-t prediction is darker than the data starts fewer shapes. Usage: python fg_bias.py <model.pt>:<run.json>[:<samples.npz>] ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import json, sys
import numpy as np, torch
import noise_sample as ns
torch.set_num_threads(8); ns.SCALE["c"] = 0.0
diff = ns.GaussianDiffusion(1000, "cpu")
X = np.load(ns.os.path.join(ns.SH, "data", "train.npz"))["X"][:64]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 127.5 - 1
TS = [999, 900, 800, 700]
print("data mean x0", f"{x0.mean():.4f}")
for arg in sys.argv[1:]:
    parts = arg.split(":"); pt, js = parts[:2]
    cfg = {**ns.train.DEFAULTS, **json.load(open(js))["config"]}
    m = ns.train.make_model(cfg); m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    row = []
    with torch.no_grad():
        for t in TS:
            torch.manual_seed(t); tt = torch.full((64,), t); xt, _ = diff.q_sample(x0, tt); ab = diff.s["alpha_bar"][tt]
            p = ((xt - ns.u3((1 - ab).sqrt()) * m(xt, tt)[:, :1]) / ns.u3(ab.sqrt())).clamp(-1, 1)
            row.append(f"t{t}:{p.mean():+.4f}")
    extra = ""
    if len(parts) > 2:
        S = np.load(parts[2]); n = S["lab_px"].sum(1)
        extra = f" | samples: mean shapes {n.mean():.3f} blank {100 * S['lab_blank'].mean():.1f}%"
    print(pt.split("/")[-1].replace(".pt", ""), " ".join(row) + extra, flush=True)
