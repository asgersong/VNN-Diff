"""Raw vs EMA weights of Shapes models: rms difference of the clamped x0 prediction on noised training images, CPU,
with the bottleneck noise off. For scale, also raw model A vs raw model B for the first pair given.
Usage: python ema_diff.py <model.pt>:<run.json> ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import json, sys
import numpy as np, torch
import noise_sample as ns
torch.set_num_threads(8); ns.SCALE["c"] = 0.0
diff = ns.GaussianDiffusion(1000, "cpu")
X = np.load(ns.os.path.join(ns.SH, "data", "train.npz"))["X"][:16]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 127.5 - 1
TS = [100, 300, 500, 700, 900]
def preds(pt, js):
    cfg = {**ns.train.DEFAULTS, **json.load(open(js))["config"]}
    m = ns.train.make_model(cfg); m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    out = []
    with torch.no_grad():
        for t in TS:
            torch.manual_seed(t); tt = torch.full((16,), t); xt, _ = diff.q_sample(x0, tt); ab = diff.s["alpha_bar"][tt]
            out.append(((xt - ns.u3((1 - ab).sqrt()) * m(xt, tt)[:, :1]) / ns.u3(ab.sqrt())).clamp(-1, 1))
    return out
P = {}
for arg in sys.argv[1:]:
    pt, js = arg.split(":")
    a, b = preds(pt, js), preds(pt.replace(".pt", "_ema.pt"), js)
    P[pt] = a
    print(pt.split("/")[-1], "raw-ema", " ".join(f"t{t}:{(u - v).pow(2).mean().sqrt():.3f}" for t, u, v in zip(TS, a, b)), flush=True)
k = list(P)
if len(k) > 1:
    print("model A vs B raw", " ".join(f"t{t}:{(u - v).pow(2).mean().sqrt():.3f}" for t, u, v in zip(TS, P[k[0]], P[k[1]])))
