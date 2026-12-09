"""How much does each Shapes model's eps prediction depend on its bottleneck (middle_block)? CPU.
For training images noised to t, replace the middle_block output h by
  noise:  h + r * rms(h) * xi   (r = 1)
  zero:   0
and report rms change of the predicted x0 (clamped), relative to the rms of x0 itself, plus for VNNs the effect of the
activation noise (live vs mean network) and the mean rms(s)/rms(m) of the noisy layers.
Usage: python reliance.py <out.json> <model.pt>:<run.json> ..."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import json, sys
import numpy as np, torch
import noise_sample as ns
torch.set_num_threads(8)
diff = ns.GaussianDiffusion(1000, "cpu")
X = np.load(ns.os.path.join(ns.SH, "data", "train.npz"))["X"][:32]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 127.5 - 1
res = {}
for arg in sys.argv[2:]:
    pt, js = arg.split(":")
    cfg = {**ns.train.DEFAULTS, **json.load(open(js))["config"]}
    m = ns.train.make_model(cfg); m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    net = m.net if cfg["model"] == "vnn" else m
    mode = {"m": None}
    def hook(mod, inp, out):
        if mode["m"] == "noise":
            return out + out.pow(2).mean().sqrt() * torch.randn_like(out)
        if mode["m"] == "zero":
            return torch.zeros_like(out)
    net.middle_block.register_forward_hook(hook)
    name = pt.split("/")[-1].replace(".pt", "")
    r = {}
    with torch.no_grad():
        for t in [100, 400, 700, 900]:
            torch.manual_seed(t)
            tt = torch.full((len(x0),), t)
            xt, _ = diff.q_sample(x0, tt)
            ab = diff.s["alpha_bar"][tt]
            f = lambda: ((xt - ns.u3((1 - ab).sqrt()) * m(xt, tt)[:, :1]) / ns.u3(ab.sqrt())).clamp(-1, 1)
            ns.SCALE["c"] = 0.0; mode["m"] = None; base = f()
            row = {}
            for k in ("noise", "zero"):
                mode["m"] = k; row[k] = float((f() - base).pow(2).mean().sqrt())
            mode["m"] = None
            if cfg["model"] == "vnn":
                ns.SCALE["c"] = 1.0; acts = m.record(True); on = f(); m.record(False)
                row["act_noise"] = float((on - base).pow(2).mean().sqrt())
                row["s_over_m"] = float(np.mean([float(s.pow(2).mean().sqrt() / m_.pow(2).mean().sqrt()) for m_, s in acts]))
            r[t] = row
    res[name] = r
    print(name, " | ".join(f"t{t}: " + " ".join(f"{k} {v:.2e}" for k, v in row.items()) for t, row in r.items()), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
