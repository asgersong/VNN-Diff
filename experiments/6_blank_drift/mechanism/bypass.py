"""How much does each model's output depend on the bottleneck (middle_block)? CPU test.
Noise real training images at t, predict x0 with the model (VNN noise off), then again with the middle_block output
swapped between images of the batch (each image gets another image's bottleneck features). Report the rms change of
the predicted x0 (in [-1, 1] units) and the share of images whose pixel-counter shape count changes."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, os, sys
import numpy as np, torch
R = layout.RESULTS
import train, labels  # noqa
from diffusion import GaussianDiffusion, to_uint8, u3  # noqa
torch.set_num_threads(16)
MODELS = [f"{R}/shapes_study/runs/p3/det_s{s}" for s in range(3)] + [f"{R}/overnight/seeds5/runs/det_s{s}" for s in (3, 4)] + \
         [f"{R}/shapes_study/runs/mid/vnn_mid_s{s}" for s in range(3)] + [f"{R}/overnight/seeds5/runs/vnn_mid_s{s}" for s in (3, 4)] + \
         [f"{R}/overnight/seeds5/runs/vnn_mid_ap_s0", f"{R}/overnight/seeds5/runs/fix_mid_s3", f"{R}/overnight/seeds5/runs/fix_mid_s4",
          f"{R}/shapes_study/runs/recursive_mid/mid_spread_s0_g4", f"{R}/shapes_study/runs/recursive_mid/mid_spread_s4_g3",
          f"{R}/shapes_study/runs/recursive_mid/det_hal_s4_g4"]
X = np.load(f"{R}/shapes_study/data/train.npz")["X"][:64]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 255 * 2 - 1
diff = GaussianDiffusion(1000, "cpu")
out = json.load(open("bypass.json")) if os.path.exists("bypass.json") else {}
perm = torch.roll(torch.arange(len(x0)), 1)
for mp in MODELS:
    name = os.path.basename(mp)
    if name in out: continue
    js = mp + ".json"
    cfg = {**train.DEFAULTS, **json.load(open(js))["config"]}
    model = train.make_model(cfg); model.load_state_dict(torch.load(mp + ".pt", map_location="cpu")); model.eval()
    if hasattr(model, "set_live"): model.set_live(False)
    net = model.net if hasattr(model, "net") else model
    swap = {"on": False}
    def hook(mod, inp, o):
        return o[perm] if swap["on"] else o
    hd = net.middle_block.register_forward_hook(hook)
    res = {}
    torch.manual_seed(0)
    for t in (200, 500, 800):
        tt = torch.full((len(x0),), t, dtype=torch.long)
        xt, eps = diff.q_sample(x0, tt)
        ab = diff.s["alpha_bar"][tt] if hasattr(diff, "s") else None
        with torch.no_grad():
            swap["on"] = False; e0 = model(xt, tt)[:, :1]
            swap["on"] = True; e1 = model(xt, tt)[:, :1]
        a = u3(ab)
        p0 = ((xt - (1 - a).sqrt() * e0) / a.sqrt()).clamp(-1, 1); p1 = ((xt - (1 - a).sqrt() * e1) / a.sqrt()).clamp(-1, 1)
        n0 = labels.label(to_uint8(p0))["px"].sum(1); n1 = labels.label(to_uint8(p1))["px"].sum(1)
        res[t] = dict(rms=float((p1 - p0).pow(2).mean().sqrt()), count_change=float((n0 != n1).mean()),
                      err=float((p0 - x0).pow(2).mean().sqrt()))
    hd.remove()
    out[name] = res
    print(name, {t: {k: round(v, 4) for k, v in r.items()} for t, r in res.items()}, flush=True)
    json.dump(out, open("bypass.json", "w"), indent=1)
