"""Hal(x) on the samples of a VNN run with the VNN noise handled in three ways, same diffusion noise in all three:
  noisy   one pass with fresh VNN noise per step (the stored recipe, seed + 20000)
  off     the VNN noise switched off (model.set_live(False))
  mean8   the x0 prediction averaged over 8 passes per step (120 network evaluations, as the VNN spread)
The energy-score models depend on their noise, so 'noisy' mixes the VNN noise into the variance over steps.
Usage: python hal_variants.py <out json> <run prefix without extension> [...]   (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes", "experiments/8_kpass_training/shapes")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/energy")
import train  # noqa: E402
import train_k as tk  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

DEV = "cuda:0"
u3 = lambda a: a.float().view(-1, 1, 1, 1)


@torch.no_grad()
def hal(model, diff, X, lo, hi, n_t, seed, passes, batch=100):
    g = torch.Generator(device=DEV).manual_seed(seed)
    ts = np.arange(lo, hi, (hi - lo) // n_t)
    out = []
    for i in range(0, len(X), batch):
        x0 = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=DEV)[:, None] / 255.0 * 2 - 1
        preds = []
        for t in ts:
            tt = torch.full((len(x0),), int(t), device=DEV, dtype=torch.long)
            ab = diff.s["alpha_bar"][tt]
            xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g, device=DEV)
            f = lambda: ((xt - u3((1 - ab).sqrt()) * model(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
            preds.append(torch.stack([f() for _ in range(passes)]).mean(0))
        out.append(torch.stack(preds).var(0, unbiased=False).flatten(1).mean(1).cpu().numpy())
    return np.concatenate(out)


out_path = sys.argv[1]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
diff = GaussianDiffusion(1000, DEV)
for pre in sys.argv[2:]:
    name = os.path.basename(pre)
    if name in res:
        continue
    cfg = {**train.DEFAULTS, **json.load(open(pre + ".json"))["config"]}
    S = np.load(pre + "_samples.npz")
    X, lab, stored = S["X"], S["lab_hall"].astype(bool), S["hal"]
    if os.environ.get("HV_N"):      # smoke test on the first samples only
        X, lab, stored = (a[:int(os.environ["HV_N"])] for a in (X, lab, stored))
    model = tk.share_dropout(train.make_model(cfg)).to(DEV)
    model.load_state_dict(torch.load(pre + ".pt", map_location=DEV))
    model.eval()
    lo, hi, n_t = cfg["posthoc"]
    seed = cfg["seed"] + 20_000
    r = {"stored": pm.report(stored, lab)}
    torch.manual_seed(0)
    a = hal(model, diff, X, lo, hi, n_t, seed, 1)
    r["noisy"] = pm.report(a, lab); r["noisy"]["corr_with_stored"] = float(np.corrcoef(a, stored)[0, 1])
    model.set_live(False)
    r["off"] = pm.report(hal(model, diff, X, lo, hi, n_t, seed, 1), lab)
    model.set_live(True)
    torch.manual_seed(1)
    r["mean8"] = pm.report(hal(model, diff, X, lo, hi, n_t, seed, 8), lab)
    res[name] = r
    json.dump(res, open(out_path, "w"), indent=1)
    print(name, "n_hall", int(lab.sum()), {k: "%.3f (keep95 %.1f)" % (v["auroc"], v["keep95"]["removed"]) for k, v in r.items()},
          "corr noisy/stored %.3f" % r["noisy"]["corr_with_stored"], flush=True)
