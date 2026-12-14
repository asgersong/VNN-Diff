"""Is float32 enough for the VNN spread score? Follow-up to tf32_check.py (ledger H3).

The spread of a one-pass bottleneck VNN is about 4e-6 in x0 space, some 30 float32 steps at magnitude 1. This script
recomputes the post hoc scores of stored samples (vnndiff/shapes/posthoc.py) four times:
  f32_a   float32, VNN-noise seed 0, through posthoc.score (the production code)
  f32_b   float32, VNN-noise seed 0, through the dtype-aware copy below (must reproduce f32_a)
  f32_c   float32, VNN-noise seed 1 (how much do two independent sets of K passes agree?)
  f64     float64, VNN-noise seed 0. All noise is drawn in float32 and cast, so f64 sees the same draws as f32_b.
It also reports the rms difference between the float32 and the float64 x0 prediction of one pass (the rounding error
of float32 in x0 space), to be compared with the spread.

For float64 the float32 casts inside the UNet are removed at run time (GroupNorm32, softmax, timestep embedding, the
dtype attribute of the UNet). Nothing in shapes_study is edited.

Usage: python fp64_check.py <run prefix without extension> <n samples> <out json> [npz with a reference `spread` array]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = layout.workdir("loss_audit")
import train  # noqa: E402
import posthoc  # noqa: E402
import unets  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion, u3  # noqa: E402

DEV = "cuda:0"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def score_dt(model, diff, X, lo, hi, n_t, K, seed, dtype, batch=100):
    """posthoc.score with a dtype argument. Returns spread, hal and the first x0 prediction of the first batch."""
    model.eval()
    g = torch.Generator(device=DEV).manual_seed(seed)
    ts = np.arange(lo, hi, (hi - lo) // n_t)
    hal, spread, first = [], [], None
    for i in range(0, len(X), batch):
        x0 = (torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=DEV)[:, None] / 255.0 * 2 - 1).to(dtype)
        preds, sp = [], torch.zeros_like(x0)
        for t in ts:
            tt = torch.full((len(x0),), int(t), device=DEV, dtype=torch.long)
            ab = diff.s["alpha_bar"][tt].to(dtype)
            noise = torch.randn(x0.shape, generator=g, device=DEV, dtype=torch.float32).to(dtype)
            xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * noise
            f = lambda: ((xt - u3((1 - ab).sqrt()) * model(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
            preds.append(f())
            if first is None:
                first = preds[0].double().cpu().numpy()
            sp += torch.stack([f() for _ in range(K)]).std(0)
        v = torch.stack(preds).var(0, unbiased=False)
        hal.append(v.flatten(1).mean(1).double().cpu().numpy())
        spread.append((sp / len(ts)).flatten(1).mean(1).double().cpu().numpy())
    return np.concatenate(spread), np.concatenate(hal), first


def make_double(model):
    """Turn the model into a float64 model and remove the float32 casts of the UNet code. Not reversible."""
    model.double()
    for m in model.modules():
        if isinstance(getattr(m, "dtype", None), torch.dtype):
            m.dtype = torch.float64
    unets.GroupNorm32.forward = torch.nn.GroupNorm.forward
    torch.Tensor.float = lambda self, *a, **k: self.double()          # softmax(weight.float()), timesteps.float()
    orig = torch.randn_like
    torch.randn_like = lambda m, **k: orig(m, dtype=torch.float32).to(m.dtype)   # same draws as the float32 run


pre, n, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
name = os.path.basename(pre)
cfg = {**train.DEFAULTS, **json.load(open(pre + ".json"))["config"]}
S = np.load(pre + "_samples.npz")
X, lab, stored = S["X"][:n], S["lab_hall"].astype(bool)[:n], S["spread"][:n].astype(np.float64)
model = train.make_model(cfg).to(DEV)
model.load_state_dict(torch.load(pre + ".pt", map_location=DEV))
model.eval()
diff = GaussianDiffusion(1000, DEV)
lo, hi, n_t = cfg["posthoc"]
K, seed = cfg["K"], cfg["seed"] + 20_000
print(name, torch.cuda.get_device_name(0), "n", len(X), "n_hall", int(lab.sum()), "K", K, flush=True)
R, t0 = {}, time.time()
torch.manual_seed(0)
r = posthoc.score(model, diff, X, lo, hi, n_t, K=K, seed=seed, device=DEV)
R["f32_a"] = (r["spread"].astype(np.float64), r["hal"].astype(np.float64), None)
print("  f32_a done %.0f s" % (time.time() - t0), flush=True)
torch.manual_seed(0)
R["f32_b"] = score_dt(model, diff, X, lo, hi, n_t, K, seed, torch.float32)
torch.manual_seed(1)
R["f32_c"] = score_dt(model, diff, X, lo, hi, n_t, K, seed, torch.float32)
t0 = time.time()
make_double(model)
torch.manual_seed(0)
R["f64"] = score_dt(model, diff, X, lo, hi, n_t, K, seed, torch.float64)
print("  f64 done %.0f s" % (time.time() - t0), flush=True)

corr = lambda a, b: (float(np.corrcoef(a, b)[0, 1]), float(spearmanr(a, b)[0]))
out = dict(gpu=torch.cuda.get_device_name(0), n=int(len(X)), n_hall=int(lab.sum()), runs={}, pairs={})
for k, (sp, hal, _) in R.items():
    out["runs"][k] = dict(spread_in=float(sp[~lab].mean()), spread_hall=float(sp[lab].mean()) if lab.any() else None,
                          spread_auroc=pm.report(sp, lab)["auroc"] if lab.any() else None, hal_mean=float(hal.mean()),
                          hal_auroc=pm.report(hal, lab)["auroc"] if lab.any() else None)
    o = out["runs"][k]
    print("  %-6s spread mean in %.4e hall %s AUROC %s | hal mean %.4e AUROC %s" % (
        k, o["spread_in"], "%.4e" % o["spread_hall"] if lab.any() else "-", "%.3f" % o["spread_auroc"] if lab.any() else "-",
        o["hal_mean"], "%.3f" % o["hal_auroc"] if lab.any() else "-"), flush=True)
ref = {"stored": stored}
if len(sys.argv) > 4:
    ref["reference"] = np.load(sys.argv[4])["spread"][:n].astype(np.float64)
P = [("f32_a", "f32_b"), ("f32_b", "f64"), ("f32_b", "f32_c")] + [(k, "f32_a") for k in ref] + [(k, "f64") for k in ref]
allsp = {**{k: v[0] for k, v in R.items()}, **ref}
for a, b in P:
    pr, sr = corr(allsp[a], allsp[b])
    ratio = float(np.mean(allsp[a] / allsp[b]))
    out["pairs"][f"{a}|{b}"] = dict(pearson=pr, spearman=sr, mean_ratio=ratio, max_rel_diff=float(np.max(np.abs(allsp[a] / allsp[b] - 1))))
    print("  spread %-9s vs %-6s Pearson %.4f Spearman %.4f mean ratio %.4f max rel diff %.3g" % (
        a, b, pr, sr, ratio, out["pairs"][f"{a}|{b}"]["max_rel_diff"]), flush=True)
d = R["f32_b"][2] - R["f64"][2]
out["x0_pred_rms_diff_f32_f64"] = float(np.sqrt((d ** 2).mean()))
out["hal_pearson_f32_f64"] = corr(R["f32_b"][1], R["f64"][1])[0]
print("  x0 prediction of one pass, float32 against float64: rms difference %.3e, max %.3e | hal Pearson %.6f" % (
    out["x0_pred_rms_diff_f32_f64"], float(np.abs(d).max()), out["hal_pearson_f32_f64"]), flush=True)
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
res[name] = out
json.dump(res, open(out_path, "w"), indent=1)
np.savez_compressed(out_path.replace(".json", f"_{name}.npz"), **{k: v[0] for k, v in R.items()}, lab=lab)
