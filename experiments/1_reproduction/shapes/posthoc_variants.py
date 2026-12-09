"""Post-hoc Hal(x) variants on the existing det samples (runs/p3/det_s*_samples.npz).

All variants forward-noise the final image x (uint8 -> [-1,1]) to x_t = sqrt(ab) x + sqrt(1-ab) eps and predict
x0 = clamp((x_t - sqrt(1-ab) eps_theta)/sqrt(ab)), then take the per-pixel population variance over t and the
pixel mean, as the authors' filter_by_variance_x0 (README flags 700, 850, 15 -> t = 700, 710, ..., 840).
Variants:
  raw_m{k}     raw weights, fresh noise per t, k-th independent draw (k = 0..M-1); raw_avg{M} = mean of the M Hal values
  raw_shared   raw weights, one eps shared by all 15 t
  raw_noclamp  raw weights, draw 0, unclamped x0
  ema          EMA weights (det_s*_ema.pt), fresh noise per t
  raw_dense    raw weights, t = 700, 702, ..., 848 (75 steps), fresh noise per t (only with 'dense')
Usage: RUN_DIR=<dir with det_s*.pt, _ema.pt, _samples.npz> python posthoc_variants.py <seed> [n_max|all] [M] [dense]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, time, json
import numpy as np
import torch
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
import unets
from diffusion import GaussianDiffusion, u3


class Welford:
    def __init__(self): self.n, self.mean, self.m2 = 0, None, None
    def add(self, x):
        self.n += 1
        if self.mean is None:
            self.mean, self.m2 = x.clone(), torch.zeros_like(x); return
        d = x - self.mean; self.mean += d / self.n; self.m2 += d * (x - self.mean)
    def var(self): return self.m2 / self.n


@torch.no_grad()
def run(seed, n_max=None, M=4, batch=50, dev="cuda:0", dense=False):
    run_dir = os.environ.get("RUN_DIR", os.path.join(R, "shapes_study", "runs", "p3"))
    S = np.load(os.path.join(run_dir, f"det_s{seed}_samples.npz"))
    X = S["X"][:n_max]
    diff = GaussianDiffusion(1000, dev)
    models = {}
    for k, f in (("raw", f"det_s{seed}.pt"), ("ema", f"det_s{seed}_ema.pt")):
        m = unets.UNet(image_size=64, in_channels=1, out_channels=1).to(dev)
        m.load_state_dict(torch.load(os.path.join(run_dir, f), map_location=dev)); m.eval(); models[k] = m
    g = torch.Generator(device=dev).manual_seed(1000 + seed)
    ts15 = np.arange(700, 850, 10); tsd = np.arange(700, 850, 2)
    out = {}
    t0 = time.time()
    def x0hat(model, x, t, eps, both=False):
        tt = torch.full((len(x),), int(t), device=dev, dtype=torch.long)
        ab = diff.s["alpha_bar"][tt]
        xt = u3(ab.sqrt()) * x + u3((1 - ab).sqrt()) * eps
        p = (xt - u3((1 - ab).sqrt()) * model(xt, tt)) / u3(ab.sqrt())
        return (p.clamp(-1, 1), p) if both else p.clamp(-1, 1)
    for i in range(0, len(X), batch):
        x = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=dev)[:, None] / 255.0 * 2 - 1
        rn = lambda: torch.randn(x.shape, generator=g, device=dev)
        W = {f"raw_m{k}": Welford() for k in range(M)}
        W.update(raw_shared=Welford(), raw_noclamp=Welford(), ema=Welford())
        if dense:
            W["raw_dense"] = Welford()
        e_sh = rn()
        for t in ts15:
            for k in range(M):
                c, u = x0hat(models["raw"], x, t, rn(), both=True)
                W[f"raw_m{k}"].add(c)
                if k == 0:
                    W["raw_noclamp"].add(u)
            W["raw_shared"].add(x0hat(models["raw"], x, t, e_sh))
            W["ema"].add(x0hat(models["ema"], x, t, rn()))
        for t in (tsd if dense else []):
            W["raw_dense"].add(x0hat(models["raw"], x, t, rn()))
        for k, w in W.items():
            out.setdefault(k, []).append(w.var().flatten(1).mean(1).cpu().numpy())
        if i == 0 or (i // batch) % 10 == 0:
            print(f"seed {seed}: {i + len(x)}/{len(X)} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB)", flush=True)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out[f"raw_avg{M}"] = np.mean([out[f"raw_m{k}"] for k in range(M)], 0)
    np.savez(os.path.join(HERE, f"variants_s{seed}" + ("" if n_max is None else f"_n{n_max}") + ".npz"), **out)
    print("done", time.time() - t0)


if __name__ == "__main__":
    seed = int(sys.argv[1]); n_max = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    run(seed, n_max, M, dense=len(sys.argv) > 4 and sys.argv[4] == "dense")
