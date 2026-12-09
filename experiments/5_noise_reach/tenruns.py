"""The supervisor's "run the VNN 10 times per seed and average", cheapest version (8 December).

One generation-1 bottleneck VNN (default vnn_mid_s1). Part A: R runs of n images with the SAME starting noise xT and the
SAME per-step sampler noise, so the runs differ only through the VNN's activation noise (global torch seed = run index).
Part B (reference): a few runs with fresh xT and sampler noise, i.e. ordinary sampling variation, which the det model
has too. Per run: hallucination % (our label), blank %, authors' logged ratio, shape counts, TV to training. Across
part-A runs: share of images bit-identical to run 0, mean |pixel difference| to run 0 (grey levels 0-255), share of
images whose label differs from run 0. Labels only (no post-hoc spread scoring), to keep it cheap.

Sampler and metrics come from blank_mitigation/model_side/noise_sample.py (imported, unchanged; its VNN noise scale is
left at 1, the normal model).
Usage: python tenruns.py <model.pt> <model.json> <out.json> [--n 500] [--runs 10] [--ref 3]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/tenruns")
import noise_sample as ns  # noqa: E402  (also puts shapes_study on the path)
import labels  # noqa: E402
import train  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8  # noqa: E402


def run_once(model, diff, cfg, n, batch, noise_seed, vnn_seed, device):
    torch.manual_seed(vnn_seed)  # VNN activation noise (torch.randn_like uses the global generator)
    gx = torch.Generator(device=device).manual_seed(noise_seed + 10_000)
    gz = torch.Generator(device=device).manual_seed(noise_seed + 30_000)
    xs = []
    for i in range(0, n, batch):
        xT = torch.randn(min(batch, n - i), 1, 64, 64, generator=gx, device=device)
        xs.append(to_uint8(ns.sample(model, diff, xT, gz, cfg["steps"])))
    return np.concatenate(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt"); ap.add_argument("js"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--ref", type=int, default=3); ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    cfg = {**train.DEFAULTS, **json.load(open(a.js))["config"]}
    model = train.make_model(cfg).to(a.device)
    model.load_state_dict(torch.load(a.pt, map_location=a.device))
    diff = GaussianDiffusion(1000, a.device)
    res = {"model": a.pt, "n": a.n, "fixed_noise_runs": [], "fresh_noise_runs": []}
    X0 = lab0 = None
    for r in range(a.runs):
        t0 = time.time()
        X = run_once(model, diff, cfg, a.n, a.batch, noise_seed=0, vnn_seed=r, device=a.device)
        lab = labels.label(X)
        m = ns.metrics(X, lab)
        if X0 is None:
            X0, lab0 = X, lab
        d = np.abs(X.astype(np.int16) - X0.astype(np.int16))
        m.update(identical_to_run0=100 * float((d.reshape(len(X), -1).max(1) == 0).mean()),
                 mean_abs_pixel_diff=float(d.mean()),
                 label_changed_vs_run0=100 * float((lab["hall"] != lab0["hall"]).mean()),
                 blank_changed_vs_run0=100 * float((lab["blank"] != lab0["blank"]).mean()), seconds=time.time() - t0)
        res["fixed_noise_runs"].append(m)
        print(ns.fmt(f"VNN-noise run {r}", m) + f" | identical {m['identical_to_run0']:.1f}% "
              f"|dpix| {m['mean_abs_pixel_diff']:.4f} label changed {m['label_changed_vs_run0']:.1f}% "
              f"({m['seconds']:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    for r in range(a.ref):
        X = run_once(model, diff, cfg, a.n, a.batch, noise_seed=1 + r, vnn_seed=100 + r, device=a.device)
        m = ns.metrics(X)
        res["fresh_noise_runs"].append(m)
        print(ns.fmt(f"fresh-noise run {r}", m), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    for k in ("fixed_noise_runs", "fresh_noise_runs"):
        R = res[k]
        if R:
            res[k + "_summary"] = {q: {"mean": float(np.mean([x[q] for x in R])), "sd": float(np.std([x[q] for x in R], ddof=1)) if len(R) > 1 else 0.0}
                                   for q in ("hall", "blank", "paper_ratio", "tv")}
            print(k, json.dumps(res[k + "_summary"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
