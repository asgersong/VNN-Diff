"""Paper Sec. 4.2 / Fig. 4 check: the learned x0-hat(x_t, t) and score of the deterministic 1D model
versus the Bayes-optimal (oracle) ones for the 3-mode mixture, at a few small t. Also reports the
slope of x0-hat at the midpoints 1.5 and 2.5 (oracle: a near-vertical step) and the width of the
learned transition. CPU only.
Usage: python stepfn.py <model.pt> <run json> <out.png> <out.json>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import core  # noqa: E402

TS = (0, 5, 20, 50, 100)


@torch.no_grad()
def main():
    pt, cfg_path, png, js = sys.argv[1:5]
    cfg = json.load(open(cfg_path))["config"]
    model = core.make_model(cfg)
    model.load_state_dict(torch.load(pt, map_location="cpu"))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    orc = core.Oracle(modes, sigma, S, "cpu")
    xs = torch.linspace(0.6, 3.4, 2801)[:, None]
    fig, axes = plt.subplots(2, len(TS), figsize=(3.0 * len(TS), 5.6), sharex=True)
    out = {}
    for j, ti in enumerate(TS):
        t = torch.full((len(xs),), ti, dtype=torch.long)
        sab, s1 = S.ex("sqrt_ab", t), S.ex("sqrt_1mab", t)
        xt = xs * sab  # x_t grid aligned with x0 = xs
        eps = model(xt, t)
        x0_nn = ((xt - s1 * eps) / sab)[:, 0].numpy()
        x0_or = orc.x0(xt, t)[:, 0].numpy()
        score_nn = (-eps / s1)[:, 0].numpy()
        eps_or = (xt - sab * orc.x0(xt, t)) / s1
        score_or = (-eps_or / s1)[:, 0].numpy()
        g = xs[:, 0].numpy()
        rec = {}
        for mid in (1.5, 2.5):
            i = np.argmin(np.abs(g - mid))
            dg = g[i + 5] - g[i - 5]
            near = np.abs(g - mid) < 0.1

            def maxslope(y):
                return float(np.max(np.gradient(y, g)[near]))
            rec[str(mid)] = dict(slope_nn=float((x0_nn[i + 5] - x0_nn[i - 5]) / dg),
                                 slope_oracle=float((x0_or[i + 5] - x0_or[i - 5]) / dg),
                                 maxslope_nn=maxslope(x0_nn), maxslope_oracle=maxslope(x0_or))
        out[str(ti)] = rec
        ax = axes[0, j]
        ax.plot(g, x0_or, color="#888888", lw=2.2, label="oracle")
        ax.plot(g, x0_nn, color="#2a78d6", lw=1.3, label="learned")
        ax.set_title(f"t = {ti}", fontsize=10)
        if j == 0:
            ax.set_ylabel(r"$\hat x_0(x_t,t)$")
            ax.legend(fontsize=8)
        ax = axes[1, j]
        sc = np.clip(score_or, -400, 400)
        ax.plot(g, sc, color="#888888", lw=2.2)
        ax.plot(g, np.clip(score_nn, -400, 400), color="#2a78d6", lw=1.3)
        ax.set_xlabel(r"$x_t/\sqrt{\bar\alpha_t}$")
        if j == 0:
            ax.set_ylabel("score (clipped)")
        for a in axes[:, j]:
            for mid in (1.5, 2.5):
                a.axvline(mid, color="#e34948", ls=":", lw=0.8)
    fig.suptitle("1D det DDPM (seed 0, 10k epochs): learned vs oracle x0-hat and score; red = mode midpoints",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    json.dump(out, open(js, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
