"""Figure for the supervisor: the bottleneck VNN's activation noise barely reaches its output.

CPU only (single denoising passes, no sampling). Generated SIMPLE SHAPES images from vnn_mid_s1 (generation 1) are
forward-noised to t in the post-hoc window (700..840) and passed through
  VNN  = vnn_mid_s1 (noise in the bottleneck, prior KL, learned variance; the models used in every VNN arm)
  det  = det_s1     (the paper's deterministic UNet, same seed)
For each perturbation we report the rms change of the clamped predicted x0 (pixel range [-1, 1]):
  VNN, new activation-noise draw      (what the VNN spread measures; same x_t)
  VNN, activation noise switched off  (mean network against one noisy pass)
  VNN / det, bottleneck output zeroed (how much either network reads its bottleneck at all)
  det / VNN, new forward-noise draw   (what the det spread control measures; new x_t, same t)
  reference: x0 error of the prediction against the image itself
Top: example images with the per-pixel change maps on one shared colour scale.
Usage: python noise_inert.py [n_images=96]   -> figs/noise_inert.png, figs/noise_inert.json
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = layout.workdir("supervisor_update")
RES = os.path.dirname(HERE)
import train  # noqa: E402
from diffusion import GaussianDiffusion, u3  # noqa: E402

torch.set_num_threads(min(32, os.cpu_count()))
dev = "cpu"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 96
TS = [700, 740, 780, 820]
SH = f"{RES}/shapes_study/runs"


def load(stem):
    cfg = {**train.DEFAULTS, **json.load(open(stem + ".json"))["config"]}
    m = train.make_model(cfg)
    m.load_state_dict(torch.load(stem + ".pt", map_location=dev))
    return m.eval()


vnn, det = load(f"{SH}/mid/vnn_mid_s1"), load(f"{SH}/p3/det_s1")
diff = GaussianDiffusion(1000, dev)
S = np.load(f"{SH}/mid/vnn_mid_s1_samples.npz")
hall = S["lab_hall"].astype(bool)
rng = np.random.default_rng(0)
idx = np.r_[rng.choice(np.where(hall)[0], N // 4, replace=False), rng.choice(np.where(~hall)[0], N - N // 4, replace=False)]
x0 = torch.as_tensor(S["X"][idx], dtype=torch.float32)[:, None] / 255.0 * 2 - 1


class ZeroMiddle:
    """Context: replace the bottleneck (middle_block) output by zeros."""
    def __init__(self, model):
        self.mb = model.net.middle_block if hasattr(model, "net") else model.middle_block

    def __enter__(self):
        self.h = self.mb.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))

    def __exit__(self, *a):
        self.h.remove()


def pred(model, xt, t, ab):
    return ((xt - u3((1 - ab).sqrt()) * model(xt, t)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)


rms = lambda a, b: float(((a - b) ** 2).mean().sqrt())
R = {k: [] for k in ["vnn_redraw", "vnn_off", "vnn_zero_mid", "det_zero_mid", "det_fwd", "vnn_fwd", "err_vnn", "err_det"]}
ex = {}
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for t in TS:
        tt = torch.full((N,), t, dtype=torch.long)
        ab = diff.s["alpha_bar"][tt]
        noisy = lambda: u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g)
        xt, xt2 = noisy(), noisy()
        torch.manual_seed(10 + t)
        v1, v2 = pred(vnn, xt, tt, ab), pred(vnn, xt, tt, ab)
        vnn.set_live(False)
        v0 = pred(vnn, xt, tt, ab)
        vnn.set_live(True)
        with ZeroMiddle(vnn):
            vz = pred(vnn, xt, tt, ab)
        d1, d2 = pred(det, xt, tt, ab), pred(det, xt2, tt, ab)
        with ZeroMiddle(det):
            dz = pred(det, xt, tt, ab)
        vf = pred(vnn, xt2, tt, ab)
        for k, (a, b) in dict(vnn_redraw=(v1, v2), vnn_off=(v1, v0), vnn_zero_mid=(v1, vz), det_zero_mid=(d1, dz),
                              det_fwd=(d1, d2), vnn_fwd=(v1, vf), err_vnn=(v1, x0), err_det=(d1, x0)).items():
            R[k].append(rms(a, b))
        if t == 780:
            ex = dict(x0=x0, v1=v1, v2=v2, d1=d1, d2=d2)
        print(t, {k: f"{v[-1]:.2e}" for k, v in R.items()}, flush=True)
R = {k: float(np.mean(v)) for k, v in R.items()}
json.dump(dict(n_images=N, timesteps=TS, rms_change_x0=R), open(f"{HERE}/figs/noise_inert.json", "w"), indent=1)

# ---- figure ------------------------------------------------------------------------------------------------------
BL, SKY, GREY = "#0072B2", "#56B4E9", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(12, 8.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.32)
top = gs[0].subgridspec(3, 7, wspace=0.06, hspace=0.12)
cols = ["generated image", "VNN x̂0, pass 1", "VNN x̂0, pass 2", "|pass 1 − pass 2|\nVNN noise",
        "det x̂0, noise draw 1", "det x̂0, noise draw 2", "|draw 1 − draw 2|\ndet forward noise"]
pick = [0, 1, N // 4 + 2]  # two hallucinated, one in-support
DMAX = 0.5
for r, i in enumerate(pick):
    ims = [ex["x0"][i, 0], ex["v1"][i, 0], ex["v2"][i, 0], (ex["v1"][i, 0] - ex["v2"][i, 0]).abs(),
           ex["d1"][i, 0], ex["d2"][i, 0], (ex["d1"][i, 0] - ex["d2"][i, 0]).abs()]
    for c, im in enumerate(ims):
        ax = fig.add_subplot(top[r, c])
        is_d = c in (3, 6)
        h = ax.imshow(im.numpy(), cmap="magma" if is_d else "gray", vmin=0 if is_d else -1, vmax=DMAX if is_d else 1)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(cols[c], fontsize=8.5)
        if c == 0:
            ax.set_ylabel("hallucinated" if hall[idx[i]] else "in support", fontsize=8.5)
cax = fig.add_axes([0.915, 0.56, 0.008, 0.3])
fig.colorbar(h, cax=cax, label="|change| (pixel range −1..1)")

ax = fig.add_subplot(gs[1])
bars = [("VNN: new activation-noise draw\n(what VNN spread measures)", "vnn_redraw", BL),
        ("VNN: activation noise switched off", "vnn_off", BL),
        ("VNN: bottleneck output set to zero", "vnn_zero_mid", BL),
        ("det: bottleneck output set to zero", "det_zero_mid", SKY),
        ("det: new forward-noise draw\n(what det spread measures)", "det_fwd", SKY),
        ("VNN: new forward-noise draw", "vnn_fwd", BL),
        ("reference: x̂0 error against the image", "err_vnn", GREY)]
y = np.arange(len(bars))[::-1]
for yy, (lab, k, col) in zip(y, bars):
    ax.barh(yy, R[k], color=col, height=0.62)
    ax.text(R[k] * 1.25, yy, f"{R[k]:.1e}", va="center", fontsize=8.5)
ax.set_xscale("log")
ax.set_xlim(min(R.values()) / 5, 3)
ax.set_yticks(y, [b[0] for b in bars], fontsize=8.5)
ax.set_xlabel("rms change of the predicted x̂0 (log scale), t = 700–820, "
              f"{N} generated images of vnn_mid_s1 ({N // 4} hallucinated)")
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
fig.suptitle(f"The bottleneck VNN's noise barely reaches its output. x̂0 changes by {R['vnn_redraw']:.0e} between VNN "
             f"passes,\nagainst {R['det_fwd']:.0e} for a new forward-noise draw on the det model "
             f"and a prediction error of {R['err_vnn']:.0e}", fontsize=11, y=0.99)
fig.savefig(f"{HERE}/figs/noise_inert.png", dpi=160, bbox_inches="tight")
print(json.dumps(R, indent=1))
