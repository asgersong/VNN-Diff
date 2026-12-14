"""Report figure energy_spread_vs_error: does the spread follow the error during training?

For the saved checkpoints (epochs 25, 50, 75, 100) of the energy-score runs and of the one-pass bottleneck VNN `mid`:
the variance across K = 8 passes of the epsilon prediction and the squared error of the mean of the passes, on 256
validation images, at t = 200 (left) and t = 800 (right). Computed by experiments/7_energy_score/post_eval.py.
Solid lines with filled markers = squared error of the mean, dashed lines with hollow markers = variance across passes.
Lines are means over the two seeds of a group, bands run from the lower to the higher seed.
The y axis is logarithmic and broken: the upper part holds every error and the variances of the energy-score runs, the
lower strip holds the variance of the one-pass VNN, which lies seven to eight orders of magnitude below its error.
The one-pass values must come from a GPU without TF32 (post_eval_zz_mid_notf32.json, 1080 Ti): on the A40s TF32
rounding puts a floor of about 1e-9 on this variance (ledger H3). The file sorts last, so it overrides older values.

Writes figs/energy_spread_vs_error.{pdf,png} and figs/energy_spread_vs_error.json (the plotted values).
Usage: python fig_energy_spread.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = layout.workdir("report_handover")
RES = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figs")
PE = {}
for f in sorted(glob.glob(f"{RES}/overnight/energy/post_eval*.json")):
    PE.update(json.load(open(f)))
# group -> (legend label, colour, runs). `mid` keeps its colour from shapes_training_curves.
GROUPS = {"mid": ("one-pass training (mid)", "#0072B2", ["vnn_mid_s0", "vnn_mid_s1"]),
          "es_mid": ("energy score, bottleneck", "#009E73", ["es_mid_s0", "es_mid_s1"]),
          "es_dec": ("energy score, decoder", "#D55E00", ["es_dec_s0", "es_dec_s1"])}
EP = [25, 50, 75, 100]
HR = 2.0                                                # height of the upper part relative to the lower strip
OFF = {"mid": -1.6, "es_mid": 0.0, "es_dec": 1.6}       # small horizontal offsets so that markers do not hide each other
TOP, BOT = (1e-4, 6e-3), (1.5e-12, 1.5e-9)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axs = plt.subplots(2, 2, figsize=(5.5, 2.45), sharex=True, sharey="row", gridspec_kw=dict(height_ratios=[HR, 1], hspace=0.12))
num = {}
for j, (t, tag) in enumerate((("200", "(a) t = 200"), ("800", "(b) t = 800"))):
    for key, (lab, col, runs) in GROUPS.items():
        runs = [r for r in runs if r in PE]
        if not runs:
            continue
        for q, ls, filled in (("mse", "-", True), ("spread", (0, (4, 1.5)), False)):
            A = np.array([[PE[r]["by_epoch"][str(e)][t][q] for e in EP] for r in runs])
            x = np.array(EP) + OFF[key]
            for ax in axs[:, j]:
                ax.fill_between(x, A.min(0), A.max(0), color=col, alpha=0.13, lw=0)
                ax.plot(x, A.mean(0), color=col, lw=1.1, ls=ls, marker="o", ms=3.2, mfc=col if filled else "white",
                        mec=col, mew=0.9, clip_on=True)
            num.setdefault(key, {}).setdefault(f"t{t}", {})[q] = {r: [float(v) for v in row] for r, row in zip(runs, A)}
    top, bot = axs[0, j], axs[1, j]
    top.set_yscale("log"); bot.set_yscale("log")
    top.set_ylim(*TOP); bot.set_ylim(*BOT)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", length=0)
    bot.set(xlabel="Epoch", xticks=EP, xlim=(19, 106))
    bot.set_yticks([1e-11, 1e-10]); bot.minorticks_off()
    top.set_title(tag, loc="left", fontsize=8, pad=3)
    d = 0.012      # break marks on the left spine
    for ax, y in ((top, 0), (bot, 1)):
        ax.plot((-d, d), (y - 3 * d * (1 if ax is top else HR), y + 3 * d * (1 if ax is top else HR)), transform=ax.transAxes,
                color="k", lw=0.6, clip_on=False)
    bot.text(0.5, 0.97, "variance across passes, one-pass training", transform=bot.transAxes, fontsize=6.5, color="#555555",
             ha="center", va="top")
fig.text(0.012, 0.5, "Per-pixel value, eps space", rotation=90, va="center", ha="left", fontsize=8)
handles = [Line2D([], [], color=c, lw=1.3, label=l) for l, c, _ in GROUPS.values()] + [
    Line2D([], [], color="#555555", lw=1.1, marker="o", ms=3.2, label="squared error of the mean of the passes"),
    Line2D([], [], color="#555555", lw=1.1, ls=(0, (4, 1.5)), marker="o", ms=3.2, mfc="white", label="variance across passes")]
fig.legend(handles=handles[:3], loc="upper center", ncol=3, frameon=False, fontsize=7, handlelength=2.0,
           bbox_to_anchor=(0.53, 1.02), columnspacing=1.3)
fig.legend(handles=handles[3:], loc="upper center", ncol=2, frameon=False, fontsize=7, handlelength=3.0,
           bbox_to_anchor=(0.53, 0.945), columnspacing=1.3)
fig.subplots_adjust(left=0.105, right=0.99, top=0.80, bottom=0.165, wspace=0.07)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/energy_spread_vs_error.{ext}", dpi=300)
json.dump(dict(epochs=EP, values=num, note="values[group][t][quantity][run] = list over epochs; mse = squared error of "
               "the mean of 8 passes, spread = variance across the 8 passes, both in eps space on 256 validation images"),
          open(f"{OUT}/energy_spread_vs_error.json", "w"), indent=1)
for key, v in num.items():
    for t, d in v.items():
        for r in d["mse"]:
            print(key, r, t, "var/err by epoch:", ["%.2g" % (s / m) for s, m in zip(d["spread"][r], d["mse"][r])],
                  "| err", ["%.2e" % m for m in d["mse"][r]], "| var", ["%.2e" % s for s in d["spread"][r]])
