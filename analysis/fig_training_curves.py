"""Report figure shapes_training_curves: SIMPLE SHAPES training curves of the generation-1 models.

(a) Noise-prediction error per epoch on the training batches, log axis. This is the training loss, since no held-out
    error was logged per epoch: the mean over the 40 batches of an epoch, one VNN noise draw per example, not smoothed
    across epochs. For the VNNs it is recovered from the logged total loss as
    loss - vlb_weight * vb - prior weight * prior KL (det logs the error directly).
(b) Mean noise scale |s| over the noisy layers per epoch, with the prior scales sigma_p = 0.3 (mid, all-layer) and
    0.05 (fix_mid) as reference lines.
Lines are means over seeds, bands are one sample sd. det solid, VNNs broken lines (as in fig9).

fix_mid seed 0 has its curve only in a log file with four significant digits. That is enough for |s| (panel b) and
too coarse for the error, which is a small difference of two numbers near 0.9, so panel (a) uses fix_mid seeds 1 to 4.

Writes figs/shapes_training_curves.{pdf,png} and figs/shapes_training_curves.json (the numbers quoted in the results ledger).
Usage: python fig_training_curves.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = layout.workdir("report_handover")
RES = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
SH, OV = f"{RES}/shapes_study/runs", f"{RES}/overnight"
S5, FC = f"{OV}/seeds5/runs", f"{OV}/fixcheck"

# family -> (legend label, colour, dashes, [json path per seed])
FAM = {
    "det": ("det", "#333333", (None, None),
            [f"{SH}/p3/det_s{s}.json" for s in (0, 1, 2)] + [f"{S5}/det_s{s}.json" for s in (3, 4)]),
    "all": ("all-layer VNN", "#E69F00", (1.2, 1.2),
            [f"{SH}/p3/vnn_s0.json"] + [f"{OV}/vnn_backbones/data/vnn_s{s}.json" for s in (1, 2)]),
    "mid": ("mid", "#0072B2", (4, 1.5),
            [f"{SH}/mid/vnn_mid_s{s}.json" for s in (0, 1, 2)] + [f"{S5}/vnn_mid_s{s}.json" for s in (3, 4)]),
    "fix_mid": ("fix_mid", "#CC79A7", (4, 1.2, 1, 1.2),
                [f"{FC}/fix_mid_s{s}.json" for s in (0, 1, 2)] + [f"{S5}/fix_mid_s{s}.json" for s in (3, 4)]),
}
PAT = r"epoch (\d+)/\d+ loss ([\d.e-]+) prior_kl ([\d.e-]+) trunk_std ([\d.e-]+)"


def curve(path):
    """epoch, eps error, |s|, exact (False if the curve came from a rounded log file)"""
    d = json.load(open(path))
    c, exact = d.get("loss_curve"), True
    if not c:
        c = [dict(epoch=int(e), loss=float(l), prior_kl=float(k), trunk_std=float(s))
             for e, l, k, s in re.findall(PAT, open(path[:-5] + ".log").read())]
        exact = False
    cfg = d["config"]
    ep = np.array([r["epoch"] for r in c])
    eps = np.array([r["loss"] - cfg.get("vlb_weight", 1.0) * r.get("vb", 0.0)
                    - cfg.get("prior_kl", 0.0) * r.get("prior_kl", 0.0) for r in c])
    s = np.array([r.get("trunk_std", np.nan) for r in c])
    assert len(ep) == 100 and (ep == np.arange(1, 101)).all(), path
    return ep, eps, s, exact


plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.0))
ep = np.arange(1, 101)
num, handles = {}, []
for key, (lab, col, dashes, paths) in FAM.items():
    C = [curve(p) for p in paths]
    E = np.array([c[1] for c in C if c[3]])          # error: seeds with an exact per-epoch log
    S = np.array([c[2] for c in C])
    kw = dict(color=col, lw=1.1)
    if dashes[0] is not None:
        kw["dashes"] = dashes
    m, sd = E.mean(0), E.std(0, ddof=1)
    a.fill_between(ep, np.maximum(m - sd, 1e-5), m + sd, color=col, alpha=0.15, lw=0)
    h, = a.plot(ep, m, label=lab, **kw)
    handles.append(h)
    num[key] = dict(n_error=len(E), error_e100_mean=float(m[-1]), error_e100_sd=float(sd[-1]),
                    error_e100_per_seed=[float(v) for v in E[:, -1]],
                    error_last10_mean=float(E[:, -10:].mean()), error_last10_sd=float(E[:, -10:].mean(1).std(ddof=1)))
    if key != "det":
        ms, ss = S.mean(0), S.std(0, ddof=1)
        b.fill_between(ep, ms - ss, ms + ss, color=col, alpha=0.15, lw=0)
        b.plot(ep, ms, **kw)
        num[key].update(n_scale=len(S), s_e1_range=[float(S[:, 0].min()), float(S[:, 0].max())],
                        s_e100_range=[float(S[:, -1].min()), float(S[:, -1].max())], s_e100_mean=float(ms[-1]),
                        s_e100_per_seed=[float(v) for v in S[:, -1]])
for k in ("all", "mid", "fix_mid"):
    num[k]["error_ratio_to_det_e100"] = num[k]["error_e100_mean"] / num["det"]["error_e100_mean"]
    num[k]["error_ratio_to_det_last10"] = num[k]["error_last10_mean"] / num["det"]["error_last10_mean"]

a.set_yscale("log")
a.set(xlabel="Epoch", ylabel="Noise-prediction error", xlim=(1, 100), ylim=(7e-4, 1.0))
a.set_title("(a)", loc="left", fontsize=8, pad=3)
for y, txt, va, dy in ((0.3, r"$\sigma_p = 0.3$ (mid, all-layer)", "top", -0.012), (0.05, r"$\sigma_p = 0.05$ (fix_mid)", "bottom", 0.008)):
    b.axhline(y, color="#8a8a8a", lw=0.8)
    b.text(99, y + dy, txt, ha="right", va=va, fontsize=7, color="#555555")
b.set(xlabel="Epoch", ylabel=r"Mean noise scale $|s|$", xlim=(1, 100), ylim=(0, 0.45))
b.set_title("(b)", loc="left", fontsize=8, pad=3)
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5, handlelength=3.2,
           bbox_to_anchor=(0.5, 1.02), columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.5)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/shapes_training_curves.{ext}", dpi=300)
json.dump(num, open(f"{OUT}/shapes_training_curves.json", "w"), indent=1)
for k, v in num.items():
    print(k, "n", v["n_error"], "error e100 %.5f +- %.5f" % (v["error_e100_mean"], v["error_e100_sd"]),
          "last10 %.5f +- %.5f" % (v["error_last10_mean"], v["error_last10_sd"]),
          "| ratio to det e100 %.2f last10 %.2f" % (v.get("error_ratio_to_det_e100", 1), v.get("error_ratio_to_det_last10", 1)),
          "| s e1 %s e100 %s" % (np.round(v.get("s_e1_range", []), 3), np.round(v.get("s_e100_range", []), 3)))
