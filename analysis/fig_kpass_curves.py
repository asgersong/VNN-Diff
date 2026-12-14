"""Report figure kpass_training_curves: training curves of the bottleneck VNN on SIMPLE SHAPES trained on the mean of
K passes (ledger C10), for K = 1, 2, 3 and 8. All runs use the K-pass code (experiments/8_kpass_training/shapes/train_k.py) on A40s
with TF32 off: kmean1_s0..1, kmean2_s0..4, kmean3_s0..4 (overnight/ktrain/kseries/runs) and kmean8_s0..4
(overnight/ktrain/kmean/runs). Per epoch, means over the 40 training batches of the epoch, not smoothed across epochs.

(a) total loss, (b) squared error of the K-pass mean, (c) the variational-bound term L_vb on the mean output,
(d) the prior term R, (e) mean noise scale |s| with the prior scale 0.3, (f) variance of the noise prediction across
the K passes (undefined for K = 1). Total loss = (b) + (c) + 0.01 * (d).
Lines are means over seeds, bands span the lowest and highest seed. Panels (a) and (c) have a symmetric log axis
(linear between -0.01 and 0.01), because the vb term and with it the total loss fall below zero.

Writes figs/kpass_training_curves.{pdf,png} and figs/kpass_training_curves.json.
Usage: python fig_kpass_curves.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = layout.workdir("report_handover")
RES = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
KS, KM = f"{RES}/overnight/ktrain/kseries/runs", f"{RES}/overnight/ktrain/kmean/runs"
# K -> (colour, dashes, [json path per seed]).  Colours checked with the dataviz palette validator (light surface).
FAM = {1: ("#0072B2", (None, None), [f"{KS}/kmean1_s{s}.json" for s in (0, 1)]),
       2: ("#009E73", (5, 1.5), [f"{KS}/kmean2_s{s}.json" for s in range(5)]),
       3: ("#D55E00", (2.2, 1.2), [f"{KS}/kmean3_s{s}.json" for s in range(5)]),
       8: ("#CC79A7", (5, 1.2, 1, 1.2), [f"{KM}/kmean8_s{s}.json" for s in range(5)])}
PANELS = [("loss", "(a) Total loss", "symlog"), ("mse", "(b) Squared error of the mean", "log"),
          ("vb", r"(c) $L_{\mathrm{vb}}$", "symlog"), ("prior_kl", "(d) Prior term $R$", "log"),
          ("trunk_std", "(e) Mean noise scale $|s|$", "linear"), ("spread", "(f) Variance over the passes", "log")]

plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#666666"})
fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.45), sharex=True)
ep = np.arange(1, 101)
num, handles = {}, []
for K, (col, dashes, paths) in FAM.items():
    runs = [json.load(open(p)) for p in paths]
    for d in runs:
        assert d["config"]["train_K"] == K and d["config"]["var_weight"] == 0.0 and len(d["loss_curve"]) == 100
    kw = dict(color=col, lw=1.1)
    if dashes[0] is not None:
        kw["dashes"] = dashes
    num[f"K{K}"] = {"seeds": len(runs)}
    for ax, (key, title, scale) in zip(axes.flat, PANELS):
        V = np.array([[e.get(key, np.nan) for e in d["loss_curve"]] for d in runs], float)
        if not np.isfinite(V).all():        # variance across passes with K = 1
            continue
        m = V.mean(0)
        ax.fill_between(ep, V.min(0), V.max(0), color=col, alpha=0.15, lw=0)
        h, = ax.plot(ep, m, label=f"$K={K}$ ({len(runs)} seeds)", **kw)
        if key == "loss":
            handles.append(h)
        num[f"K{K}"][key] = dict(e1=float(m[0]), e10=float(m[9]), e25=float(m[24]), e50=float(m[49]), e100=float(m[-1]),
                                 last10_mean=float(V[:, -10:].mean()), last10_per_seed=[float(v) for v in V[:, -10:].mean(1)])
for ax, (key, title, scale) in zip(axes.flat, PANELS):
    ax.set_title(title, loc="left", fontsize=7.2, pad=3, color="#191919")
    ax.set_xlim(1, 100); ax.set_xticks([1, 25, 50, 75, 100])
    if scale == "symlog":
        ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
        ax.set_yticks([-0.01, 0, 0.01, 0.1, 1]); ax.set_yticklabels(["$-0.01$", "0", "0.01", "0.1", "1"])
        ax.set_ylim(-0.02, 2); ax.minorticks_off()
    elif scale == "log":
        ax.set_yscale("log")
axes[1, 1].axhline(0.3, color="#8a8a8a", lw=0.8, zorder=0)
axes[1, 1].text(99, 0.3008, r"prior scale $\sigma_p = 0.3$", ha="right", va="bottom", fontsize=6.5, color="#666666")
axes[1, 1].set_ylim(0.288, 0.3035)
for ax in axes[1]:
    ax.set_xlabel("Epoch")
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=3.2,
           bbox_to_anchor=(0.5, 1.01), columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 0.985, 0.95), w_pad=1.0, h_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/kpass_training_curves.{ext}", dpi=300)
# end of training, with the five one-pass runs of the ordinary script (vnn_midap, K = 1) added: 22 runs
from scipy import stats  # noqa: E402
end = []
for K, paths in [(k, v[2]) for k, v in FAM.items()] + [(1, [f"{RES}/loss_audit/runs/vnn_midap_s{s}.json" for s in range(5)])]:
    for q in paths:
        c = json.load(open(q))["loss_curve"][-10:]
        end.append(dict(K=K, run=os.path.basename(q)[:-5], prior_last10=float(np.mean([e["prior_kl"] for e in c])),
                        scale_last10=float(np.mean([e["trunk_std"] for e in c]))))
Ks = np.array([e["K"] for e in end])
num["end_of_training_22_runs"] = dict(
    runs=end,
    per_K={f"K{k}": dict(n=int((Ks == k).sum()),
                         prior=[float(f([e["prior_last10"] for e in end if e["K"] == k])) for f in (np.min, np.max, np.mean)],
                         scale=[float(f([e["scale_last10"] for e in end if e["K"] == k])) for f in (np.min, np.max, np.mean)])
           for k in (1, 2, 3, 8)},
    spearman_K_prior=[float(v) for v in stats.spearmanr(Ks, [e["prior_last10"] for e in end])],
    spearman_K_scale=[float(v) for v in stats.spearmanr(Ks, [e["scale_last10"] for e in end])])
for K, (col, dashes, paths) in FAM.items():
    L = np.array([[e["loss"] for e in json.load(open(q))["loss_curve"]] for q in paths]).mean(0)
    num[f"K{K}"]["first_epoch_mean_loss_below_zero"] = int(np.argmax(L < 0) + 1)
    R = [json.load(open(q))["loss_curve"][20:] for q in paths]
    num[f"K{K}"]["share_epochs_21_100_below_zero"] = dict(loss=float(np.mean([[e["loss"] < 0 for e in r] for r in R])),
                                                          vb=float(np.mean([[e["vb"] < 0 for e in r] for r in R])))
    if K > 1:
        V = np.array([[e["spread"] for e in json.load(open(q))["loss_curve"]] for q in paths]).mean(0)
        num[f"K{K}"]["spread_peak"] = dict(epoch=int(V.argmax() + 1), value=float(V.max()))
json.dump(num, open(f"{OUT}/kpass_training_curves.json", "w"), indent=1)
for k, v in ((k, v) for k, v in num.items() if "seeds" in v):
    print(k, v["seeds"], "seeds |", " | ".join(f"{key} e1 {v[key]['e1']:.3g} e100 {v[key]['e100']:.3g} last10 {v[key]['last10_mean']:.3g}" for key in ("loss", "mse", "vb", "prior_kl", "trunk_std", "spread") if key in v))
