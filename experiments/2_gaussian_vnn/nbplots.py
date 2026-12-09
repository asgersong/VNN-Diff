"""Plotting and loading helpers for the parameterization-study notebook.

Colour follows the entity: one fixed hue per parameterization in every figure
(validated categorical palette, adjacent CVD dE >= 9.1). The loss variant is a
secondary encoding (line style), never an extra colour. Three hues sit below 3:1
contrast on white, so every chart carries direct labels and a table view.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians", "experiments/2_gaussian_vnn/prior_and_detection")
import glob
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = layout.workdir("param_study")
RES = os.path.join(HERE, "results")

COLORS = {"eps": "#2a78d6", "mu": "#eb6834", "x0": "#1baf7a", "mu_res": "#eda100", "mu_skipA": "#e87ba4"}
LABELS = {"eps": "ε (noise)", "mu": "μ (next-step mean)", "x0": "x₀ (clean data)",
          "mu_res": "μ − xₜ (naive skip)", "mu_skipA": "μ − A(t)xₜ (exact skip)"}
LOSS_STYLE = {"native": "-", "eps_space": "--", "vlb_weighted": ":"}
LOSS_LABEL = {"native": "own loss", "eps_space": "ε-equivalent loss", "vlb_weighted": "true-bound loss"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3de"
HALL = "#e34948"
ORACLE_IN6, ORACLE_MEAND, KLD_FLOOR = 1.0, 0.0094, 0.255


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False,
        "axes.titleweight": "bold", "axes.titlesize": 11,
    })


# ----------------------------------------------------------------------------- loading
def load_runs(subdir):
    recs = []
    for p in sorted(glob.glob(os.path.join(RES, subdir, "*.json"))):
        with open(p) as fh:
            r = json.load(fh)
        if "config" in r and "evals" in r:
            recs.append(r)
    return recs


def runs_frame(recs):
    """One row per (run, eval epoch)."""
    rows = []
    for r in recs:
        c = r["config"]
        for e in r["evals"]:
            row = dict(name=c["name"], param=c["param"], loss=c["loss"], seed=c["seed"], epoch=e["epoch"],
                       out_norm=c.get("out_norm", True), share_layers=c.get("share_layers", True),
                       mid=c.get("mid", 128), lr=c.get("lr", 1e-3), learned_var=c.get("learned_var", False))
            row.update(e["metrics"])
            for k, v in e["eps_err"].items():
                row[f"eps_err_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def agg(df, keys):
    """Mean and std over seeds for every numeric metric."""
    num = [c for c in df.columns if c not in keys + ["name", "seed"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys)[num]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index()


# ----------------------------------------------------------------------------- figures
def direct_labels(ax, items, min_gap_frac=0.07, dx=6):
    """items: (x, y, text, color). Spread end labels vertically so none collide."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda it: it[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - (hi - gap * 0.3)
    if over > 0:
        ys = [y - over for y in ys]
    for (x, y, txt, col), y2 in zip(items, ys):
        ax.annotate(txt, (x, y), xytext=(x, y2), textcoords="data", fontsize=8, color=INK, va="center",
                    xycoords="data", annotation_clip=False,
                    arrowprops=None if abs(y2 - y) < gap * 0.3 else dict(arrowstyle="-", color=col, lw=0.8))


def scatter_panel(ax, x, modes, sigma, title, lim=1.75):
    x = np.asarray(x)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = d >= 6 * sigma
    ax.scatter(x[~hall, 0], x[~hall, 1], s=1.2, c=COLORS["eps"], alpha=0.5, linewidths=0, rasterized=True)
    ax.scatter(x[hall, 0], x[hall, 1], s=2.0, c=HALL, alpha=0.6, linewidths=0, rasterized=True)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)
    ax.set_title(title, fontsize=9, fontweight="normal", color=INK)
    ax.text(0.02, 0.02, f"{100 * (~hall).mean():.1f}% in-support\n{hall.sum():,} of {len(x):,} beyond 6σ",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom", linespacing=1.15)


def fig_signal_fraction(S):
    t = np.arange(S.T)
    frac = (S.c / S.A).numpy() * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(t + 1, frac, color=COLORS["mu"])
    for tt in [0, 10, 100, 500, 999]:
        ax.plot(tt + 1, frac[tt], "o", color=COLORS["mu"], markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"t={tt}: {frac[tt]:.1f}%", (tt + 1, frac[tt]), textcoords="offset points", xytext=(-4, 9),
                    fontsize=8, color=INK2, ha="center")
    ax.set_xscale("log")
    ax.set_xlabel("diffusion timestep t + 1   (log scale; left = final, nearly noise-free steps)")
    ax.set_ylabel("share of μ carrying the noise signal (%)")
    ax.set_title("At low noise, the next-step mean is ~97% a copy of the input")
    ax.set_ylim(0, 23)
    fig.tight_layout()
    return fig


def fig_learning_curves(summ, losses=("native", "eps_space"), params=("eps", "x0", "mu", "mu_res"),
                        metric="in6", ylabel="samples within 6σ of a mode (%)", scale=100.0, ylim=(0, 102)):
    fig, axes = plt.subplots(1, len(losses), figsize=(5.2 * len(losses), 3.8), sharey=True, squeeze=False)
    for ax, loss in zip(axes[0], losses):
        ends = []
        for p in params:
            sub = summ[(summ.param == p) & ((summ.loss == loss) | ((p == "eps") & (summ.loss == "native")))]
            if sub.empty:
                continue
            sub = sub.sort_values("epoch")
            m, s = sub[f"{metric}_mean"] * scale, sub[f"{metric}_std"].fillna(0) * scale
            ls = "-" if p == "eps" else LOSS_STYLE[loss]
            ax.plot(sub.epoch, m, ls, color=COLORS[p], marker="o", markeredgecolor="white", markeredgewidth=1.2)
            ax.fill_between(sub.epoch, m - s, m + s, color=COLORS[p], alpha=0.12, linewidth=0)
            ends.append((sub.epoch.iloc[-1], m.iloc[-1], LABELS[p], COLORS[p]))
        ax.set_xscale("log")
        ax.set_xlabel("training epochs")
        ax.set_title(f"{LOSS_LABEL[loss]}" + ("   (ε always uses its own loss)" if loss != "native" else ""))
        ax.set_xlim(right=ax.get_xlim()[1] * 4)
        if ylim:
            ax.set_ylim(*ylim)
        direct_labels(ax, [(x * 1.25, y, t, c) for x, y, t, c in ends])
    axes[0][0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def fig_eps_err(summ, epoch, cells, title):
    """cells: list of (param, loss, label) to draw. Implied-epsilon MSE per timestep bucket."""
    buckets = ["0-10", "10-50", "50-200", "200-500", "500-1000"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = np.arange(len(buckets))
    for p, loss, lab in cells:
        sub = summ[(summ.param == p) & (summ.loss == loss) & (summ.epoch == epoch)]
        if sub.empty:
            continue
        m = np.array([sub[f"eps_err_{b}_mean"].iloc[0] for b in buckets])
        s = np.array([np.nan_to_num(sub[f"eps_err_{b}_std"].iloc[0]) for b in buckets])
        ls = LOSS_STYLE.get(loss, "-")
        ax.errorbar(xs, m, yerr=s, fmt=ls, marker="o", color=COLORS[p], capsize=3,
                    markeredgecolor="white", markeredgewidth=1.2, label=lab)
    fl_path = os.path.join(RES, "oracle_eps_floor.json")
    if os.path.exists(fl_path):
        with open(fl_path) as fh:
            fl = json.load(fh)
        floor = np.array([max(fl[b], 1e-4) for b in buckets])
        ax.fill_between(xs, 1e-4, floor, color=GRID, alpha=0.9, linewidth=0, zorder=0)
        ax.plot(xs, floor, color=INK, linewidth=1.4, zorder=1)
        ax.annotate("grey: best possible (Bayes-optimal model)", (xs[2], floor[2]), textcoords="offset points",
                    xytext=(0, -20), ha="center", fontsize=8, color=INK)
    ax.axhline(1.0, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.annotate("predicting zero noise", (len(buckets) - 1, 1.0), textcoords="offset points",
                xytext=(0, 5), ha="right", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-4)
    ax.set_xticks(xs, [f"t {b}" for b in buckets])
    ax.set_ylabel("error in the implied noise (MSE, log)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def fig_sample_grid(rows, epochs, modes, sigma, subdir="e3_params", seed=0):
    """rows: list of (param, loss, row label)."""
    fig, axes = plt.subplots(len(rows), len(epochs), figsize=(2.1 * len(epochs), 2.15 * len(rows)), squeeze=False)
    for i, (p, loss, lab) in enumerate(rows):
        for j, ep in enumerate(epochs):
            ax = axes[i][j]
            f = os.path.join(RES, subdir, f"{p}_{loss}_s{seed}_e{ep}.npz")
            if os.path.exists(f):
                scatter_panel(ax, np.load(f)["x"], modes, sigma, f"e{ep}" if i == 0 else "")
            else:
                ax.set_axis_off()
            if j == 0:
                ax.set_ylabel(lab, fontsize=8.5, color=INK, fontweight="bold")
                ax.add_patch(plt.Rectangle((-0.06, 0), 0.03, 1, transform=ax.transAxes, color=COLORS[p], clip_on=False))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS["eps"], label="within 6σ of a mode (in-support)"),
                        Line2D([], [], marker="o", ls="", color=HALL, label="beyond 6σ (blur or interpolation)")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# ----------------------------------------------------------------------------- sensitivity (model-free)
MARKERS = {"eps": "o", "mu": "s", "x0": "D", "mu_res": "^", "mu_skipA": "v"}


def load_sensitivity():
    with open(os.path.join(RES, "c_oracle_sensitivity", "sensitivity.json")) as fh:
        d = json.load(fh)
    df = pd.DataFrame(d["rows"])
    return df.groupby(["param", "model", "delta"])[["in6", "mean_dist", "kld", "modes_covered"]].mean().reset_index()


def fig_sensitivity(sens, params=("eps", "x0", "mu", "mu_res", "mu_skipA")):
    """In-support % vs injected error, one panel per error model. Several lines coincide exactly,
    so each also carries its own marker (secondary encoding) and they are drawn with slight
    transparency so overlaps stay visible."""
    titles = {"rel": "relative error  (∝ each output's own scale)", "abs": "absolute error  (fixed floor)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, model in zip(axes, ["rel", "abs"]):
        for i, p in enumerate(params):
            sub = sens[(sens.param == p) & (sens.model == model) & (sens.delta > 0)].sort_values("delta")
            ax.plot(sub.delta, 100 * sub.in6, color=COLORS[p], marker=MARKERS[p], markersize=6 - 0.4 * i,
                    markeredgecolor="white", markeredgewidth=0.8, alpha=0.85, label=LABELS[p])
        ax.set_xscale("log")
        ax.set_xlabel("size of injected error, δ")
        ax.set_title(titles[model])
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("samples within 6σ of a mode (%)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Starting from a perfect model: how much output error each parameterisation tolerates",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def fig_amplification(params=("eps", "x0", "mu", "mu_res", "mu_skipA")):
    a = np.load(os.path.join(RES, "c_oracle_sensitivity", "amplification.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, kind, title in [(axes[0], "amp_rel", "relative error"), (axes[1], "amp_abs", "absolute error")]:
        for p in params:
            ax.plot(a["t"] + 1, a[f"{p}_{kind}"], color=COLORS[p], label=LABELS[p], alpha=0.9)
        ax.set_xscale("log"); ax.set_yscale("log")
        # x0's amplification falls toward 0 at high noise (and hits float32 underflow there);
        # below 1e-2 it is simply "no amplification", so clip rather than squash the axis
        ax.set_ylim(1e-2, 3e2)
        ax.axhline(1.0, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
        ax.annotate("no amplification", (1.2, 1.0), textcoords="offset points", xytext=(0, 4),
                    fontsize=8, color=INK2)
        ax.set_xlabel("diffusion timestep t + 1  (log; left = final steps)")
        ax.set_title(f"error amplification into the noise — {title}")
    axes[0].set_ylabel("× error in the implied noise\nper unit error in the output")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# ----------------------------------------------------------------------------- rescue (devil's advocate)
def all_runs_frame():
    """E3 (5 seeds), E3-long and the rescue experiment, keyed by their full config."""
    frames = []
    for sub in ["e3_params", "e3_long", "d_rescue_mu"]:
        recs = load_runs(sub)
        if recs:
            frames.append(runs_frame(recs))
    return pd.concat(frames, ignore_index=True)


RESCUE_SERIES = [  # (label, colour key, linestyle, filter)
    ("ε (noise) — reference", "eps", "-", dict(param="eps", loss="native", out_norm=True, share_layers=True)),
    ("μ, default network", "mu", "-", dict(param="mu", loss="eps_space", out_norm=True, share_layers=True, mid=128, lr=1e-3)),
    ("μ, LayerNorm removed + unshared layers", "mu", "--", dict(param="mu", loss="eps_space", out_norm=False, share_layers=False)),
    ("μ − A(t)xₜ (exact skip)", "mu_skipA", "-", dict(param="mu_skipA", loss="eps_space", out_norm=True)),
    ("μ − xₜ (naive skip)", "mu_res", "-", dict(param="mu_res", loss="eps_space")),
]


def fig_rescue(df):
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ends = []
    for lab, ck, ls, flt in RESCUE_SERIES:
        sub = df
        for k, v in flt.items():
            sub = sub[sub[k] == v]
        if sub.empty:
            continue
        g = sub.groupby("epoch")["in6"].agg(["mean", "std", "count"]).reset_index().sort_values("epoch")
        m, s = 100 * g["mean"], 100 * g["std"].fillna(0)
        ax.plot(g.epoch, m, ls, color=COLORS[ck], marker="o", markeredgecolor="white", markeredgewidth=1.2)
        ax.fill_between(g.epoch, m - s, m + s, color=COLORS[ck], alpha=0.10, linewidth=0)
        ax.lines[-1].set_label(lab)
    ax.set_xscale("log")
    ax.set_xlim(80, 13000)
    ax.set_ylim(0, 104)
    ax.axvspan(80, 1000, color=GRID, alpha=0.35, linewidth=0, zorder=0)
    ax.annotate("up to 1,000 epochs every mean-type model is near-useless — even with a skip",
                (115, 13), fontsize=8, color=INK2)
    ax.set_xlabel("training epochs (log)")
    ax.set_ylabel("samples within 6σ of a mode (%)")
    ax.set_title("Mean prediction is slow, not broken: everything catches up given time")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    return fig


def fig_copy_test(eps_err_working):
    """eps_err_working: dict bucket -> implied-noise error of the trained eps-model (the fair yardstick)."""
    with open(os.path.join(RES, "d_rescue_mu", "copy_test.json")) as fh:
        ct = json.load(fh)
    buckets = ["0-10", "10-50", "50-200", "200-500", "500-1000"]
    xs = np.arange(len(buckets))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    copy = [ct["default"][b] for b in buckets]
    work = [max(eps_err_working[b], 1e-4) for b in buckets]
    ax.bar(xs - w / 2, copy, width=w - 0.04, color=COLORS["mu"], label="error from copying the input alone (μ-network)")
    ax.bar(xs + w / 2, work, width=w - 0.04, color=COLORS["eps"], label="total error of the trained ε-model (works)")
    ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.4, linewidth=0, zorder=0)
    ax.annotate("low noise: here μ is ~97% a copy of the input", (-0.42, 1.2), fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xlim(-0.5, len(buckets) - 0.5)
    ax.set_xticks(xs, [f"t {b}" for b in buckets])
    ax.set_ylabel("implied-noise error (MSE, log)")
    ax.set_title("Where copying matters, it costs less error than a working model's total")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- one-pass mean + variance
ONEPASS_ROWS = [  # (display label, results subdir, name prefix, colour key)
    ("ε + variance — deterministic", "e_onepass", "a_eps_native", "eps"),
    ("ε + variance — VNN, trunk noise off", "e_onepass/vnn", "vnn_eps_native_trunkoff", "eps"),
    ("ε + variance — VNN, live noise", "e_onepass/vnn", "vnn_eps_native_trunkon", "eps"),
    ("μ − xₜ (skip) + variance — deterministic", "e_onepass", "e_mu_res_eps_space", "mu_res"),
    ("μ − xₜ (skip) + variance — VNN, trunk noise off", "e_onepass/vnn", "vnn_mu_res_eps_space_trunkoff", "mu_res"),
    ("μ − xₜ (skip) + variance — VNN, live noise", "e_onepass/vnn", "vnn_mu_res_eps_space_trunkon", "mu_res"),
    ("μ − A(t)xₜ (skip) + variance — deterministic", "e_onepass", "d_mu_skipA_eps_space", "mu_skipA"),
    ("μ + variance — deterministic", "e_onepass", "b_mu_eps_space", "mu"),
    ("μ + variance — VNN, trunk noise off", "e_onepass/vnn", "vnn_mu_eps_space_trunkoff", "mu"),
]


def onepass_table(epoch=3000):
    rows = []
    for lab, sub, prefix, ck in ONEPASS_ROWS:
        vals = []
        for r in load_runs(sub):
            if r["config"]["name"].rsplit("_s", 1)[0] != prefix:
                continue
            ev = [e for e in r["evals"] if e["epoch"] == epoch]
            if not ev:
                continue
            m = ev[0]["metrics"]
            lc = [p for p in r.get("loss_curve", []) if "var_ratio" in p]
            vals.append(dict(in6=m["in6"], modes=m["modes_covered"], mean_dist=m["mean_dist"], kld=m.get("kld", np.nan),
                             var_ratio=lc[-1]["var_ratio"] if lc else np.nan))
        if vals:
            d = pd.DataFrame(vals)
            rows.append(dict(design=lab, ck=ck, n=len(d), in6=d.in6.mean(), in6_sd=d.in6.std(), modes=d.modes.mean(),
                             mean_dist=d.mean_dist.mean(), kld=d.kld.mean(), var_ratio=d.var_ratio.mean()))
    return pd.DataFrame(rows)


def fig_onepass(tab):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ys = np.arange(len(tab))[::-1]
    for y, (_, r) in zip(ys, tab.iterrows()):
        ax.errorbar(100 * r.in6, y, xerr=100 * np.nan_to_num(r.in6_sd), fmt="o", color=COLORS[r.ck], capsize=3,
                    markersize=8, markeredgecolor="white", markeredgewidth=1.3)
        ax.annotate(f"{100 * r.in6:.1f}%", (100 * r.in6, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7.5, color=INK2)
    ax.set_yticks(ys, tab.design, fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_xlabel("samples within 6σ of a mode (%)  — 3,000 epochs, mean ± std over 3 seeds")
    ax.set_title("Mean and variance in one forward pass: which designs work")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_detection():
    """Preliminary: can the VNN's own uncertainty detect hallucinations? AUROC on the trunk-ON eps VNN."""
    items = [("Aithal et al.: trajectory variance (last 8 steps)", 0.975, 0.018, INK),
             ("VNN head spread, final steps (t < 8)", 0.889, 0.076, COLORS["eps"]),
             ("VNN head spread, t 8–50", 0.798, 0.042, COLORS["eps"]),
             ("VNN head spread, t 50–200", 0.500, 0.036, COLORS["eps"]),
             ("learned variance head (t < 8)", 0.474, 0.036, COLORS["mu_skipA"])]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    ys = np.arange(len(items))[::-1]
    for y, (lab, v, s, c) in zip(ys, items):
        ax.barh(y, v - 0.5, left=0.5, height=0.55, color=c, alpha=0.9 if c == INK else 0.85)
        ax.errorbar(v, y, xerr=s, fmt="none", ecolor=INK2, capsize=3, linewidth=1)
        ax.annotate(f"{v:.3f}", (v + s, y), textcoords="offset points", xytext=(5, 0), va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.annotate("chance", (0.5, ys[0] + 0.45), textcoords="offset points", xytext=(3, 0), fontsize=8, color=INK2)
    ax.set_yticks(ys, [it[0] for it in items], fontsize=8.5)
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("AUROC for flagging hallucinations  (1.0 = perfect, 0.5 = chance)")
    ax.set_title("Preliminary: the VNN's own uncertainty detects hallucinations — but less well than the baseline")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- mode shape (proper Gaussians?)
EXT_CHK = os.path.join(layout.ROOT, "external", "diffusion-model-hallucination", "gaussian_experiments", "chkpts")


def shape_stats(x, modes, s):
    """Width of each mode relative to the true component std, the share of samples within 1/2/3
    true sigmas of their mode centre (a 2-D Gaussian gives 39/86/99%), and per-mode occupancy."""
    x = np.asarray(x, dtype=np.float64)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1))
    near, r = d.argmin(1), d.min(1)
    keep = r < 6 * s
    rs = r[keep] / s
    width = np.mean([x[keep & (near == k)].std(0).mean() for k in range(len(modes))]) / s
    occ = np.bincount(near[keep], minlength=len(modes))
    return dict(width=width, w1=100 * (rs < 1).mean(), w2=100 * (rs < 2).mean(), w3=100 * (rs < 3).mean(),
                occ_min=int(occ.min()), occ_max=int(occ.max()), in6=100 * keep.mean(), radii=rs)


def shape_sources():
    """(model label, colour, linestyle, {epoch: [sample file paths]}) for gaussian8."""
    f = lambda *p: os.path.join(RES, *p)
    orig = {ep: [os.path.join(EXT_CHK, f"gaussian8_10000_g_1_e_{ep}_t1000_m128_nl3_blinear_seed1234_g8baseline",
                              "gen_dataset_0.npy")] for ep in [300, 1000, 3000, 10000]}
    det = {ep: [f("e3_params", f"eps_native_s{s}_e{ep}.npz") for s in range(5)] for ep in [300, 1000, 3000]}
    det[10000] = [f("e3_long", f"eps_native_s{s}_long_e10000.npz") for s in range(2)]
    live = {ep: [f("g25", f"g8_vnn_eps_var_live_s{s}_e{ep}.npz") for s in range(3)] for ep in [300, 1000, 3000]}
    live[10000] = [f("g8_long", f"g8long_vnn_eps_var_live_s{s}_e10000.npz") for s in range(3)]
    off = {ep: [f("e_onepass", "vnn", f"vnn_eps_native_trunkoff_s{s}_e{ep}.npz") for s in range(3)]
           for ep in [300, 1000, 3000]}
    off[10000] = [f("g8_long", f"g8long_vnn_eps_var_off_s{s}_e10000.npz") for s in range(3)]
    return [("original authors' model (ε, fixed variance)", INK2, "-", orig),
            ("deterministic ε, fixed variance (ours)", INK2, ":", det),
            ("VNN ε + variance, live noise", COLORS["eps"], "-", live),
            ("VNN ε + variance, trunk noise off", COLORS["eps"], "--", off)]


def _load(p):
    return np.load(p)["x"] if p.endswith(".npz") else np.load(p)


def shape_table(modes, s):
    rows = []
    for lab, _, _, eps in shape_sources():
        for ep, paths in sorted(eps.items()):
            st = [shape_stats(_load(p), modes, s) for p in paths if os.path.exists(p)]
            if st:
                rows.append(dict(model=lab, epochs=ep, n_seeds=len(st),
                                 **{k: np.mean([x[k] for x in st]) for k in ["width", "w1", "w2", "w3", "in6"]},
                                 width_sd=np.std([x["width"] for x in st]),
                                 occ_min=min(x["occ_min"] for x in st), occ_max=max(x["occ_max"] for x in st)))
    return pd.DataFrame(rows)


def fig_shape(tab, real, oracle_x, modes, s):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    for lab, col, ls, _ in shape_sources():
        sub = tab[tab.model == lab].sort_values("epochs")
        if len(sub):
            ax.errorbar(sub.epochs, sub.width, yerr=sub.width_sd, fmt=ls, color=col, marker="o", capsize=3,
                        markeredgecolor="white", markeredgewidth=1.1, label=lab)
    ax.axhline(1.0, color=INK, linewidth=1.2)
    ax.annotate("training data (a true Gaussian)", (300, 1.0), textcoords="offset points", xytext=(0, 5),
                fontsize=8, color=INK)
    w_or = shape_stats(oracle_x, modes, s)["width"]
    ax.axhline(w_or, color=INK2, linestyle=(0, (2, 2)), linewidth=1)
    ax.annotate(f"perfect model through this sampler ({w_or:.2f}×)", (300, w_or), textcoords="offset points",
                xytext=(0, -12), fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_ylim(0, 3.15)
    ax.set_xlabel("training epochs (log)"); ax.set_ylabel("mode width ÷ true width")
    ax.set_title("Modes narrow toward the true width with training")
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    rr = np.linspace(0, 6, 200)
    ax.plot(rr, 100 * (1 - np.exp(-rr ** 2 / 2)), color=INK, linestyle=(0, (4, 3)), linewidth=1.4,
            label="exact 2-D Gaussian")
    rd = np.sort(shape_stats(real, modes, s)["radii"])
    ax.plot(rd, 100 * np.arange(1, len(rd) + 1) / len(rd), color=GRID, linewidth=5, alpha=0.9,
            label="training data", zorder=0)
    for lab, col, ls, eps in shape_sources():
        ep = max(e for e, ps in eps.items() if any(os.path.exists(p) for p in ps))
        p = next(p for p in eps[ep] if os.path.exists(p))
        v = np.sort(shape_stats(_load(p), modes, s)["radii"])
        ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), ls, color=col, label=f"{lab.split(' (')[0]} — {ep} ep.")
    ax.set_xlim(0, 6); ax.set_ylim(0, 101)
    ax.set_xlabel("distance to the mode centre (units of the true σ)"); ax.set_ylabel("samples within this distance (%)")
    ax.set_title("Shape at the longest budget, against an exact Gaussian")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- gaussian25
G25_ROWS = [  # (display label, name prefix in results/g25, colour, linestyle)
    ("VNN ε + variance, live noise", "g25_vnn_eps_var_live", COLORS["eps"], "-"),
    ("VNN ε + variance, trunk noise off", "g25_vnn_eps_var_off", COLORS["eps"], "--"),
    ("VNN μ − xₜ (skip) + variance, live noise", "g25_vnn_mu_res_var_live", COLORS["mu_res"], "-"),
    ("deterministic ε + variance", "g25_det_eps_var", INK2, "--"),
    ("deterministic ε, fixed variance", "g25_det_eps", INK2, ":"),
    ("deterministic μ − xₜ (skip), fixed variance", "g25_det_mu_res", COLORS["mu_res"], ":"),
    ("deterministic μ, fixed variance", "g25_det_mu", COLORS["mu"], ":"),
]
G25_ORIG_LABEL = "original authors' model (ε, fixed variance)"


def g25_original_paths():
    """Gen-0 samples of every independently trained original gaussian25 model (each g_* directory trains
    its generation-0 model on real data; later generations are the recursive study and are ignored)."""
    out = []
    for d in sorted(glob.glob(os.path.join(EXT_CHK, "gaussian25_100000_g_*_e_10000_*"))):
        for f in ("gen_dataset_0_xgen.npy", "gen_dataset_0.npy"):
            if os.path.exists(os.path.join(d, f)):
                out.append(os.path.join(d, f)); break
    return out


def _g25_row(lab, xs, metr, modes, s):
    st = [shape_stats(x, modes, s) for x in xs]
    return dict(model=lab, n_seeds=len(xs), in6=100 * np.mean([m["in6"] for m in metr]),
                in6_sd=100 * np.std([m["in6"] for m in metr]), modes=np.mean([m["modes_covered"] for m in metr]),
                kld=np.mean([m["kld"] for m in metr]), kld_min=min(m["kld"] for m in metr),
                kld_max=max(m["kld"] for m in metr), width=np.mean([q["width"] for q in st]),
                **{k: np.mean([q[k] for q in st]) for k in ["w1", "w2", "w3"]})


def g25_table(real, modes, s, sigma, epoch=10000):
    """One row per design at `epoch` (seeds pooled); the original authors' models evaluated on 100k samples."""
    import core
    xs = [np.load(p)[:100000] for p in g25_original_paths()]
    rows = [_g25_row(G25_ORIG_LABEL, xs, [core.sample_metrics(x, modes, sigma, real=real) for x in xs], modes, s)]
    rows[0].update(epochs=10000, var_ratio=np.nan)
    for lab, prefix, _, _ in G25_ROWS:
        xs, metr, vr = [], [], []
        for r in load_runs("g25"):
            if r["config"]["name"].rsplit("_s", 1)[0] != prefix:
                continue
            ev = [e for e in r["evals"] if e["epoch"] == epoch]
            p = os.path.join(RES, "g25", f"{r['config']['name']}_e{epoch}.npz")
            if ev and os.path.exists(p):
                xs.append(np.load(p)["x"]); metr.append(ev[0]["metrics"])
                if "calib" in ev[0]:
                    vr.append(ev[0]["calib"]["0-10"]["model_ratio"])
        if xs:
            row = _g25_row(lab, xs, metr, modes, s)
            row.update(epochs=epoch, var_ratio=np.mean(vr) if vr else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def g25_curves():
    """kld and in-support vs epochs per design (mean, min, max over seeds)."""
    rows = []
    for lab, prefix, col, ls in G25_ROWS:
        for r in load_runs("g25"):
            if r["config"]["name"].rsplit("_s", 1)[0] == prefix:
                for e in r["evals"]:
                    rows.append(dict(model=lab, epochs=e["epoch"], kld=e["metrics"]["kld"], in6=100 * e["metrics"]["in6"]))
    return pd.DataFrame(rows)


def fig_g25(real, modes, sigma, epoch=10000, samples_only=False):
    """Top: one 10k-epoch sample set per design (seed 0) next to the data and the original model.
    Bottom: histogram-KL vs training epochs (omitted with samples_only=True)."""
    panels = [("training data", real), (G25_ORIG_LABEL.split(" (")[0], np.load(g25_original_paths()[0])[:100000])]
    for lab, prefix in [("VNN ε + variance, live noise", "g25_vnn_eps_var_live"),
                        ("VNN μ − xₜ (skip) + variance, live", "g25_vnn_mu_res_var_live"),
                        ("deterministic ε, fixed variance", "g25_det_eps"),
                        ("deterministic μ, fixed variance", "g25_det_mu")]:
        p = os.path.join(RES, "g25", f"{prefix}_s0_e{epoch}.npz")
        if os.path.exists(p):
            panels.append((lab, np.load(p)["x"]))
    if samples_only:
        fig = plt.figure(figsize=(3.0 * len(panels), 3.6))
        gs = fig.add_gridspec(1, len(panels))
    else:
        fig = plt.figure(figsize=(3.0 * len(panels), 7.4))
        gs = fig.add_gridspec(2, len(panels), height_ratios=[1, 1.05])
    rng = np.random.default_rng(0)
    for i, (lab, x) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        scatter_panel(ax, x[rng.choice(len(x), 30000, replace=False)], modes, sigma, lab, lim=1.75)
    if samples_only:
        fig.tight_layout()
        return fig
    ax = fig.add_subplot(gs[1, :])
    cur = g25_curves()
    for lab, _, col, ls in G25_ROWS:
        sub = cur[cur.model == lab]
        if not len(sub):
            continue
        g = sub.groupby("epochs").kld.agg(["mean", "min", "max"]).reset_index()
        ax.plot(g.epochs, g["mean"], ls, color=col, marker="o", markeredgecolor="white", label=lab)
        ax.fill_between(g.epochs, g["min"], g["max"], color=col, alpha=0.12, linewidth=0)
    xs = [np.load(p)[:100000] for p in g25_original_paths()]
    import core
    ok = [core.sample_metrics(x, modes, sigma, real=real)["kld"] for x in xs]
    ax.axhspan(min(ok), max(ok), color=INK, alpha=0.08, linewidth=0)
    ax.annotate(f"original authors' models at 10,000 epochs ({min(ok):.2f}–{max(ok):.2f}, {len(ok)} trainings)",
                (1000, min(ok)), textcoords="offset points", xytext=(2, -11), fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training epochs (log)"); ax.set_ylabel("histogram KL to the data (log; lower is better)")
    ax.set_title("Gaussian25: distance to the data distribution during training (band = range over 3 seeds)")
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- one-pass samples
def onepass_sample_rows():
    """(row label, colour key, dataset, {epoch: sample path}) — seed 0 of each one-pass mean + variance design."""
    f = lambda *p: os.path.join(RES, *p)
    g8 = lambda sub, name: {ep: f(sub, f"{name}_s0_e{ep}.npz") for ep in [300, 1000, 3000]}
    return [
        ("ε + σ², VNN live noise", "eps", "gaussian8", g8(os.path.join("e_onepass", "vnn"), "vnn_eps_native_trunkon")),
        ("μ + σ², deterministic", "mu", "gaussian8", g8("e_onepass", "b_mu_eps_space")),
        ("μ + σ², VNN noise off", "mu", "gaussian8", g8(os.path.join("e_onepass", "vnn"), "vnn_mu_eps_space_trunkoff")),
        ("μ−xₜ + σ², deterministic", "mu_res", "gaussian8", g8("e_onepass", "e_mu_res_eps_space")),
        ("μ−xₜ + σ², VNN noise off", "mu_res", "gaussian8", g8(os.path.join("e_onepass", "vnn"), "vnn_mu_res_eps_space_trunkoff")),
        ("μ−xₜ + σ², VNN live noise", "mu_res", "gaussian8", g8(os.path.join("e_onepass", "vnn"), "vnn_mu_res_eps_space_trunkon")),
        ("Gaussian25: μ−xₜ + σ²,\nVNN live noise", "mu_res", "gaussian25",
         {ep: f("g25", f"g25_vnn_mu_res_var_live_s0_e{ep}.npz") for ep in [1000, 3000, 10000]}),
        ("Gaussian25: ε + σ²,\nVNN live noise", "eps", "gaussian25",
         {ep: f("g25", f"g25_vnn_eps_var_live_s0_e{ep}.npz") for ep in [1000, 3000, 10000]}),
    ]


def fig_onepass_samples(data):
    """data: {dataset name: (modes, sigma)}. One row per design, three training budgets per row."""
    rows = onepass_sample_rows()
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.6, 2.15 * len(rows)), squeeze=False)
    for i, (lab, ck, ds, eps) in enumerate(rows):
        modes, sigma = data[ds]
        for j, (ep, p) in enumerate(sorted(eps.items())):
            ax = axes[i][j]
            if not os.path.exists(p):
                ax.set_axis_off(); continue
            x = np.load(p)["x"]
            if len(x) > 30000:
                x = x[np.random.default_rng(0).choice(len(x), 30000, replace=False)]
            scatter_panel(ax, x, modes, sigma, f"{ep:,} epochs")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8.5, color=INK, fontweight="bold")
                ax.add_patch(plt.Rectangle((-0.06, 0), 0.03, 1, transform=ax.transAxes, color=COLORS[ck], clip_on=False))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS["eps"], label="within 6σ of a mode (in-support)"),
                        Line2D([], [], marker="o", ls="", color=HALL, label="beyond 6σ")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.003))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


# ----------------------------------------------------------------------------- VB losses and the prior KL (7e, 7f)
VB_LOSSES = [  # (key, display label, marker, filled)
    ("eps_equiv", "ε-equivalent loss", "o", True),
    ("vb_fixed", "VB loss, fixed variance", "s", False),
    ("vb_head", "VB loss + KL variance head", "s", False),
    ("vb_full", "full VB bound (mean and variance together)", "^", False),
]
VB_FIXED_BASE = {"eps": "e3_params/eps_native", "x0": "e3_params/x0_eps_space", "mu": "e3_params/mu_eps_space",
                 "mu_res": "e3_params/mu_res_eps_space", "mu_skipA": "d_rescue_mu/mu_skipA_eps_space"}
VB_LV_BASE = {"eps": "e_onepass/a_eps_native", "x0": "e_vb/lv_eps_x0", "mu": "e_onepass/b_mu_eps_space",
              "mu_res": "e_onepass/e_mu_res_eps_space", "mu_skipA": "e_onepass/d_mu_skipA_eps_space"}
SPREAD_SCORES = {"x0_spread|t<8": "VNN spread of x̂₀, t < 8", "eps_spread|all": "VNN spread of ε̂, all steps",
                 "aithal_x0|t<8": "Aithal et al.: trajectory variance"}


def _json(p):
    with open(p) as fh:
        return json.load(fh)


def _seed_evals(prefix, epoch=3000, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        p = os.path.join(RES, f"{prefix}_s{s}.json")
        if os.path.exists(p):
            ev = [e for e in _json(p)["evals"] if e["epoch"] == epoch]
            if ev:
                out.append(ev[0])
    return out


def _seed_spread(prefix, seeds=(0, 1, 2)):
    d, b = os.path.dirname(prefix), os.path.basename(prefix)
    rs = []
    for s in seeds:
        p = os.path.join(RES, d, "spread", f"{b}_s{s}.json")
        if os.path.exists(p):
            rs += list(_json(p)["runs"].values())
    return rs


def _metric_row(evs):
    m = lambda f: (np.mean([f(e) for e in evs]), np.std([f(e) for e in evs])) if evs else (np.nan, np.nan)
    in6, in6_sd = m(lambda e: 100 * e["metrics"]["in6"])
    return dict(n=len(evs), in6=in6, in6_sd=in6_sd, modes=m(lambda e: e["metrics"]["modes_covered"])[0],
                kld=m(lambda e: e["metrics"]["kld"])[0], eps_err=m(lambda e: e["eps_err"]["0-10"])[0])


def _spread_row(rs):
    row = dict(hall=100 * np.mean([r["hall_rate"] for r in rs]) if rs else np.nan)
    for k in SPREAD_SCORES:
        a = [r["scores"][k]["auroc"] for r in rs]
        row[k], row[k + "_sd"] = (np.mean(a), np.std(a)) if a else (np.nan, np.nan)
    return row


def vb_table():
    """Deterministic network, all parameterisations: ε-equivalent baseline vs the VB losses (epoch 3000,
    plus in-support at epochs 300 and 1000 to show which runs are still converging)."""
    rows = []
    for p in ["eps", "x0", "mu", "mu_res", "mu_skipA"]:
        for var, key, prefix in [("fixed", "eps_equiv", VB_FIXED_BASE[p]), ("fixed", "vb_fixed", f"e_vb/vb_fixed_{p}"),
                                 ("learned", "eps_equiv", VB_LV_BASE[p]), ("learned", "vb_head", f"e_vb/lv_vb_{p}"),
                                 ("learned", "vb_full", f"e_vb/lv_vbfull_{p}")]:
            early = {f"in6_{ep}": _metric_row(_seed_evals(prefix, ep))["in6"] for ep in (300, 1000)}
            rows.append(dict(param=p, variance=var, loss=key, **early, **_metric_row(_seed_evals(prefix))))
    return pd.DataFrame(rows)


VNN_KL_LOSSES = [("eps_fixed", "eps_equiv", "fixed"), ("eps_hybrid", "eps_equiv", "learned"),
                 ("vb_fixed", "vb_fixed", "fixed"), ("vb_hybrid", "vb_head", "learned"), ("vbfull", "vb_full", "learned")]


def _vnn_prefix(loss, p, kl=None, sp=1.0):
    if loss == "eps_hybrid" and p == "eps" and not kl:
        return "e_onepass/vnn/vnn_eps_native_trunkon"
    tag = (f"_kl{kl:g}" if kl else "") + (f"_sp{sp:g}" if sp != 1.0 else "")
    return f"e_vnn_kl/vnn_{loss}_{p}{tag}"


def vnn_vb_table():
    """Live-noise VNN, ε and μ, every mean/variance loss, no prior: samples and spread AUROC."""
    rows = []
    for p in ["eps", "mu"]:
        for run, key, var in VNN_KL_LOSSES:
            pre = _vnn_prefix(run, p)
            rows.append(dict(param=p, variance=var, loss=key, **_metric_row(_seed_evals(pre)),
                             **_spread_row(_seed_spread(pre))))
    return pd.DataFrame(rows)


def prior_table():
    """Prior-KL sweep: every (loss, param, beta, sigma_p) with results on disk, plus beta = 0."""
    rows = []
    for run in ["eps_hybrid", "vbfull"]:
        for p in ["eps", "mu"]:
            for b in [0, 1e-4, 1e-3, 1e-2, 0.03, 0.1]:
                for sp in [0.3, 1.0, 3.0]:
                    if b == 0 and sp != 1.0:
                        continue
                    pre = _vnn_prefix(run, p, b, sp)
                    evs = _seed_evals(pre)
                    if evs:
                        rows.append(dict(loss=run, param=p, beta=b, prior_std=sp, **_metric_row(evs),
                                         **_spread_row(_seed_spread(pre))))
    return pd.DataFrame(rows)


def fig_vb(tab):
    """In-support % per parameterisation, ε-equivalent vs the VB losses, fixed and learned variance."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    params = ["eps", "x0", "mu", "mu_res", "mu_skipA"]
    for ax, var, title in [(axes[0], "fixed", "Fixed variance βₜ"),
                           (axes[1], "learned", "Learned variance (one pass)")]:
        keys = [k for k in VB_LOSSES if not tab[(tab.variance == var) & (tab.loss == k[0])].empty]
        offs = np.linspace(-0.22, 0.22, len(keys))
        for i, p in enumerate(params):
            for o, (k, lab, mk, filled) in zip(offs, keys):
                r = tab[(tab.param == p) & (tab.variance == var) & (tab.loss == k)].iloc[0]
                c = COLORS[p]
                ax.errorbar(i + o, r.in6, yerr=r.in6_sd, fmt=mk, color=c, markersize=7, capsize=2, linewidth=1,
                            markerfacecolor=c if filled else "white", markeredgewidth=1.5)
        ax.set_xticks(range(len(params)), [LABELS[p].split(" (")[0] for p in params])
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        handles = [plt.Line2D([], [], marker=mk, linestyle="none", color=INK2, markersize=7,
                              markerfacecolor=INK2 if filled else "white", markeredgewidth=1.5, label=lab)
                   for k, lab, mk, filled in keys]
        ax.legend(handles=handles, loc="lower left", fontsize=7.5)
    axes[0].set_ylabel("samples within 6σ of a mode (%)")
    fig.suptitle("At 3,000 epochs the VB losses help plain μ and slow the others down  (3 seeds)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


def fig_prior(tab, loss="eps_hybrid", param="eps"):
    """Prior-KL sweep on the ε VNN: spread AUROC and sample quality against the prior weight β."""
    t = tab[(tab.loss == loss) & (tab.param == param)]
    main = t[t.prior_std == 1.0].sort_values("beta")
    pos = lambda b: np.where(b == 0, 1e-5, b)  # β = 0 drawn at the left edge
    NUDGE = {0.3: 0.82, 3.0: 1.22}  # σ_p = 0.3 / 3 drawn just left / right of their β
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    for k, lab in SPREAD_SCORES.items():
        c, ls = (INK, "-") if k.startswith("aithal") else (COLORS["eps"], "-" if k.startswith("x0") else "--")
        ax.errorbar(pos(main.beta.values), main[k], yerr=main[k + "_sd"], color=c, linestyle=ls, marker="o",
                    capsize=2, linewidth=2, markersize=6, markeredgecolor="white", label=lab)
    for sp, mk in [(0.3, "v"), (3.0, "^")]:
        o = t[t.prior_std == sp]
        if not o.empty:
            ax.errorbar(o.beta * NUDGE[sp], o["x0_spread|t<8"], yerr=o["x0_spread|t<8_sd"], fmt=mk, color=COLORS["eps"],
                        markerfacecolor="white", markersize=8, markeredgewidth=1.5, capsize=2, linewidth=1,
                        label=f"x̂₀ spread, σ_p = {sp:g}")
    ax.axhline(0.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_ylabel("AUROC for flagging hallucinations")
    ax.set_title("Hallucination detection")
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1, 0.08))
    ax2 = axes[1]
    ax2.errorbar(pos(main.beta.values), main.in6, yerr=main.in6_sd, color=COLORS["eps"], marker="o", capsize=2,
                 markeredgecolor="white", label="σ_p = 1")
    for sp, mk in [(0.3, "v"), (3.0, "^")]:
        o = t[t.prior_std == sp]
        if not o.empty:
            ax2.errorbar(o.beta * NUDGE[sp], o.in6, yerr=o.in6_sd, fmt=mk, color=COLORS["eps"], markerfacecolor="white",
                         markersize=8, markeredgewidth=1.5, capsize=2, linewidth=1, label=f"σ_p = {sp:g}")
    ax2.set_ylabel("samples within 6σ of a mode (%)")
    ax2.set_title("Sample quality")
    ax2.legend(fontsize=7.5, loc="lower left")
    for a in axes:
        a.set_xscale("log")
        ticks = sorted(set(pos(main.beta.values)))
        a.set_xticks(ticks, ["0" if x == 1e-5 else f"{x:g}" for x in ticks])
        a.minorticks_off()
        a.set_xlabel("prior weight β_KL")
    fig.suptitle("ε VNN (live noise, ε-equivalent loss + KL variance head), 3,000 epochs, selection seeds 0–2",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


VB_COLS = [("eps_equiv", "fixed", "ε-equiv.\nfixed var"), ("vb_fixed", "fixed", "VB loss\nfixed var"),
           ("eps_equiv", "learned", "ε-equiv.\n+ KL head"), ("vb_head", "learned", "VB loss\n+ KL head"),
           ("vb_full", "learned", "full VB\nbound")]


def vb_sample_rows(epoch=3000):
    """Deterministic network: one row per parameterisation, one column per loss (seed 0)."""
    pre = {("eps_equiv", "fixed"): lambda p: VB_FIXED_BASE[p], ("vb_fixed", "fixed"): lambda p: f"e_vb/vb_fixed_{p}",
           ("eps_equiv", "learned"): lambda p: VB_LV_BASE[p], ("vb_head", "learned"): lambda p: f"e_vb/lv_vb_{p}",
           ("vb_full", "learned"): lambda p: f"e_vb/lv_vbfull_{p}"}
    return [(LABELS[p].split(" (")[0], p, [(t, os.path.join(RES, f"{pre[(k, v)](p)}_s0_e{epoch}.npz"))
                                           for k, v, t in VB_COLS])
            for p in ["eps", "x0", "mu", "mu_res", "mu_skipA"]]


def vnn_vb_sample_rows(epoch=3000):
    """Live-noise VNN: ε and μ rows, one column per loss (seed 0)."""
    run = {("eps_equiv", "fixed"): "eps_fixed", ("vb_fixed", "fixed"): "vb_fixed", ("eps_equiv", "learned"): "eps_hybrid",
           ("vb_head", "learned"): "vb_hybrid", ("vb_full", "learned"): "vbfull"}
    return [(f"VNN, {LABELS[p].split(' (')[0]}", p,
             [(t, os.path.join(RES, f"{_vnn_prefix(run[(k, v)], p)}_s0_e{epoch}.npz")) for k, v, t in VB_COLS])
            for p in ["eps", "mu"]]


def prior_sample_rows(tab, epoch=3000):
    """ε VNN, ε-equivalent + KL head: one row per σ_p, one column per β (seed 0)."""
    t = tab[(tab.loss == "eps_hybrid") & (tab.param == "eps")]
    rows = []
    for sp in sorted(t.prior_std.unique()):
        bs = sorted(t[t.prior_std == sp].beta)
        if sp != 1.0:
            bs = [0.0] + bs
        rows.append((f"σ_p = {sp:g}", "eps", [(f"β = {b:g}", os.path.join(RES, f"{_vnn_prefix('eps_hybrid', 'eps', b, sp if b else 1.0)}_s0_e{epoch}.npz"))
                                              for b in bs]))
    return rows


def fig_sample_table(rows, modes, sigma, title, size=1.9, titles_once=False):
    """rows: (row label, colour key, [(column title, npz path)]). Missing files leave a blank panel."""
    ncol = max(len(r[2]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(size * ncol + 0.6, size * len(rows) + 0.7), squeeze=False)
    for i, (lab, ck, cols) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i][j]
            if j >= len(cols) or not os.path.exists(cols[j][1]):
                ax.set_axis_off(); continue
            scatter_panel(ax, np.load(cols[j][1])["x"], modes, sigma, cols[j][0] if i == 0 or not titles_once else "")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8.5, color=INK, fontweight="bold")
                ax.add_patch(plt.Rectangle((-0.06, 0), 0.03, 1, transform=ax.transAxes, color=COLORS[ck], clip_on=False))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS["eps"], label="within 6σ of a mode (in-support)"),
                        Line2D([], [], marker="o", ls="", color=HALL, label="beyond 6σ")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.003))
    fig.suptitle(title, fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.subplots_adjust(hspace=0.12)
    return fig


def fig_vnn_vb(tab):
    """Live-noise VNN: in-support % and spread AUROC for every mean/variance loss (no prior)."""
    names = {k: lab for k, lab, _, _ in VB_LOSSES}
    t = tab.assign(label=[f"{names[l]}" + (" (fixed var)" if v == "fixed" and l == "eps_equiv" else
                                           " (+ KL head)" if l == "eps_equiv" else "")
                          for l, v in zip(tab.loss, tab.variance)])
    order = list(dict.fromkeys(t.label))
    ys = {lab: i for i, lab in enumerate(order[::-1])}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for p, dy in [("eps", 0.12), ("mu", -0.12)]:
        d = t[t.param == p]
        y = np.array([ys[l] for l in d.label]) + dy
        axes[0].errorbar(d.in6, y, xerr=d.in6_sd, fmt="o", color=COLORS[p], capsize=2, markersize=7,
                         markeredgecolor="white", label=LABELS[p].split(" (")[0] + " VNN")
        axes[1].errorbar(d["x0_spread|t<8"], y, xerr=d["x0_spread|t<8_sd"], fmt="o", color=COLORS[p], capsize=2,
                         markersize=7, markeredgecolor="white", label=f"{LABELS[p].split(' (')[0]}: VNN spread")
        axes[1].plot(d["aithal_x0|t<8"], y, "D", color=INK, markerfacecolor="white", markersize=6, markeredgewidth=1.3,
                     label="Aithal et al. (same models)" if p == "eps" else None)
    axes[0].set_yticks(list(ys.values()), list(ys.keys()), fontsize=8.5)
    axes[0].set_xlim(0, 105); axes[0].set_xlabel("samples within 6σ of a mode (%)")
    axes[0].set_title("Sample quality"); axes[0].legend(fontsize=7.5, loc="lower left")
    axes[1].axvline(0.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
    axes[1].set_xlim(0.4, 1.02); axes[1].set_xlabel("AUROC for flagging hallucinations (x̂₀ spread, t < 8)")
    axes[1].set_title("Uncertainty signal")
    axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    for a in axes:
        a.grid(axis="y", visible=False)
    fig.suptitle("VNN with live noise under each loss, no prior  (3,000 epochs, 3 seeds)", fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- fresh seeds and 10,000 epochs
VB10K_ARMS = [("eps_fixed", "fixed", "eps_equiv"), ("vb_fixed", "fixed", "vb_fixed"), ("lv_eps", "learned", "eps_equiv"),
              ("lv_vb", "learned", "vb_head"), ("lv_vbfull", "learned", "vb_full")]
VB10K_EPOCHS = [300, 1000, 3000, 6000, 10000]
LOSS_COLORS = {"eps_equiv": INK, "vb_fixed": "#2a78d6", "vb_head": "#eb6834", "vb_full": "#1baf7a"}
FRESH = tuple(range(10, 15))


def vb10k_table():
    """exp_vb_10k: every parameterisation and loss, in-support at each epoch and the other metrics at 10,000."""
    rows = []
    for p in ["eps", "x0", "mu", "mu_res", "mu_skipA"]:
        for arm, var, key in VB10K_ARMS:
            pre = f"e_vb_10k/{arm}_{p}"
            traj = {f"in6_{ep}": _metric_row(_seed_evals(pre, ep))["in6"] for ep in VB10K_EPOCHS}
            rows.append(dict(param=p, variance=var, loss=key, **traj, **_metric_row(_seed_evals(pre, 10000))))
    return pd.DataFrame(rows)


def fig_vb10k(tab):
    """In-support % against training epochs, one panel per parameterisation, one line per loss."""
    params = ["eps", "x0", "mu", "mu_res", "mu_skipA"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    labs = {k: lab for k, lab, _, _ in VB_LOSSES}
    mks = {k: mk for k, _, mk, _ in VB_LOSSES}
    for ax, p in zip(axes, params):
        for _, r in tab[tab.param == p].iterrows():
            y = [r[f"in6_{ep}"] for ep in VB10K_EPOCHS]
            ax.plot(VB10K_EPOCHS, y, color=LOSS_COLORS[r.loss], marker=mks[r.loss], markersize=5,
                    linestyle="-" if r.variance == "fixed" else "--", linewidth=1.6,
                    markerfacecolor=LOSS_COLORS[r.loss] if r.variance == "fixed" else "white")
        ax.set_xscale("log")
        ax.set_xticks(VB10K_EPOCHS, ["300", "1k", "3k", "6k", "10k"])
        ax.minorticks_off()
        ax.set_title(LABELS[p].split(" (")[0], color=COLORS[p], fontweight="bold")
        ax.set_xlabel("epochs")
        ax.set_ylim(0, 103)
    axes[0].set_ylabel("samples within 6σ of a mode (%)")
    handles = [plt.Line2D([], [], color=LOSS_COLORS[k], marker=mks[k], label=labs[k]) for k in LOSS_COLORS] + \
              [plt.Line2D([], [], color=INK2, linestyle="-", label="fixed variance"),
               plt.Line2D([], [], color=INK2, linestyle="--", label="learned variance (KL head or full bound)")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Every loss converges by 10,000 epochs. VB is slower except for plain μ  (3 seeds)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def _hall_count(rs):
    return sum(r["n_hall"] for r in rs)


def confirm_table():
    """exp_vnn_kl confirm: ε VNN, ε-equivalent + KL head, on fresh seeds 10–14 at 3,000 epochs."""
    import exp_vnn_kl as E
    rows = []
    for b, sp in [(0, 1.0)] + sorted(E.CONFIRM, key=lambda x: (x[1], x[0])):
        pre = f"e_vnn_kl/vnn_eps_hybrid_eps" + (f"_kl{b:g}" if b else "") + (f"_sp{sp:g}" if sp != 1.0 else "")
        rs = _seed_spread(pre, FRESH)
        rows.append(dict(beta=b, prior_std=sp if b else np.nan, best=(b, sp) == E.CONFIRM_BEST,
                         **_metric_row(_seed_evals(pre, 3000, FRESH)), **_spread_row(rs), n_hall=_hall_count(rs)))
    return pd.DataFrame(rows)


def long_table():
    """exp_vnn_kl long: no prior, the pre-selected prior and σ_p = 1 on seeds 10–14, at 3,000 and 10,000 epochs."""
    import exp_vnn_kl as E
    rows = []
    for lab, tag in [("no prior", ""), ("σ_p = 0.3, β = 0.01", "_kl0.01_sp0.3"), ("σ_p = 1, β = 0.01", "_kl0.01")]:
        for ep, d in [(3000, "e_vnn_kl"), (10000, os.path.basename(E.LONG_OUT))]:
            pre = f"{d}/vnn_eps_hybrid_eps{tag}"
            rs = _seed_spread(pre, FRESH)
            rows.append(dict(setting=lab, epochs=ep, **_metric_row(_seed_evals(pre, ep, FRESH)), **_spread_row(rs),
                             n_hall=_hall_count(rs)))
    return pd.DataFrame(rows)


def _seed_aurocs(prefix, key):
    return [np.mean([r["scores"][key]["auroc"] for r in _seed_spread(prefix, (s,))]) for s in FRESH]


def fig_confirm(ct):
    """Fresh seeds: AUROC over the finer (σ_p, β) grid, and per-seed AUROC at 3,000 and 10,000 epochs."""
    import exp_vnn_kl as E
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    g = ct[ct.beta > 0]
    g = g[g.prior_std < 1]
    sps, bs = sorted(g.prior_std.unique()), sorted(g.beta.unique())
    M = np.array([[g[(g.prior_std == sp) & (g.beta == b)]["x0_spread|t<8"].iloc[0] for b in bs] for sp in sps])
    SD = np.array([[g[(g.prior_std == sp) & (g.beta == b)]["x0_spread|t<8_sd"].iloc[0] for b in bs] for sp in sps])
    im = ax.imshow(M, cmap="Blues", vmin=0.78, vmax=0.95, aspect="auto")
    for i, sp in enumerate(sps):
        for j, b in enumerate(bs):
            star = " ★" if (b, sp) == E.CONFIRM_BEST else ""
            ax.text(j, i, f"{M[i, j]:.3f}{star}\n± {SD[i, j]:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if M[i, j] > 0.89 else INK)
    ax.set_xticks(range(len(bs)), [f"{b:g}" for b in bs])
    ax.set_yticks(range(len(sps)), [f"{sp:g}" for sp in sps])
    ax.set_xlabel("prior weight β_KL")
    ax.set_ylabel("prior scale σ_p")
    ax.grid(False)
    base = ct[ct.beta == 0].iloc[0]
    sp1 = ct[(ct.beta == 0.01) & (ct.prior_std == 1.0)].iloc[0]
    ax.set_title(f"AUROC of x̂₀ spread, 3,000 epochs\n(no prior {base['x0_spread|t<8']:.3f}, "
                 f"σ_p = 1, β = 0.01 {sp1['x0_spread|t<8']:.3f})", fontsize=9.5)
    ax = axes[1]
    runs = [("no prior", "vnn_eps_hybrid_eps", "o"), ("σ_p = 0.3, β = 0.01 ★", "vnn_eps_hybrid_eps_kl0.01_sp0.3", "s"),
            ("σ_p = 1, β = 0.01", "vnn_eps_hybrid_eps_kl0.01", "^")]
    xs = {3000: 0, 10000: 1}
    for k, (lab, name, mk) in enumerate(runs):
        for ep, d in [(3000, "e_vnn_kl"), (10000, os.path.basename(E.LONG_OUT))]:
            x0 = _seed_aurocs(f"{d}/{name}", "x0_spread|t<8")
            ai = _seed_aurocs(f"{d}/{name}", "aithal_x0|t<8")
            xpos = xs[ep] * 4 + k
            ax.scatter(np.full(5, xpos - 0.15), x0, color=COLORS["eps"], marker=mk, s=28, zorder=3,
                       label="VNN x̂₀ spread" if (k, ep) == (0, 3000) else None)
            ax.scatter(np.full(5, xpos + 0.15), ai, color=INK, marker=mk, s=28, facecolors="white", zorder=3,
                       label="Aithal et al.: trajectory variance" if (k, ep) == (0, 3000) else None)
            for a, b in zip(x0, ai):
                ax.plot([xpos - 0.15, xpos + 0.15], [a, b], color=GRID, linewidth=1, zorder=1)
    ax.set_xticks([0, 1, 2, 4, 5, 6], [r[0].replace(" ★", "★").replace(", ", "\n") for r in runs] * 2, fontsize=7.5)
    for x, t in [(1, "3,000 epochs"), (5, "10,000 epochs")]:
        ax.text(x, 0.675, t, ha="center", fontsize=9, fontweight="bold", color=INK2)
    ax.set_ylim(0.66, 1.01)
    ax.set_ylabel("AUROC for flagging hallucinations")
    ax.set_title("Per seed (seeds 10–14), each pair joined by a line", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.suptitle("Fresh-seed confirmation: ε VNN, ε-equivalent loss + KL variance head", fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


def vb10k_sample_rows():
    """exp_vb_10k at 10,000 epochs: one row per parameterisation, one column per loss (seed 0)."""
    arm = {(key, var): a for a, var, key in VB10K_ARMS}
    return [(LABELS[p].split(" (")[0], p, [(t, os.path.join(RES, f"e_vb_10k/{arm[(k, v)]}_{p}_s0_e10000.npz"))
                                           for k, v, t in VB_COLS])
            for p in ["eps", "x0", "mu", "mu_res", "mu_skipA"]]


def long_sample_rows(seed=10):
    """ε VNN on a fresh seed: no prior and the two priors, at 3,000 and 10,000 epochs."""
    import exp_vnn_kl as E
    cols = [("no prior", ""), ("σ_p = 0.3, β = 0.01 ★", "_kl0.01_sp0.3"), ("σ_p = 1, β = 0.01", "_kl0.01")]
    return [(f"{ep:,} epochs", "eps", [(lab, os.path.join(RES, d, f"vnn_eps_hybrid_eps{tag}_s{seed}_e{ep}.npz"))
                                       for lab, tag in cols])
            for ep, d in [(3000, "e_vnn_kl"), (10000, os.path.basename(E.LONG_OUT))]]


G25_SETTINGS = [("no prior", "", COLORS["eps"], "o"), ("σ_p = 0.3, β = 0.01 ★", "_kl0.01_sp0.3", COLORS["mu"], "s"),
                ("σ_p = 1, β = 0.01", "_kl0.01", "#999999", "^")]


def _g25_spread(tag, ep, seeds=range(5)):
    """Spread runs of exp_g25_prior per seed. The final (10,000-epoch) model has no epoch suffix."""
    suf = "" if ep == 10000 else f"_e{ep}"
    out = {}
    for s in seeds:
        p = os.path.join(RES, "e_g25_prior", "spread", f"g25_vnn_eps_hybrid{tag}_s{s}{suf}.json")
        if os.path.exists(p):
            out[s] = list(_json(p)["runs"].values())
    return out


def g25_table():
    """exp_g25_prior: ε VNN (ε-equivalent + KL head) on Gaussian25, no prior and two priors, at 3,000 and 10,000 epochs."""
    rows = []
    for lab, tag, _, _ in G25_SETTINGS:
        for ep in (3000, 10000):
            sp = _g25_spread(tag, ep)
            rs = [r for v in sp.values() for r in v]
            rows.append(dict(setting=lab, epochs=ep, **_metric_row(_seed_evals(f"e_g25_prior/g25_vnn_eps_hybrid{tag}", ep, list(sp))),
                             **_spread_row(rs), n_hall=_hall_count(rs)))
    return pd.DataFrame(rows)


def fig_g25():
    """Per-seed AUROC of the VNN x̂₀ spread against trajectory variance, at 3,000 and 10,000 epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, ep in zip(axes, (3000, 10000)):
        for lab, tag, col, mk in G25_SETTINGS:
            sp = _g25_spread(tag, ep)
            pts = np.array([[np.mean([r["scores"][k]["auroc"] for r in v]) for k in ("aithal_x0|t<8", "x0_spread|t<8")]
                            for v in sp.values()])
            ax.scatter(pts[:, 0], pts[:, 1], color=col, marker=mk, s=40, edgecolor="white", linewidth=0.8, zorder=3,
                       label=f"{lab} ({len(pts)} seeds)")
        ax.plot([0.9, 1], [0.9, 1], ls="--", color=GRID, lw=1, zorder=1)
        ax.set_xlim(0.92, 1.0); ax.set_ylim(0.92, 1.0); ax.set_aspect("equal")
        ax.set_xlabel("Aithal et al.: trajectory variance AUROC")
        ax.set_ylabel("VNN x̂₀ spread AUROC")
        ax.set_title(f"{ep:,} epochs", fontsize=10)
        ax.text(0.97, 0.03, "above the line:\nVNN spread better", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=INK2)
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("Gaussian25: hallucination detection per seed (each point averages 2 sampling runs)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


def g25_sample_rows(seed=0):
    """ε VNN on Gaussian25: no prior and the two priors, at 3,000 and 10,000 epochs."""
    return [(f"{ep:,} epochs", "eps", [(lab, os.path.join(RES, "e_g25_prior", f"g25_vnn_eps_hybrid{tag}_s{seed}_e{ep}.npz"))
                                       for lab, tag, _, _ in G25_SETTINGS])
            for ep in (3000, 10000)]
