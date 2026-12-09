"""Figures for REPORT.md (reads stats.json, steps.json, joint.json, feats.json)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
d = json.load(open("stats.json")); steps = json.load(open("steps.json")); J = json.load(open("joint.json")); F = json.load(open("feats.json"))
ARMS = ["det_random", "det_hal", "det_spread", "mid_random", "mid_hal", "mid_spread"]
SEQ = ["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8", "#e6e6e6"][::-1]  # count 0 darkest? set below
COUNT_C = ["#191919", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # 0 shapes (blank) black, 1..4+ light->dark blue
BLUE, ORANGE = "#257de0", "#f47230"

# 1. distribution per generation, arms x seeds
fig, axs = plt.subplots(len(ARMS), 5, figsize=(12, 13), sharey=True)
for i, arm in enumerate(ARMS):
    for s in range(5):
        ax = axs[i, s]; k = f"{arm}_s{s}"
        gens = d["arms"].get(k, [])
        if arm == "det_spread" or len(gens) < 2:
            gens = gens if arm == "det_spread" else []
        bars = [d["train"]["dist"]] + [g["gen"] for g in gens]
        labs = ["train"] + [f"g{g}" for g in range(len(gens))]
        x = np.arange(len(bars)); bot = np.zeros(len(bars))
        for c in range(5):
            v = np.array([b[c] for b in bars]) * 100
            ax.bar(x, v, bottom=bot, color=COUNT_C[c], width=0.8, edgecolor="white", linewidth=1, label=["0 (blank)", "1", "2", "3", "4+"][c])
            bot += v
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7); ax.grid(axis="x", visible=False)
        if not gens: ax.text(0.5, 0.5, "no run", transform=ax.transAxes, ha="center", color="#666666")
        if i == 0: ax.set_title(f"seed {s}")
        if s == 0: ax.set_ylabel(f"{arm}\n% of generated images")
axs[0, 4].legend(title="shapes per image", fontsize=7, title_fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle("Shape-count distribution of the generated set per generation (pixel counter, blank = no contour)", y=0.995)
fig.tight_layout(); fig.savefig("fig1_count_dist.png", dpi=130); plt.close(fig)

# 2. mean shape count and blank rate trajectories
fig, axs = plt.subplots(2, 5, figsize=(13, 5.5), sharey="row")
for j, arm in enumerate(["det_random", "det_hal", "mid_random", "mid_hal", "mid_spread"]):
    for s in range(5):
        g = d["arms"].get(f"{arm}_s{s}", [])
        if len(g) < 2: continue
        c = BLUE if arm.startswith("det") else ORANGE
        axs[0, j].plot(range(5), [x["gen_mean"] for x in g], color=c, lw=1.5, marker="o", ms=3, alpha=0.85)
        axs[0, j].annotate(f"s{s}", (4, g[-1]["gen_mean"]), xytext=(3, 0), textcoords="offset points", fontsize=7, color="#666666")
        axs[1, j].plot(range(5), [100 * x["blank"] for x in g], color=c, lw=1.5, marker="o", ms=3, alpha=0.85)
        axs[1, j].annotate(f"s{s}", (4, 100 * g[-1]["blank"]), xytext=(3, 0), textcoords="offset points", fontsize=7, color="#666666")
    axs[0, j].axhline(d["train"]["mean"], color="#666666", ls="--", lw=1); axs[0, j].set_title(arm)
    axs[1, j].set_xlabel("generation")
axs[0, 0].set_ylabel("mean shapes per image\n(dashed = training set)"); axs[1, 0].set_ylabel("blank images (%)")
fig.tight_layout(); fig.savefig("fig2_trajectories.png", dpi=130); plt.close(fig)

# 3. selection step vs model step
fams = ["det_random", "det_hal", "mid_random", "mid_hal", "mid_spread"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, (ks, km, sc, lab) in zip(axs, [("sel_mean", "model_mean", 1, "change in mean shapes per image per generation"),
                                       ("sel_blank", "model_blank", 100, "change in blank rate per generation (points)")]):
    x = np.arange(len(fams))
    for off, key, col, name in [(-0.18, ks, "#9c9c9c", "selection step (kept g minus generated g)"), (0.18, km, ORANGE, "model step (generated g+1 minus kept g)")]:
        v = [np.array([r[key] for r in steps if r["arm"] == f and r["g"] >= 0]) * sc for f in fams]
        m = [a.mean() for a in v]; se = [a.std(ddof=1) / np.sqrt(len(a)) for a in v]
        ax.bar(x + off, m, 0.34, color=col, label=name, yerr=se, capsize=3, error_kw=dict(ecolor="#666666", lw=1))
        for xi, a in zip(x, v): ax.scatter(np.full(len(a), xi + off) + np.random.default_rng(0).uniform(-0.08, 0.08, len(a)), a, s=6, color="#191919", zorder=3)
    ax.axhline(0, color="#666666", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(fams); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
axs[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Where the drift happens: filter selection against retraining and sampling (bars = mean +- s.e. over seed x generation, dots = single steps)", fontsize=9)
fig.tight_layout(); fig.savefig("fig3_selection_vs_model_step.png", dpi=130); plt.close(fig)

# 4. transfer maps
mT = d["train"]["mean"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
for fam, col, arms in [("det (random, hal)", BLUE, ["det_random", "det_hal"]), ("VNN (random, hal, spread)", ORANGE, ["mid_random", "mid_hal", "mid_spread"])]:
    r = [x for x in steps if x["arm"] in arms and x["g"] >= 0]
    for ax, kx, ky, sc in [(axs[0], "kept_mean", "next_mean", 1), (axs[1], "kept_blank", "next_blank", 100)]:
        X = np.array([q[kx] for q in r]) * sc; Y = np.array([q[ky] for q in r]) * sc
        mk = [("s" if q["arm"].endswith("spread") else "o") for q in r]
        for xm, ym, m in zip(X, Y, mk): ax.scatter(xm, ym, color=col, s=22 if m == "s" else 16, marker=m, alpha=0.8, edgecolor="white", linewidth=0.5)
        a, b = np.polyfit(X, Y, 1); xx = np.linspace(X.min(), X.max(), 10)
        ax.plot(xx, a * xx + b, color=col, lw=2, label=f"{fam}: next = {a:.2f} x kept {'+' if b >= 0 else '-'} {abs(b):.3g}")
for ax, lo, hi, lab in [(axs[0], 0.6, 3.3, "mean shapes per image"), (axs[1], 0, 40, "blank images (%)")]:
    ax.plot([lo, hi], [lo, hi], color="#9c9c9c", ls=":", lw=1); ax.set_xlabel(f"kept set at generation g: {lab}"); ax.set_ylabel(f"generated at g+1: {lab}")
    ax.legend(fontsize=7, loc="upper left")
axs[0].axvline(mT, color="#666666", ls="--", lw=0.8); axs[0].axhline(mT, color="#666666", ls="--", lw=0.8)
fig.suptitle("Transfer map of one retraining step (squares = spread arm). Dotted = faithful copy, dashed = training set", fontsize=9)
fig.tight_layout(); fig.savefig("fig4_transfer_map.png", dpi=130); plt.close(fig)

# 5. blank vs independence prediction
fig, ax = plt.subplots(figsize=(5, 4.2))
for k, v in J.items():
    if k == "train": continue
    col = BLUE if k.startswith("det") else ORANGE
    ax.scatter([100 * x["indep"] for x in v], [100 * x["blank"] for x in v], color=col, s=14, alpha=0.8, edgecolor="white", linewidth=0.5)
ax.scatter([100 * J["train"]["indep"]], [0], color="#191919", marker="*", s=80, label="training set")
ax.scatter([], [], color=BLUE, s=14, label="det generations"); ax.scatter([], [], color=ORANGE, s=14, label="VNN generations")
ax.plot([0, 45], [0, 45], color="#9c9c9c", ls=":", lw=1)
ax.set_xlabel("prod_i (1 - presence of shape type i), %"); ax.set_ylabel("blank images, %"); ax.legend(fontsize=7)
ax.set_title("Blank rate follows the per-type presence on one curve", fontsize=9)
fig.tight_layout(); fig.savefig("fig5_blank_vs_presence.png", dpi=130); plt.close(fig)

# 6. presence per type for spread arms
fig, axs = plt.subplots(1, 5, figsize=(13, 3), sharey=True)
TC = ["#257de0", "#f47230", "#00b894"]
for s in range(5):
    v = F.get(f"mid_spread_s{s}")
    if not v: continue
    for t, nm in enumerate(["triangle (left column)", "square (middle)", "pentagon (right)"]):
        axs[s].plot(range(5), [x["pres"][t] for x in v], color=TC[t], marker="o", ms=3, lw=1.8, label=nm)
    axs[s].axhline(0.57, color="#666666", ls="--", lw=0.8); axs[s].set_title(f"mid_spread seed {s}"); axs[s].set_xlabel("generation")
axs[0].set_ylabel("share of images containing type"); axs[4].legend(fontsize=7)
fig.tight_layout(); fig.savefig("fig6_type_presence_spread.png", dpi=130); plt.close(fig)
print("ok")
