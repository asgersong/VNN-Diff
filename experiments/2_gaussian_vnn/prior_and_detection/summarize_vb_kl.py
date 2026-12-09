"""Summarise the VB / prior-KL investigations against their eps-equivalent baselines.
Sample metrics at epoch 3000, mean ± std over 3 seeds. Spread AUROC (VNN, trunk on)
over 3 model seeds x 2 sampling seeds. Writes results/vb_kl_summary.md and prints it.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os

import numpy as np

HERE = layout.workdir("param_study")
R = os.path.join(HERE, "results")
EP = 3000
SEEDS = [0, 1, 2]
PARAMS = ["eps", "x0", "mu", "mu_res", "mu_skipA"]
SPREAD_KEYS = ["eps_spread|all", "x0_spread|t<8", "aithal_x0|t<8"]

# fixed variance: eps-equivalent baseline vs VB-fixed
FIXED_BASE = {"eps": "e3_params/eps_native", "x0": "e3_params/x0_eps_space", "mu": "e3_params/mu_eps_space",
              "mu_res": "e3_params/mu_res_eps_space", "mu_skipA": "d_rescue_mu/mu_skipA_eps_space"}
# learned variance: eps-equivalent + hybrid KL head baseline vs VB + head vs VB-full
LV_BASE = {"eps": "e_onepass/a_eps_native", "x0": "e_vb/lv_eps_x0", "mu": "e_onepass/b_mu_eps_space",
           "mu_res": "e_onepass/e_mu_res_eps_space", "mu_skipA": "e_onepass/d_mu_skipA_eps_space"}


def runs(prefix, seeds=SEEDS):
    fs = [os.path.join(R, f"{prefix}_s{s}.json") for s in seeds]
    fs = [f for f in fs if os.path.exists(f)]
    out = []
    for f in sorted(fs):
        ev = [e for e in json.load(open(f))["evals"] if e["epoch"] == EP]
        if ev:
            out.append(ev[0])
    return out


def ms(xs, fmt="{:.2f}"):
    if not xs:
        return "–"
    return (fmt + " ± " + fmt).format(np.mean(xs), np.std(xs))


def row(label, evs):
    if not evs:
        return f"| {label} | – | – | – | – | – |"
    return (f"| {label} | {len(evs)} | {ms([100 * e['metrics']['in6'] for e in evs], '{:.1f}')} | "
            f"{ms([e['metrics']['modes_covered'] for e in evs], '{:.1f}')} | "
            f"{ms([e['metrics']['kld'] for e in evs])} | {ms([e['eps_err']['0-10'] for e in evs], '{:.3f}')} |")


def spread(prefix, seeds=SEEDS):
    fs = [os.path.join(R, os.path.dirname(prefix), "spread", f"{os.path.basename(prefix)}_s{s}.json") for s in seeds]
    fs = [f for f in fs if os.path.exists(f)]
    rs = [r for f in fs for r in json.load(open(f))["runs"].values()]
    if not rs:
        return ["–"] * (len(SPREAD_KEYS) + 1)
    cells = [ms([100 * r["hall_rate"] for r in rs], "{:.2f}")]
    for k in SPREAD_KEYS:
        cells.append(ms([r["scores"][k]["auroc"] for r in rs], "{:.3f}"))
    return cells


HEAD = "| run | n | in-6σ % | modes /8 | KL | eps_err t 0–10 |\n|---|---|---|---|---|---|"
lines = [f"# VB and prior-KL investigations (Gaussian8, epoch {EP})", "",
         "## 1a. Fixed variance: ε-equivalent vs VB-fixed", ""]
for p in PARAMS:
    lines += [f"**{p}**", "", HEAD, row("ε-equivalent", runs(FIXED_BASE[p])),
              row("VB-fixed", runs(f"e_vb/vb_fixed_{p}")), ""]
lines += ["## 1b. Learned variance: ε-equivalent + KL head vs VB + KL head vs VB-full", ""]
for p in PARAMS:
    lines += [f"**{p}**", "", HEAD, row("ε-equiv + head", runs(LV_BASE[p])),
              row("VB + head", runs(f"e_vb/lv_vb_{p}")), row("VB-full", runs(f"e_vb/lv_vbfull_{p}")), ""]

VNN_LOSSES = ["eps_fixed", "eps_hybrid", "vb_fixed", "vb_hybrid", "vbfull"]
SHEAD = ("| run | n | in-6σ % | modes /8 | KL | eps_err t 0–10 | hall % | AUROC ε-spread all | "
         "AUROC x₀-spread t<8 | AUROC Aithal H |\n|---|---|---|---|---|---|---|---|---|---|")


def vnn_prefix(loss, p, kl=None):
    if loss == "eps_hybrid" and p == "eps" and not kl:
        return "e_onepass/vnn/vnn_eps_native_trunkon"
    tag = f"_kl{kl:g}" if kl else ""
    return f"e_vnn_kl/vnn_{loss}_{p}{tag}"


def srow(label, prefix, seeds=SEEDS):
    return row(label, runs(prefix, seeds)) + " " + " | ".join(spread(prefix, seeds)) + " |"


lines += ["## 2a. VNN (trunk on), prior_kl = 0", ""]
for p in ["eps", "mu"]:
    lines += [f"**{p}**", "", SHEAD] + [srow(l, vnn_prefix(l, p)) for l in VNN_LOSSES] + [""]

import exp_vnn_kl  # noqa: E402
lines += [f"## 2b. VNN prior-KL sweep (σ_p = {exp_vnn_kl.PRIOR_STD}, mode {exp_vnn_kl.PRIOR_MODE})", ""]
for p in ["eps", "mu"]:
    lines += [f"**{p}**", "", SHEAD]
    for l in exp_vnn_kl.STAGE2_LOSSES:
        lines.append(srow(f"{l}, β=0", vnn_prefix(l, p)))
        for b in exp_vnn_kl.PRIOR_KL:
            lines.append(srow(f"{l}, β={b:g}", vnn_prefix(l, p, b)))
    lines.append("")

lines += ["## 2c. Extended prior sweep, eps_hybrid / eps", "", SHEAD,
          srow("β=0", vnn_prefix("eps_hybrid", "eps"))]
for b, sp in sorted({(b, exp_vnn_kl.PRIOR_STD) for b in exp_vnn_kl.PRIOR_KL} | set(exp_vnn_kl.STAGE3),
                    key=lambda x: (x[1], x[0])):
    tag = "" if sp == exp_vnn_kl.PRIOR_STD else f"_sp{sp:g}"
    lines.append(srow(f"β={b:g}, σ_p={sp:g}", vnn_prefix("eps_hybrid", "eps", b) + tag))
lines.append("")

cs = exp_vnn_kl.CONFIRM_SEEDS
lines += [f"## 2d. Fresh-seed confirmation, eps_hybrid / eps, seeds {cs[0]}–{cs[-1]}", "",
          f"Pre-selected setting: β={exp_vnn_kl.CONFIRM_BEST[0]:g}, σ_p={exp_vnn_kl.CONFIRM_BEST[1]:g} (marked ★).", "",
          SHEAD, srow("β=0", "e_vnn_kl/vnn_eps_hybrid_eps", cs)]
for b, sp in sorted(exp_vnn_kl.CONFIRM, key=lambda x: (x[1], x[0])):
    tag = "" if sp == exp_vnn_kl.PRIOR_STD else f"_sp{sp:g}"
    star = " ★" if (b, sp) == exp_vnn_kl.CONFIRM_BEST else ""
    lines.append(srow(f"β={b:g}, σ_p={sp:g}{star}", vnn_prefix("eps_hybrid", "eps", b) + tag, cs))
lines.append("")

text = "\n".join(lines)
open(os.path.join(R, "vb_kl_summary.md"), "w").write(text)
print(text)
