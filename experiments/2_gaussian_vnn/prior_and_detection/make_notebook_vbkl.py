"""Builds vb_prior_study.ipynb, the supervisor follow-ups to parameterization_study.ipynb. Then execute it:
    jupyter nbconvert --to notebook --execute --inplace vb_prior_study.ipynb
Every number in the narrative is recomputed by the code cell above it from results/ on disk."""
import nbformat as nbf

import narrative_vbkl as N

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Variational-bound losses and a prior on the VNN's noise
### Follow-ups to the parameterisation study on Gaussian8 and Gaussian25
""")
md(N.SUMMARY)

code(r"""
import sys, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
from core import gaussian8, gaussian25, empirical_sigma
from nbplots import *
style()
pd.set_option("display.precision", 3); pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", None)
real, modes, comp_std = gaussian8(10000, seed=1234)
sigma = empirical_sigma(real, modes)
LOSS_NAMES = {k: lab for k, lab, _, _ in VB_LOSSES}
short = lambda p: LABELS[p].split(" (")[0]
pm = lambda m, s, d=1: m.round(d).astype(str) + " ± " + s.round(d).astype(str)
""")

md(N.SETUP)

# ---------------------------------------------------------------- 2
md(r"""
## 2. Does training on the variational bound change the results?

### 2a. At 3,000 epochs

Every parameterisation on the deterministic network, retrained under each loss. The ε-equivalent rows are the runs of the parameterisation study. All numbers are at 3,000 epochs, and the table also gives in-support at 300 and 1,000 epochs to show which runs are still converging.
""")
code(r"""
vbt = vb_table()
fig_vb(vbt); plt.show()
fig_sample_table(vb_sample_rows(), modes, sigma, "Generated samples, deterministic network (seed 0, 3,000 epochs)",
                 titles_once=True); plt.show()
show = vbt.assign(parameterisation=vbt.param.map(short), loss=vbt.loss.map(LOSS_NAMES), **{"in-support %": pm(vbt.in6, vbt.in6_sd)})
display(show[["parameterisation", "variance", "loss", "in6_300", "in6_1000", "in-support %", "modes", "kld", "eps_err", "n"]]
        .rename(columns={"in6_300": "in-support % @300", "in6_1000": "in-support % @1,000", "in-support %": "in-support % @3,000",
                         "kld": "hist. KL", "eps_err": "ε error, t 0–10"}).round(3))
""")
md(N.VB)

md(r"""
### 2b. Trained to 10,000 epochs

The same 25 combinations of parameterisation and loss, retrained from scratch to 10,000 epochs with the same seeds. The ε-equivalent baselines are rerun too, so every arm shares seeds and code.
""")
code(r"""
v10 = vb10k_table()
fig_vb10k(v10); plt.show()
fig_sample_table(vb10k_sample_rows(), modes, sigma, "Generated samples, deterministic network (seed 0, 10,000 epochs)",
                 titles_once=True); plt.show()
show = v10.assign(parameterisation=v10.param.map(short), loss=v10.loss.map(LOSS_NAMES), **{"@10,000": pm(v10.in6, v10.in6_sd)})
cols = {f"in6_{ep}": f"@{ep:,}" for ep in VB10K_EPOCHS[:-1]}
display(show[["parameterisation", "variance", "loss", *cols, "@10,000", "modes", "kld", "eps_err"]]
        .rename(columns={**cols, "kld": "hist. KL @10,000", "eps_err": "ε error, t 0–10"})
        .style.format({**{c: "{:.1f}" for c in cols.values()}, "modes": "{:.1f}", "hist. KL @10,000": "{:.2f}",
                "ε error, t 0–10": "{:.3f}"})
        .hide(axis="index").set_caption("in-support % by training epoch (mean over 3 seeds)"))
""")
md(N.VB10K)

# ---------------------------------------------------------------- 3
md(r"""
## 3. The VNN under each loss

The VNN with live noise in every trunk layer, predicting ε or plain μ, under each mean loss with a fixed or learned variance. No prior yet. The right panel and the AUROC columns show how well the VNN's spread across passes flags hallucinations, next to Aithal et al.'s trajectory variance on the same models.
""")
code(r"""
vv = vnn_vb_table()
fig_vnn_vb(vv); plt.show()
fig_sample_table(vnn_vb_sample_rows(), modes, sigma, "Generated samples, VNN with live noise (seed 0, 3,000 epochs)",
                 titles_once=True); plt.show()
show = vv.assign(parameterisation=vv.param.map(short), loss=vv.loss.map(LOSS_NAMES), **{"in-support %": pm(vv.in6, vv.in6_sd)})
for k, lab in SPREAD_SCORES.items():
    show[f"AUROC: {lab}"] = pm(show[k], show[k + "_sd"], 3)
display(show[["parameterisation", "variance", "loss", "in-support %", "modes", "kld", "hall"]
             + [f"AUROC: {lab}" for lab in SPREAD_SCORES.values()]]
        .rename(columns={"kld": "hist. KL", "hall": "hallucinations %"}).round(2))
print("AUROC: 1.0 = every hallucination scores above every in-support sample, 0.5 = chance.")
""")
md(N.VNN)

# ---------------------------------------------------------------- 4
md(N.PRIOR_INTRO)
md("### 4a. Selection sweep (seeds 0–2, 3,000 epochs)")
code(r"""
pt = prior_table()
fig_prior(pt); plt.show()
fig_sample_table(prior_sample_rows(pt), modes, sigma,
                 "Generated samples, ε VNN with the prior, by prior scale σ_p and weight β (seed 0, 3,000 epochs)"); plt.show()
show = pt.assign(parameterisation=pt.param.map(short), **{"in-support %": pm(pt.in6, pt.in6_sd)},
                 loss=pt.loss.map({"eps_hybrid": "ε-equivalent + KL head", "vbfull": "full VB bound"}))
for k, lab in SPREAD_SCORES.items():
    show[f"AUROC: {lab}"] = pm(show[k], show[k + "_sd"], 3)
display(show[["parameterisation", "loss", "beta", "prior_std", "in-support %", "modes", "hall"]
             + [f"AUROC: {lab}" for lab in SPREAD_SCORES.values()]]
        .rename(columns={"beta": "β_KL", "prior_std": "σ_p", "hall": "hallucinations %"}).round(3))
""")
md(N.PRIOR)

md(r"""
### 4b. Fresh seeds and 10,000 epochs

The pre-selected setting (σ_p = 0.3, β = 0.01) against no prior and the wide prior (σ_p = 1, β = 0.01), on seeds 10–14, which played no part in the selection. A finer grid around the chosen setting runs on the same seeds. The no-prior and two prior runs are repeated to 10,000 epochs. Each AUROC averages 2 sampling runs of 20,000 samples per model, and the last column counts the hallucinations behind it.
""")
code(r"""
ct, lt = confirm_table(), long_table()
fig_confirm(ct); plt.show()
fig_sample_table(long_sample_rows(), modes, sigma, "Generated samples, ε VNN on fresh seed 10", titles_once=True); plt.show()
aur = lambda d: {f"AUROC: {lab}": pm(d[k], d[k + "_sd"], 3) for k, lab in SPREAD_SCORES.items()}
show = ct.assign(**{"σ_p": ct.prior_std.fillna(0).map(lambda x: f"{x:g}" if x else "–"),
                    "β_KL": ct.beta.map(lambda b: f"{b:g}"),
                    "in-support %": pm(ct.in6, ct.in6_sd)}, **aur(ct))
show.loc[ct.best, "β_KL"] += " ★"
display(show[["σ_p", "β_KL", "in-support %", "hall", *aur(ct), "n_hall"]]
        .rename(columns={"hall": "hallucinations %", "n_hall": "hallucinations scored"})
        .style.format(precision=2).hide(axis="index").set_caption("Fresh seeds 10–14, 3,000 epochs (★ = pre-selected)"))
show = lt.assign(**{"in-support %": pm(lt.in6, lt.in6_sd, 2)}, **aur(lt))
display(show[["setting", "epochs", "in-support %", "hall", *aur(lt), "n_hall"]]
        .rename(columns={"hall": "hallucinations %", "n_hall": "hallucinations scored"})
        .style.format(precision=2).hide(axis="index").set_caption("Seeds 10–14 at 3,000 and 10,000 epochs"))
""")
md(N.CONFIRM)

# ---------------------------------------------------------------- 5
md(N.G25_INTRO)
code(r"""
real25, modes25, _ = gaussian25(100000, seed=1234)
sigma25 = empirical_sigma(real25, modes25)
gt = g25_table()
fig_g25(); plt.show()
fig_sample_table(g25_sample_rows(), modes25, sigma25, "Generated samples, ε VNN on Gaussian25 (seed 0)", size=2.6,
                 titles_once=True); plt.show()
aur = lambda d: {f"AUROC: {lab}": pm(d[k], d[k + "_sd"], 3) for k, lab in SPREAD_SCORES.items()}
show = gt.assign(**{"in-support %": pm(gt.in6, gt.in6_sd, 2)}, **aur(gt))
display(show[["setting", "epochs", "n", "in-support %", "modes", "hall", *aur(gt), "n_hall"]]
        .rename(columns={"n": "seeds", "hall": "hallucinations %", "n_hall": "hallucinations scored"})
        .style.format({"epochs": "{:,}", "modes": "{:.0f}", "hallucinations %": "{:.2f}"}).hide(axis="index")
        .set_caption("Gaussian25, ε VNN with ε-equivalent loss + KL head"))
""")
md(N.G25)

# ---------------------------------------------------------------- 6
md("## 6. Conclusions and next steps\n" + N.CONCLUSIONS)

md(r"""
## Reproducing this notebook

| file | role |
|---|---|
| `core.py` | the losses (`eps_space`, `vlb_weighted` = VB loss, `vlb_full` = full bound, KL variance head), training and sampling |
| `vnn_model.py` | the VNN, its `learned_var` flag and the prior KL (`prior_kl`, `prior_std`, `prior_mode`) |
| `exp_vb.py` | Section 2 (results in `results/e_vb`) |
| `exp_vb_10k.py` | Section 2b, trained to 10,000 epochs with matching ε-equivalent baselines (`results/e_vb_10k`) |
| `exp_vnn_kl.py` | Sections 3 and 4: `stage1` (losses), `stage2` and `stage3` (selection sweeps), `confirm` (fresh seeds) in `results/e_vnn_kl`, `long` (10,000 epochs) in `results/e_vnn_kl_10k` |
| `exp_g25_prior.py`, `run_g25.py` | Section 5, the Gaussian25 runs and their spread jobs in one pool, e.g. `python run_g25.py 0:2,1:4,2:2,3:2` (`results/e_g25_prior`) |
| `spread_halluc.py` | the hallucination-detection scores (`results/e_vnn_kl/spread`) |
| `run_vb_kl_all.py` | runs all of the above in one GPU job pool, e.g. `python run_vb_kl_all.py 0:3,1:4,2:3,3:3` (resumable) |
| `run_10k.py` | runs `exp_vnn_kl long` and `exp_vb_10k` in one job pool, e.g. `python run_10k.py 0:6,1:6,2:6,3:6` |
| `summarize_vb_kl.py` | the same tables as plain markdown (`results/vb_kl_summary.md`) |

Then `python make_notebook_vbkl.py` and execute the notebook.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "vb_prior_study.ipynb")
print(f"wrote vb_prior_study.ipynb with {len(cells)} cells")
