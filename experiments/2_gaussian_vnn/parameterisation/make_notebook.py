"""Builds parameterization_study.ipynb. Then execute it:
    jupyter nbconvert --to notebook --execute --inplace parameterization_study.ipynb
Every number in the narrative is recomputed by the code cell above it from results/ on disk."""
import nbformat as nbf

import narrative as N

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Can a diffusion model predict the next step's mean directly?
### Mean vs. noise vs. clean-data prediction in a controlled study on Gaussian8, with a first look at VNN uncertainty
""")
md(N.SUMMARY)

code(r"""
import sys, os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from IPython.display import display
from core import *
from nbplots import *
style()
pd.set_option("display.precision", 3); pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", None)
S = Schedule()
real, modes, comp_std = gaussian8(10000, seed=1234)
sigma = empirical_sigma(real, modes)
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Gaussian8: 8 modes on a ring, per-dimension mode std sigma = {sigma:.4f}. "
      f"A sample is in-support if within 6 sigma = {6*sigma:.3f} of a mode centre.")
""")

# ---------------------------------------------------------------- 1
md(r"""
## 1. The setup

At each reverse step the model gives the distribution of the next, less noisy point $x_{t-1}$ given the current point $x_t$. This distribution is a Gaussian with mean $\mu$ and some variance. **What the network outputs** to produce $\mu$ is a design choice. For fixed $(x_t, t)$ every option below is an exact affine function of the same mean, so all describe the same family of models. They differ only in what the network itself must output.

| parameterisation | network outputs $f$ | training target ("own loss") | next-step mean $\hat\mu$ (used by the sampler) | implied noise $\hat\epsilon$ | in the authors' code? |
|---|---|---|---|---|---|
| **ε** (standard DDPM, Aithal et al.) | the noise | $\epsilon$ | $A\,x_t - c\,f$ | $f$ | yes, `eps` |
| **x₀** | the clean data point | $x_0$ | $c_1 f + c_2\,x_t$ | $(A\,x_t - \hat\mu)/c$ | yes, `x_0` |
| **μ** ("predict the next image") | the next-step mean | $\tilde\mu = c_1 x_0 + c_2 x_t$ | $f$ | $(A\,x_t - f)/c$ | yes, `mean` |
| **μ − xₜ** (naive skip connection) | the change from $x_t$ | $\tilde\mu - x_t$ | $x_t + f$ | $((A-1)\,x_t - f)/c$ | no, added |
| **μ − A(t)xₜ** (exact skip connection) | the change from $A x_t$ | $\tilde\mu - A\,x_t \;(= -c\,\epsilon)$ | $A\,x_t + f$ | $-f/c$ | no, added |

**Coefficients** (linear schedule, $\beta_t$ from $10^{-3}$ to $0.2$, $T = 1000$, $\alpha_t = 1-\beta_t$, $\bar\alpha_t = \prod_{s\le t}\alpha_s$):

$$c_1 = \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},\qquad c_2 = \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\qquad A = \frac{1}{\sqrt{\alpha_t}},\qquad c = \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}.$$

$c_1, c_2$ give the mean of the true posterior $q(x_{t-1}\mid x_t, x_0)$. Substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ gives $\tilde\mu = A\,x_t - c\,\epsilon$, so every parameterisation maps to the same mean. The implied-noise column inverts that relation, $\hat\epsilon = (A\,x_t - \hat\mu)/c$.

**Losses** (one random $t$ per example):

| loss | formula | where |
|---|---|---|
| own loss (`native`, the authors' `mse`) | $\lVert \text{target} - f \rVert^2$ | both codes |
| ε-equivalent (`eps_space`) | $\lVert \hat\epsilon - \epsilon \rVert^2 = \lVert \hat\mu - \tilde\mu \rVert^2 / c^2$ | added |
| true-bound (`vlb_weighted`, DDPM Table 2) | $\lVert \hat\mu - \tilde\mu \rVert^2 / (2\beta_t)$ | added |
| \+ learned variance (Section 7) | $+\,\mathrm{KL}\big(\mathcal N(\tilde\mu, \tilde\beta_t)\,\Vert\,\mathcal N(\mathrm{sg}[\hat\mu], \hat\sigma^2)\big)$ in bits, NLL at $t=0$, with $\hat\sigma^2 = \tilde\beta_t e^{v}$ | added (the hybrid loss of Improved DDPM) |

Here $\mathrm{sg}[\cdot]$ means the mean is held fixed (no gradient), so the KL term trains only the variance head.

The ε-equivalent loss gives the same optimum as the own loss and only re-weights the timesteps, by $1/c^2 \approx$ 1,000–2,400 at $t < 100$ and $\approx 20$ at $t = 999$. It makes every parameterisation optimise the standard DDPM objective, so the comparison isolates what the network outputs.

**In the code.**
- *Authors' code:* `external/diffusion-model-hallucination/gaussian_experiments/ddpm_torch/diffusion.py` holds the coefficients (lines 64–69), the training targets (`train_losses`, lines 240–266) and the output-to-mean step (`p_mean_var`, lines 109–140). The setup is chosen with `--model-mean-type {eps, x_0, mean}`.
- *This study:* `core.py` provides `Schedule` (coefficients), `to_mean` (output → mean), `oracle_target` (training targets), `mean_to_eps` (implied noise), `loss_fn` (all losses) and `sample` (the sampler).

Every arm uses **identical code**, with the same data (paired by seed), the same network (Aithal et al.'s toy MLP, reproduced exactly), the same schedule, sampler and metrics. Only the parameterisation and the loss change.

**Metrics.** *In-support %* is the share of 10,000 generated samples within 6σ of a mode centre (its complement is Aithal et al.'s hallucination rate). *Modes covered* counts modes holding >2% of samples. *Mean distance* is the distance to the nearest mode centre. *kld* is the repo's histogram KL. It is a secondary metric, because it can reward slightly blurred samples.
""")

# ---------------------------------------------------------------- 2
md(r"""
## 2. Claim 1: predicting the mean directly gives a correct model

For this data the Bayes-optimal denoiser has a closed form ($\mathbb{E}[x_0\mid x_t]$ for a Gaussian mixture). Express that **one** optimal denoiser in each parameterisation and sample from it with the same random seed.
""")
code(r"""
orc = Oracle(modes, comp_std, S, dev)
oracle_samples, rows = {}, []
for p in PARAMS:
    x = sample(lambda x, t, p=p: orc.output(p, x, t), p, S, 10000, dev, seed=0).cpu().numpy()
    oracle_samples[p] = x
    rows.append(dict(parameterisation=LABELS[p], **sample_metrics(x, modes, sigma, real=real)))
spread = max(np.abs(oracle_samples[p] - oracle_samples["eps"]).max() for p in PARAMS)
display(pd.DataFrame(rows)[["parameterisation", "modes_covered", "in6", "mean_dist", "kld"]])
print(f"largest difference between any two parameterisations' samples: {spread:.1e}  (float32 round-off)")
fig, axes = plt.subplots(1, len(PARAMS) + 1, figsize=(2.3 * (len(PARAMS) + 1), 2.7))
scatter_panel(axes[0], real, modes, sigma, "training data")
for ax, p in zip(axes[1:], PARAMS):
    scatter_panel(ax, oracle_samples[p], modes, sigma, "optimal, as " + LABELS[p].split(" (")[0])
fig.suptitle("One optimal denoiser, written in five parameterisations, samples identically", fontweight="bold")
fig.tight_layout(); plt.show()
""")
md(N.ORACLE)

# ---------------------------------------------------------------- 3
md(r"""
## 3. Claim 2: at low noise, the mean is almost a copy of the input

Write the mean as $\mu = A(t)\,x_t - c(t)\,\epsilon$. Only the second term carries information about *where the sample should move*. The first reproduces the input.
""")
code(r"""
fig_signal_fraction(S); plt.show()
frac = (S.c / S.A).numpy() * 100
print("share of mu carrying the noise signal:", ", ".join(f"t={t}: {frac[t]:.1f}%" for t in [0, 10, 50, 100, 200, 500, 999]))
""")
md(N.SIGNAL)

# ---------------------------------------------------------------- 4
md(r"""
## 4. Claim 3: how much imperfection can each parameterisation tolerate? (model-free)

A real network is never optimal. Take the optimal denoiser, add controlled error to its output (in each parameterisation's own units), and sample. No training is involved, so this isolates the parameterisation itself. **Relative** error is proportional to that parameterisation's own output scale (a network of fixed relative precision). **Absolute** error is a fixed floor.
""")
code(r"""
sens = load_sensitivity()
fig_sensitivity(sens); plt.show()
fig_amplification(); plt.show()
pv = sens[sens.delta.isin([0.03, 0.1, 0.3, 1.0])].pivot_table(index=["model", "param"], columns="delta", values="in6")
pv.index = [f"{m}  {LABELS[p]}" for m, p in pv.index]
display((100 * pv).round(1).rename_axis("in-support % at injected error δ", axis=1))
""")
md(N.SENS)

# ---------------------------------------------------------------- 5
md(r"""
## 5. Claim 4: trained networks with the same loss and different parameterisations

In the controlled experiment, each parameterisation is trained (5 seeds, up to 3,000 epochs) with **(a)** its own natural loss and **(b)** an *ε-equivalent* loss. The ε-equivalent loss is the same objective for every parameterisation (the error in the implied noise), so the training signal is the same and only what the network must output differs.
""")
code(r"""
e3 = runs_frame(load_runs("e3_params"))
e3s = agg(e3, ["param", "loss", "epoch"])
fig_learning_curves(e3s); plt.show()
tbl = e3s[e3s.epoch.isin([300, 3000])].copy()
tbl["in-support %"] = (100 * tbl.in6_mean).round(1).astype(str) + " ± " + (100 * tbl.in6_std.fillna(0)).round(1).astype(str)
tbl["parameterisation"] = tbl.param.map(LABELS); tbl["loss"] = tbl.loss.map(LOSS_LABEL)
display(tbl.sort_values(["epoch", "in6_mean"], ascending=[True, False])
        [["epoch", "parameterisation", "loss", "in-support %", "modes_covered_mean", "mean_dist_mean", "kld_mean", "n_seeds"]]
        .reset_index(drop=True))
""")
code(r"""
fig_sample_grid([("eps", "native", "ε, own loss"), ("x0", "eps_space", "x₀, ε-equiv."), ("mu", "native", "μ, own loss"),
                 ("mu", "eps_space", "μ, ε-equiv."), ("mu_res", "eps_space", "μ−xₜ, ε-equiv.")],
                [100, 300, 1000, 3000], modes, sigma); plt.show()
""")
md("*Samples from seed 0 at each training length. The 5-seed means are in the table above.*")
md(N.E3)
md(r"""
### Where does the knowledge fail? Implied-noise error by timestep
""")
code(r"""
cells_ = [("eps", "native", "ε, own loss"), ("x0", "eps_space", "x₀, ε-equivalent loss"),
          ("mu_res", "eps_space", "μ−xₜ, ε-equivalent loss"), ("mu", "eps_space", "μ, ε-equivalent loss"),
          ("mu", "native", "μ, own loss")]
fig_eps_err(e3s, 300, cells_, "Implied-noise error at 300 epochs (mean ± std over 5 seeds)"); plt.show()
fig_eps_err(e3s, 3000, cells_, "… and at 3,000 epochs"); plt.show()
""")
md(N.EPSERR)

# ---------------------------------------------------------------- 6
md(r"""
## 6. Devil's advocate: can mean prediction be rescued?

The literature (Section 9) shows mean prediction *does* work in a U-Net on CIFAR-10. A separate investigation therefore tried hard to make it work here, with DDPM's own loss, removing the LayerNorm before the output, more capacity, skip connections, other learning rates, and simply training longer.
""")
code(r"""
allr = all_runs_frame()
fig_rescue(allr); plt.show()
keys = ["param", "loss", "out_norm", "share_layers", "mid", "lr"]
r = agg(allr, keys + ["epoch"])
r = r[r.epoch.isin([3000, 10000])]
r["variant"] = (r.param.map(LABELS) + " | " + r.loss.map(LOSS_LABEL)
                + np.where(~r.out_norm, " | no LayerNorm", "") + np.where(~r.share_layers, " | unshared layers", "")
                + np.where(r.mid != 128, " | width " + r.mid.astype(str), "") + np.where(r.lr != 1e-3, " | lr " + r.lr.astype(str), ""))
r["in-support %"] = (100 * r.in6_mean).round(1).astype(str) + " ± " + (100 * r.in6_std.fillna(0)).round(1).astype(str)
display(r.sort_values(["epoch", "in6_mean"], ascending=[True, False])[["epoch", "variant", "in-support %", "n_seeds"]]
        .reset_index(drop=True))
""")
code(r"""
w = e3s[(e3s.param == "eps") & (e3s.loss == "native") & (e3s.epoch == 3000)].iloc[0]
fig_copy_test({b: w[f"eps_err_{b}_mean"] for b in ["0-10", "10-50", "50-200", "200-500", "500-1000"]}); plt.show()
""")
md(N.RESCUE)

# ---------------------------------------------------------------- 7
md(r"""
## 7. Mean *and* variance in one forward pass, including on a VNN

The project needs a model that outputs the reverse step's mean **and** variance in one pass, so the variance can serve as uncertainty. A second output head gives a variance (a log-ratio to the true posterior variance, trained by the Improved-DDPM hybrid loss with the mean frozen). It is tested first on the deterministic network and then on a **VNN** whose output layer's mean and σ sub-networks are read directly as the two heads, with the trunk's VNN noise either off or live.
""")
code(r"""
op = onepass_table()
fig_onepass(op); plt.show()
show = op.copy()
show["in-support %"] = (100 * show.in6).round(1).astype(str) + " ± " + (100 * show.in6_sd.fillna(0)).round(1).astype(str)
show = show.rename(columns={"var_ratio": "variance / true posterior variance"})
display(show[["design", "in-support %", "modes", "mean_dist", "kld", "variance / true posterior variance", "n"]])
""")
md(N.ONEPASS)

md(r"""
#### What the mean + variance models actually generate

Each row below is one design that predicts the next step's mean (μ, or μ − xₜ with the skip) **and** its variance σ² in one forward pass. Noise prediction (ε + σ²) is included for reference. Every panel shows seed 0. The percentages are that seed's in-support share, and the table above gives the mean over 3 seeds. The last two rows are Gaussian25, run at the paper's full budget of 10,000 epochs.
""")
code(r"""
real25_, modes25_, _ = gaussian25(100000, seed=0)
fig_onepass_samples({"gaussian8": (modes, sigma), "gaussian25": (modes25_, empirical_sigma(real25_, modes25_))}); plt.show()
""")
md(N.ONEPASS_SAMPLES)
md(N.DETECT)
code(r"""
fig_detection(); plt.show()
""")

md(r"""
### 7c. Do the models produce *proper* Gaussians?

"In-support" only asks whether a sample lands within 6σ of a mode, which is a lenient window. A stricter test is the **shape** of each mode, measured by its width relative to the true width and by the share of samples within 1σ, 2σ and 3σ of the centre, which for an exact 2-D Gaussian are **39%, 86% and 99%**. The training data passes this test exactly.
""")
code(r"""
shp = shape_table(modes, comp_std)
fig_shape(shp, real, oracle_samples["eps"], modes, comp_std); plt.show()
ref = []
for lab, x in [("training data", real), ("perfect (Bayes) model, same sampler", oracle_samples["eps"])]:
    st = shape_stats(x, modes, comp_std)
    ref.append(dict(model=lab, epochs="—", n_seeds=1, **{k: st[k] for k in ["width", "w1", "w2", "w3"]},
                    occ_min=st["occ_min"], occ_max=st["occ_max"]))
show = pd.concat([pd.DataFrame(ref), shp], ignore_index=True)
show["mode width ÷ true"] = show.width.round(2).astype(str) + "×"
show["within 1 / 2 / 3σ (%)"] = (show.w1.round(0).astype(int).astype(str) + " / " + show.w2.round(0).astype(int).astype(str)
                                 + " / " + show.w3.round(0).astype(int).astype(str))
show["samples per mode"] = show.occ_min.astype(str) + "–" + show.occ_max.astype(str)
display(show[["model", "epochs", "mode width ÷ true", "within 1 / 2 / 3σ (%)", "samples per mode", "n_seeds"]])
print("an exact 2-D Gaussian: width 1.00x, within 1/2/3 sigma = 39/86/99%, ideal samples per mode = 1250")
""")
md(N.SHAPE)

md(r"""
### 7d. Scaling up: Gaussian25, the paper's main dataset

The same designs at the paper's recipe: 25 modes on a 5×5 grid, 100,000 training points, batch 10,000, **10,000 epochs**, 100,000 samples per evaluation, 3 seeds each. For reference, the row "original authors' model" uses generation-0 samples from all 8 of the original authors' own gaussian25 trainings in `external/…/chkpts`. Every run in this section is logged to Weights & Biases: project [`vnn_param_study`](https://wandb.ai/asgersong-aarhus-university/vnn_param_study), grouped as `gaussian25/<design>`.
""")
code(r"""
real25, modes25, s25 = gaussian25(100000, seed=0)
sigma25 = empirical_sigma(real25, modes25)
g25 = g25_table(real25, modes25, s25, sigma25)
fig_g25(real25, modes25, sigma25); plt.show()
show = g25.copy()
show["in-support %"] = show.in6.round(2).astype(str) + " ± " + show.in6_sd.round(2).astype(str)
show["hist. KL (mean, range)"] = (show.kld.round(2).astype(str) + "  (" + show.kld_min.round(2).astype(str) + "–"
                                  + show.kld_max.round(2).astype(str) + ")")
show["mode width ÷ true"] = show.width.round(2).astype(str) + "×"
show["within 1 / 2 / 3σ (%)"] = (show.w1.round(0).astype(int).astype(str) + " / " + show.w2.round(0).astype(int).astype(str)
                                 + " / " + show.w3.round(0).astype(int).astype(str))
show["variance ÷ true (t<10)"] = show.var_ratio.map(lambda v: "—" if np.isnan(v) else f"{v:.2f}")
display(show[["model", "in-support %", "modes", "hist. KL (mean, range)", "mode width ÷ true", "within 1 / 2 / 3σ (%)",
              "variance ÷ true (t<10)", "n_seeds"]])
print("All at 10,000 epochs. An exact Gaussian has width 1.00x, 39/86/99%. Histogram KL below ~0.25 is within estimator noise.")
""")
md(N.G25)


# ---------------------------------------------------------------- 8
md(r"""
## 8. Is the code right? Independent audit and calibration against the original authors' code
""")
code(r"""
cal = json.load(open("results/audit_calib/calibration.json"))
rows = []
for key, runs in cal.items():
    if not isinstance(runs, list) or not runs:
        continue
    who, ep = key.rsplit("_e", 1)
    v = 100 * np.array([r["in6"] for r in runs])
    rows.append(dict(code="original authors" if who.startswith("orig") else "this re-implementation", epochs=int(ep),
                     n_seeds=len(v), **{"in-support % (mean ± sd)": f"{v.mean():.1f} ± {v.std(ddof=1):.1f}",
                     "range": f"{v.min():.1f} – {v.max():.1f}"}))
display(pd.DataFrame(rows).sort_values(["epochs", "code"]).reset_index(drop=True))
""")
md(N.AUDIT)

# ---------------------------------------------------------------- 9, 10
md("## 9. What the literature says\n" + N.LIT)
md("## 10. Conclusions\n" + N.CONCLUSIONS)

md("## Appendix. Mathematical formulation\nThe formulas behind every figure, and the three results that explain what works and why.")
md(N.MATH_A)
md(N.MATH_B)
md(N.MATH_C)

md(r"""
## Reproducing this notebook

Everything lives in `research/param_study/` and is independent of the rest of the repository. Write-ups by each investigation: `findings_audit.md`, `findings_oracle.md`, `findings_rescue.md`, `findings_onepass.md`, `literature.md`.

| file | role |
|---|---|
| `core.py` | data, the exact Aithal et al. network, schedule, all parameterisations, the closed-form oracle, training, sampling, metrics |
| `validate.py` | the gate before any experiment: consistency, oracle sampler, baseline reproduction |
| `exp_e3_params.py`, `exp_e3b_extend.py` | Section 5 (5 seeds) and the 10,000-epoch horizon |
| `exp_c_oracle.py` (+ `exp_c_*`) | Section 4 |
| `exp_d_rescue.py`, `copy_test.py` | Section 6 |
| `vnn_model.py`, `exp_onepass*.py`, `spread_halluc.py` | Section 7 |
| `exp_vb.py`, `exp_vnn_kl.py`, `run_vb_kl_all.py` | the VB-loss and prior-KL follow-ups, in their own notebook `vb_prior_study.ipynb` (`make_notebook_vbkl.py`) |
| `tests_audit.py` | the auditor's 20 unit tests (Section 8) |
| `results/` | every run's JSON (config, metrics per evaluation, loss curve) and generated samples |

Re-run, e.g. `python exp_e3_params.py 0,1 2` (GPUs, processes per GPU), then `python make_notebook.py` and execute the notebook.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "parameterization_study.ipynb")
print(f"wrote parameterization_study.ipynb with {len(cells)} cells")
