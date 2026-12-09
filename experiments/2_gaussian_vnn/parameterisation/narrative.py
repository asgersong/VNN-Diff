"""Narrative blocks for the notebook, kept separate from the code that builds it.
Every number quoted here is reproduced by a code cell directly above the block."""

ORACLE = r"""
**Result.** All five parameterisations produce *bit-identical* samples (largest difference ≈1e-7, float32 round-off), with 8/8 modes and 100% in-support. The closed-form optimum, written as a mean-predictor, samples perfectly, so predicting the mean of the next step directly gives a correct model. Anything that goes wrong later is a matter of *learning*.

*Two reference values for reading every later figure.* The optimal model scores kld ≈ 0.25, which is the floor of the histogram metric at 10,000 samples, and mean distance 0.0094. That mean distance is *smaller* than the training data's own (0.018), because the sampler's final step returns a posterior mean without adding noise, which shrinks every mode. Below ≈0.018, a lower mean distance therefore does not mean a better model.
"""

SIGNAL = r"""
For the last ~100 denoising steps, which decide where a sample finally lands, only **2–3% of the mean** carries the noise signal. The other 97–98% is a scaled copy of the network's own input. A network asked to output μ must reproduce its input almost exactly and get a small correction right on top. A network asked to output ε outputs only that correction, at unit scale. The next section asks whether that difference matters.
"""

SENS = r"""
**Result.** Plain μ tolerates about **10× less output error** than ε before samples degrade. At δ = 0.1 it has fallen to ~30% in-support, while ε is still at 100%. The per-timestep curves show why. A unit relative error in μ becomes a **35–70× larger error in the implied noise** throughout the final ~100 steps, and still ~9× at t = 500. For ε the factor is 1 everywhere.

*A caveat, and the test that addresses it.* In this white-noise test the **final step decides the outcome**. Corrupting only t = 0 reproduces the full result, while corrupting only t ≥ 1 leaves ~100% in-support, because the perfect denoiser downstream pulls displaced samples back. (The absolute-error gap of 33× equals 1/c(0) = 31.6.) The figure is therefore mostly a last-step effect. To check that the amplification also matters earlier, the investigation applied a *constant bias* only at t ≥ 1, where nothing downstream can undo it. Here ε still survived δ = 3 while μ failed at δ = 0.3, a **10–100× gap**, consistent with the analytic 30–50× (`findings_oracle.md`).

Two further results shape everything after this.

- **Skip connections remove the amplification under relative error.** Both μ − xₜ and μ − A(t)xₜ behave like ε (the curves coincide). Under *absolute* error they coincide with μ instead. Whether a skip connection helps therefore depends on *how a real network makes errors*, which Section 5 settles empirically.
- **x₀ is as fragile as μ at the final step, but only there.** Its amplification is 35× at t = 0, 7× at t = 10, and falls to zero at higher noise, whereas μ stays badly amplified across the whole trajectory. This matters for Section 5.
"""

AUDIT = r"""
An independent audit compared `core.py` line by line with the original authors' code and added 20 unit tests (`tests_audit.py`, all passing).

**No bug invalidates any result.** For ε-prediction, `core.py` trains like the original. With the same data and seed, our training loop and the original `Trainer` give identical weights after 2 epochs (to 1e-5), and the samplers agree.

**The single original "baseline" run was a lucky seed.** Earlier work quoted 78.5% in-support at 300 epochs for the original code. Over 8 seeds each, the original scores **63.7 ± 8.4%** and this re-implementation **61.5 ± 8.2%** (difference 2.2 points, standard error ≈4.0). At 1,000 epochs the scores are 89.1 ± 6.5 and 90.3 ± 5.1. The 78.5% was the best of the eight original seeds. Every comparison in this notebook therefore uses multi-seed means, and with 3–5 seeds, differences smaller than ~10 points should not be over-read.

The figures apply two interpretation notes from the audit. The first is the mean-distance floor discussed in Section 2. The second is that the implied-noise error has a *Bayes floor* above zero, which Section 5 plots.
"""

LIT = r"""
The claims were checked against the primary sources (quotes and page references in `literature.md`). Our explanation is consistent with the literature, but its low-noise form is not stated anywhere, and one published result argues against a strong version of it.

- **DDPM (Ho et al. 2020), Table 2.** Mean-prediction trained on an *unweighted* MSE was "unstable to train and generated poor samples", which matches our own-loss μ result. Mean-prediction trained on the *true variational bound*, however, reached FID **13.22**, as good as noise-prediction's **13.51**, on CIFAR-10 with a U-Net. Mean-prediction can therefore work. DDPM prefers ε for its link to denoising score matching and for its results, and gives no conditioning argument.
- **EDM (Karras et al. 2022)** states the general principle. Network inputs and the "effective training target" should be unit-variance, and an input-to-output skip coefficient is chosen "to minimize c_out(σ), so that the errors of Fθ are amplified as little as possible". They apply it to the opposite regime, ε-prediction at **high** noise, where "any errors made by the network are amplified by a factor of σ". Taking their formulas to low noise gives skip → 1 plus a σ-scaled residual (ε-like). A pure mean-predictor amplifies errors ~1/σ more than that optimum, which is the 30–70× measured in Section 4. The low-noise application is our own derivation.
- **Salimans & Ho 2022** (v-prediction) make the same amplification argument, again for the high-noise end, and choose v as "the most stable option".
- **Improved DDPM** uses the same style of argument for the *variance*. Its range "is very small, so it would be hard for a neural network to predict Σθ directly", hence their interpolation. It also notes that the first few diffusion steps dominate the likelihood bound.

**How this fits our results.** The skip-connection finding in Section 5 is EDM's principle applied at low noise, since adding the identity term rescues mean-prediction. A U-Net, the architecture behind DDPM's FID 13.22, has input-to-output skip connections throughout. The toy MLP used here has none and places a LayerNorm directly before its output. That is a plausible reason why mean-prediction works there and struggles here, and Section 6 tests it directly.
"""

SUMMARY = r"""
**Question.** Can a diffusion model predict the *mean of the next, less noisy point* (and its variance) instead of predicting the noise, and if not, why not? On Gaussian8 a mean-predicting network had failed to produce the 8 modes, which raised the worry that something was fundamentally wrong.

**Answer, in six points.**

1. **Predicting the mean directly gives a correct model.** The Bayes-optimal denoiser, written as a mean-predictor, samples perfectly (Section 2).
2. **It trains roughly 10× slower than predicting the noise.** At low noise only 2–3% of the mean carries the information that moves a sample (Section 3), so errors in the network's output are amplified 35–70× in the part that matters (Section 4). A trained mean-predictor reaches 44% in-support at 3,000 epochs, where noise-prediction reaches 98%, and 92% by 10,000 epochs (Sections 5–6). It is slow rather than broken.
3. **Three suspected causes are ruled out.** Copying the input is easy (a direct test shows this), the loss weighting has only a minor effect, and a plain deterministic network behaves the same as the VNN. The problem is the *scale* of the useful output, which is the preconditioning principle of EDM (Karras et al. 2022).
4. **For the project, a VNN that predicts the noise plus a variance in one forward pass works.** It reaches 99.3% in-support with all 8 modes and a calibrated variance, even with live VNN noise in every layer (Section 7). A VNN predicting the next-step mean *with a skip connection* plus a variance also works (~94%), only more slowly. With the full 10,000-epoch budget, the noise + variance VNN's modes are the closest to proper Gaussians of any model tested, closer than the original authors' (Section 7c).
5. **First look at the research question.** The VNN's own uncertainty flags hallucinations (AUROC 0.89), but **less well than Aithal et al.'s trajectory variance** (0.975) on the same samples, and the learned variance head carries no signal (Section 7b). The result is preliminary, and Gaussian8 may be the wrong testbed for the VNN's possible advantage (Section 10).
6. **The results replicate on Gaussian25,** the paper's main dataset, at the paper's recipe. The noise + variance VNN matches the original authors' model (99.84% in-support, 25/25 modes, histogram KL 0.33 against 0.23–0.46 for the original), with a calibrated variance head. Mean-prediction is again ~10× slower and is rescued by the skip connection (Section 7d). All runs are in W&B.

**Section 10 lists corrections to earlier claims.** Every number below is recomputed by the cell above it from results on disk.
"""

E3 = r"""
**At 300 epochs**, the budget every earlier Gaussian8 experiment used, only noise-prediction (60% in-support) and x₀-prediction with the ε-equivalent loss (62%) produce usable samples. Every mean-type model is below 15%. **By 3,000 epochs** the skip-connected mean (μ − xₜ, ε-equivalent loss) reaches 89%, while plain μ sits near 40–44% *under either loss*. The earlier conclusion that mean-prediction fails was partly an artefact of a short budget, although plain μ does lag.

**x₀ needs a second metric.** It makes *tight* modes (97% in-support) but populates them *unevenly*. Its kld (3.66) is about 7× noise-prediction's (0.51), and it occasionally leaves a mode nearly empty. Judged on both tightness and balance, the designs that work are **ε** and **the skip-connected mean**.

**Two cautions.** Differences between arms under ~10 points are within seed noise at 5 seeds (Section 8). And x₀'s success here likely depends on this dataset's point-like modes. At low noise its target is "snap to one of 8 fixed points", which is unusually easy.
"""

EPSERR = r"""
Whatever the network outputs, it can be converted to the noise it implies. The grey band is the **best possible** error, that of a perfect model, which is above zero because some of the noise cannot be recovered from xₜ. At 300 epochs every mean-type model is *at or above* the "predict zero noise" line in the low-noise buckets, so it has learned almost nothing about the correction that places a sample. By 3,000 epochs the skip-connected mean has closed most of the gap, while plain μ still has ~3× noise-prediction's error at t 0–10 (0.38 against 0.11, best possible 0.044). That low-noise bucket is where the samples' final positions are decided.
"""

RESCUE = r"""
**The devil's-advocate investigation found that mean prediction is slow rather than broken.** Every intervention that brings it to noise-prediction's quality works by making optimisation faster or by giving it more steps. None makes it learn as fast early on.

- **Training length is the biggest single factor.** Plain μ, otherwise unchanged, goes from 44% (3,000 epochs) to **92%** (10,000), roughly where noise-prediction is at 1,000. This is a ~10× speed gap.
- **Architecture matters for μ specifically.** Removing the LayerNorm in front of the output or unsharing the repeated layer each lift plain μ to 77% at 3,000 epochs (both together give 89%). Removing the LayerNorm slightly *hurts* noise-prediction. Width makes no difference.
- **Loss weighting has a minor effect.** DDPM's own true-bound weighting helps a little (67 ± 23% against 44%) but does not close the gap.
- **Copying the input is easy** (figure below). Learning *only* to copy the input leaves less error, in the steps that matter, than a working noise-model's total error. The original explanation that the network cannot copy its input was therefore wrong.
- **A skip connection does not fix the early slowness, but it reaches full parity later.** The exact skip is as stuck as plain μ at 1,000 epochs and reaches 99.8% at 10,000 epochs (noise: 99.5%).
- **A higher learning rate helps and a lower one does not** (76% against 37% at 3,000 epochs). This pattern points to a stiff, badly scaled problem rather than to gradient noise.

**What remains of the conditioning claim.** In every mean-type parameterisation the useful output is small and timestep-dependent (≈ c(t), 2–22% of the scale), so output errors are magnified 4.5–49× and optimisation needs ~10× more steps. In EDM's terms the output scaling is badly chosen, and predicting the noise makes the network's target unit-sized at every step. This is consistent with DDPM's finding that mean-prediction works in a U-Net, an architecture full of skip connections, trained for ~800k steps.
"""

ONEPASS = r"""
**This is the model the project needs, and it works.** A VNN whose output layer's mean sub-network predicts the noise and whose σ sub-network predicts a variance, both read directly in **one forward pass**, produces all 8 modes with 99.3% in-support **with live VNN noise in every hidden layer** (99.8% with it off). The variance is **calibrated** in every design. The ratio of model variance to true posterior variance is ≈ 1.00, matching the exact optimum.

The skip-connected mean plus variance also works on the VNN (~94%, 8/8 modes). The original idea of predicting the next-step mean and variance directly is therefore viable if the network outputs the *change* from its input. It is slower and still has ~6% hallucinations at 3,000 epochs (noise-prediction: 0.7%). Plain μ plus variance remains the weakest (52–65%).

**Two cautions.** Per-step calibration does not separate working from failing models, because failing models are calibrated around their own wrong means. The low-noise implied-noise error is what predicts failure. In addition, the live-noise VNN's very low kld (0.18) is an artefact. Its modes are slightly wider, and a histogram KL rewards that, so a kld below ≈0.25 does not mean "better than perfect".
"""

DETECT = r"""
### 7b. Preliminary: does the VNN's uncertainty detect hallucinations?

This is the project's research question, examined on the live-noise VNN above. Each reverse step is run 16 extra times, and the variation in the network's output is its *spread*. A sample counts as a hallucination if it ends more than 6σ from every mode (~0.7% of samples, ~140 per run).

**The VNN's own uncertainty does detect hallucinations, but less well than Aithal et al.'s trajectory variance on the same samples.** Late in sampling (t < 8) the spread is 1.36× larger on hallucinations, with AUROC **0.889 ± 0.076**, against **0.975 ± 0.018** for trajectory variance. The signal is confined to the final steps (chance level by t > 50), and the learned variance *head* is at chance level (AUROC ≈ 0.47).

The result is preliminary, with ~140 positives per run, 3 models and one dataset. On Gaussian8 the trajectory-variance baseline is near-perfect, which leaves little room to beat it (see Section 10).
"""

CONCLUSIONS = r"""
**Answer to the original question.** A diffusion model can predict the mean (and variance) of the next step directly. It is a correct model, and with enough training it works. It is badly preconditioned, however. The part of the mean that matters is a small fraction of the output, so learning it takes ~10× longer. Having the network predict the **noise**, or the **change from its input** (a skip connection), fixes the scaling. The framework itself was sound. The original authors' model works on Gaussian8 at every training length tested, and our re-implementation trains *bit-identically* to theirs.

**Corrections to what was claimed earlier in this investigation**

| earlier claim | what the evidence shows |
|---|---|
| the original baseline gets 78.5% at 300 epochs | that was the luckiest of 8 seeds, and the mean is 63.7 ± 8.4% |
| mean-prediction "fails", even with an identical loss | it is ~10× slower and reaches 92% at 10,000 epochs |
| plain μ is "stuck" near 42% | it was still climbing |
| the obstacle is copying the input | copying is easy, and the obstacle is the small scale of the useful output |
| the direct model's noise error is "at chance" | true at 300 epochs only, and the right yardstick is the Bayes floor rather than zero |
| x₀ is as fragile as μ, so it should fail | x₀ works on this data (point-like modes) but populates modes unevenly |
| a skip connection fixes it | it reaches parity eventually but does not fix the early slowness |

**What this means for the project (and for a possible reset)**

1. **Architecture.** Use a VNN that predicts **noise + variance in one pass**. It works, the variance is calibrated, and it trains at the original model's speed. If predicting the mean is required, add a skip connection (μ = xₜ + network) and budget ~10× more training.
2. **Methodology.** Do not judge a design at 300 epochs or from one seed. Use ≥5 seeds, train to convergence, and report both in-support % and a mode-balance metric.
3. **The first answer to the research question is negative.** The VNN's uncertainty detects hallucinations, but less well than trajectory variance (0.89 against 0.975), and on Gaussian8 that baseline leaves little headroom. The project's central argument for VNNs is a **spatially resolved uncertainty map** that shows where in an image the model is uncertain, which a 2-D point cloud cannot test. That points to **SIMPLE SHAPES** as the testbed where a VNN could beat a single trajectory scalar, and to combining VNN spread with trajectory variance instead of replacing it.
4. **Infrastructure.** `research/param_study/` is self-contained, validated against the original authors' code, and reusable as a clean base.
"""

SHAPE = r"""
**No model is exactly Gaussian, but with the full training budget the VNN comes closest.** Every model starts with modes much wider than the data (2–3× at 300 epochs), and the modes narrow steadily with training. At the paper's full 10,000 epochs (3 seeds each):

| model, 10,000 epochs | mode width ÷ true | within 1 / 2 / 3σ |
|---|---|---|
| exact Gaussian / the training data | 1.00× | 39 / 86 / 99% |
| original authors' model | 1.12× | 23 / 65 / 88% |
| VNN ε + variance, live noise | 0.88× | 35 / 82 / 98% |
| VNN ε + variance, trunk noise off | 0.72× | 36 / 81 / 96% |

The live-noise VNN's radial profile nearly matches the exact Gaussian. It reaches at **3,000** epochs the shape the original model only reaches at 10,000. It covers all 8 modes with balanced occupancy (1,161–1,346 samples per mode against an ideal 1,250), and its variance head stays calibrated (predicted ÷ true variance 0.97–0.99 at t < 10).

**Caveat.** This does not prove a perfect fit. Even the perfect (Bayes) model comes out at only 0.53× width through this sampler, because the last DDPM step returns a posterior *mean* and so shrinks every mode. A learned model's residual blur widens the modes again, so a width near 1.0× is partly two errors cancelling. Comparisons are therefore only reliable *between models under the same sampler*, and on those the VNN is at least as close to the data as the original model at every budget.
"""

G25 = r"""
**The working VNN carries over to the paper's main dataset.** At 10,000 epochs the VNN that predicts noise + variance with live trunk noise matches the original authors' model on every metric.

- **In-support:** 99.84 ± 0.07% against 99.79% for the original.
- **Mode coverage:** all 25 modes.
- **Histogram KL:** 0.33 (0.30–0.36) against 0.38 (0.23–0.46) for the original's 8 trainings, inside the original's spread.
- **Variance head:** calibrated, at 1.01× the true posterior variance at t < 10.

It also gets there sooner, with KL 0.26 already at 3,000 epochs. Its modes are somewhat too narrow (0.76× width), consistent with the sampler shrinkage noted in 7c.

The Gaussian8 conclusions replicate.

- **Plain mean prediction is slow.** At 3,000 epochs it reaches 53% in-support. At 10,000 it reaches 97.5%, but still covers only 22 of 25 modes, and the modes are smeared (1.22× width).
- **The skip connection fixes it given the budget.** The deterministic μ − xₜ model reaches 99.8%, and the VNN μ − xₜ + variance model reaches 99.4% in-support with the best-shaped modes (0.99× width, KL 0.32). It is far behind at 3,000 epochs (20% in-support), the same ~10× slowdown seen on Gaussian8.

**An open observation.** Adding a learned variance head to a *deterministic* ε-model makes its modes narrower (0.64×) and its KL worse (0.70 against 0.37 with fixed variance). The *VNN* with the same heads does not show this (KL 0.33), and the trunk-noise-off VNN sits in between (0.62). The VNN's live noise therefore appears to act as a useful regulariser. We have not yet tested why.

**W&B.** All 21 gaussian25 runs, plus the Gaussian8 VNN runs, are in project `vnn_param_study` (entity `asgersong-aarhus-university`), grouped `gaussian25/<design>` and `gaussian8/<design>`. Each run logs training losses, in-support / KL / mode coverage at every evaluation, ε-error by timestep, variance calibration and a sample scatter.
"""

ONEPASS_SAMPLES = r"""
**How to read it.**

- **Plain μ + σ²** (orange rows) behaves the same with or without the VNN. Early on, the samples drift off to one side or smear into an arc, and at 1,000 epochs almost nothing is on a mode. By 3,000 epochs the 8 modes have formed, but they are wide. This seed of the noise-off VNN reached 85%, and the 3-seed mean is 65 ± 20%.
- **μ − xₜ + σ²** (yellow rows) looks just as broken at 300 and 1,000 epochs (0–17% in-support). By 3,000 epochs it gives 8 tight modes (97–98%) on every network (deterministic, VNN noise off and VNN live noise). Live VNN noise makes the slow start worse, and at 300 epochs the samples are a diffuse cloud.
- **On Gaussian25,** the VNN μ − xₜ + σ² model is still a cloud at 3,000 epochs (7% in-support) and forms 25 clean modes by 10,000 (99%). The VNN that predicts noise is already at 94% at 1,000 epochs. This is the same ~10× slowdown as on Gaussian8.

A VNN that outputs the mean and the variance directly therefore generates the correct Gaussians, as long as the mean has the skip connection and gets the full training budget.
"""

MATH_A = r"""
### A. Shared setup (all figures)

**Data.** A mixture of $K$ equal-weight Gaussians, normalised to unit standard deviation,
$$p(x_0) = \frac{1}{K}\sum_{k=1}^{K} \mathcal N(m_k, s^2 I).$$
Gaussian8 has $K=8$ modes on a ring with $s = 0.0141$. Gaussian25 has $K = 25$ on a $5\times5$ grid with $s = 0.0177$.

**Forward (noising) process.** Linear schedule with $\beta_t$ from $10^{-3}$ to $0.2$, $T = 1000$, $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \prod_{s\le t}\alpha_s$,
$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).$$

**True reverse-step mean**, the mean of the posterior $q(x_{t-1}\mid x_t,x_0)$:
$$\tilde\mu = c_1 x_0 + c_2 x_t = A\,x_t - c\,\epsilon,$$
$$c_1 = \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},\quad c_2 = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\quad A = \frac{1}{\sqrt{\alpha_t}},\quad c = \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}.$$
The second form follows by substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ and using $\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1-\bar\alpha_t$.

**Parameterisations.** The network outputs $f(x_t,t)$.

| | $f$ should equal | next-step mean $\hat\mu$ | implied noise $\hat\epsilon = (A x_t - \hat\mu)/c$ |
|---|---|---|---|
| ε | $\epsilon$ | $A x_t - c f$ | $f$ |
| x₀ | $x_0$ | $c_1 f + c_2 x_t$ | $(x_t - \sqrt{\bar\alpha_t}\,f)/\sqrt{1-\bar\alpha_t}$ |
| μ | $\tilde\mu$ | $f$ | $(A x_t - f)/c$ |
| μ − xₜ | $\tilde\mu - x_t$ | $x_t + f$ | $((A-1)x_t - f)/c$ |
| μ − A(t)xₜ | $\tilde\mu - A x_t = -c\,\epsilon$ | $A x_t + f$ | $-f/c$ |

**Sampler** (ancestral DDPM). Start from $x_T\sim\mathcal N(0,I)$. For $t = T-1,\dots,1$,
$$x_{t-1} = \hat\mu(x_t,t) + \sigma_t z,\qquad z\sim\mathcal N(0,I).$$
At the final step it outputs $\hat\mu$ with no added noise. The step variance is either fixed, $\sigma_t^2 = \beta_t$ (the authors' "fixed-large"), or learned, $\sigma_t^2 = 10^{-6} + \tilde\beta_t e^{v(x_t,t)}$, where $\tilde\beta_t = \beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$ is the true posterior variance.

**Metrics.**
- *In-support:* $\min_k \lVert x - m_k\rVert < 6\hat\sigma$, where $\hat\sigma$ is the data's per-dimension spread around its nearest mode. The hallucination rate is $1-$ in-support.
- *Modes covered:* modes holding more than 2% of the samples.
- *Histogram KL:* $\mathrm{KL}(p_\text{data}\,\Vert\,p_\text{gen}) = \sum_b p_b \log(p_b/q_b)$ on a $B\times B$ grid, with $B = \lfloor\sqrt{n/10}\rfloor$. Values below about 0.25 are within estimator noise.
"""

MATH_B = r"""
### B. Formulas behind each figure

**Section 2, the exact denoiser samples identically.** For a Gaussian mixture, with $v_t = \bar\alpha_t s^2 + 1 - \bar\alpha_t$,
$$p(k\mid x_t) \propto \mathcal N(x_t;\sqrt{\bar\alpha_t}\,m_k, v_t I),\qquad \mathbb E[x_0\mid x_t,k] = m_k + \frac{\sqrt{\bar\alpha_t}\,s^2}{v_t}\big(x_t - \sqrt{\bar\alpha_t}\,m_k\big),$$
$$\mathbb E[x_0\mid x_t] = \sum_k p(k\mid x_t)\,\mathbb E[x_0\mid x_t,k],\qquad \mu^* = \mathbb E[x_{t-1}\mid x_t] = c_1\,\mathbb E[x_0\mid x_t] + c_2\,x_t,$$
where the last step holds because $\tilde\mu$ is linear in $x_0$. Writing $\mu^*$ in each parameterisation (inverting the $\hat\mu$ column) gives exact affine re-expressions of the same $\mu^*$, so all five sample identically, to about $10^{-7}$. Every parameterisation can therefore represent the optimal model.

**Section 3, the share of μ that carries the signal.** In $\tilde\mu = A x_t - c\,\epsilon$ the first term is fully determined by the input. Only the second term holds what the network must learn. Its relative size is
$$\frac{c}{A} = \frac{\beta_t}{\sqrt{1-\bar\alpha_t}},$$
about 2–3% for $t<100$, 10% at $t=500$ and 20% at $t=999$.

**Section 4, tolerance to output error, measured on the perfect model (both figures).**
- *Sensitivity.* Perturb the optimal output and sample. Relative error is $\hat f = f^* + \delta\,\mathrm{rms}(f^*)\,z$ and absolute error is $\hat f = f^* + \delta z$.
- *Amplification.* This is exact, because every map is affine.

| | $\partial\hat\epsilon/\partial f$ | relative amplification $\lvert\partial\hat\epsilon/\partial f\rvert\cdot\mathrm{rms}(f^*)/\mathrm{rms}(\epsilon^*)$ |
|---|---|---|
| ε | $1$ | $1$ |
| x₀ | $-\sqrt{\bar\alpha_t}/\sqrt{1-\bar\alpha_t} = -\sqrt{\mathrm{SNR}_t}$ | $\approx\sqrt{\mathrm{SNR}_t}$, which is 35 at $t=0$, 7 at $t=10$ and below 1 for $t>100$ |
| μ | $-1/c$ | $\approx A/c$, which is 35–69 for $t\le 100$ and still 4 at $t=999$ |
| μ − xₜ | $-1/c$ | $\approx \lVert(A-1)x_t - c\epsilon\rVert / (c\lVert\epsilon\rVert)$, small |
| μ − A(t)xₜ | $-1/c$ | $1$ |

**Section 5, learning curves and sample grid.** The authors' network with fixed variance. Each example draws one random $t$, and the loss is one of
$$\underbrace{\lVert\text{target} - f\rVert^2}_{\text{own loss}},\qquad \underbrace{\lVert\hat\epsilon - \epsilon\rVert^2 = \lVert\hat\mu - \tilde\mu\rVert^2/c^2}_{\text{ε-equivalent}},\qquad \underbrace{\lVert\hat\mu - \tilde\mu\rVert^2/(2\beta_t)}_{\text{true-bound (Section 6)}}.$$
All three have the same optimum and differ only in a per-timestep weight. $1/c^2$ is about 1,000–2,400 for $t<100$ and 20 at $t=999$.

**Section 5, implied-noise error by timestep.** The plot shows $\mathbb E\lVert\hat\epsilon - \epsilon\rVert^2$ per timestep bucket, on fresh noised data. A value of 1 is chance (always predicting zero noise). The Bayes floor is the perfect model's error, which cannot be reduced because $\epsilon$ is not fully determined by $x_t$,
$$\mathbb E\lVert\epsilon^* - \epsilon\rVert^2 = \frac{\bar\alpha_t}{1-\bar\alpha_t}\,\mathbb E\,\mathrm{tr}\,\mathrm{Var}[x_0\mid x_t].$$
It is 0.044 at $t$ 0–10 and 0.37 at $t$ 10–50.

**Section 6, attempts to rescue mean prediction.** The same losses with architecture changes (no final LayerNorm, unshared layers, width 512, learning rate ×3 or ÷3) and the true-bound loss.

**Section 6, copy test.** A network is trained to output only the copy part of $\mu$, $f\to A x_t$, with the loss in implied-noise units, $\lVert(f - A x_t)/c\rVert^2$. Its residual is compared with the trained ε-model's total error. Copying turns out to be cheap, so it is not the source of the difficulty.

**Section 7, mean and variance in one forward pass (dot plot, table and sample grid).** Two heads $(f, v)$ are trained with the hybrid loss of Improved DDPM,
$$\mathcal L = \lVert\hat\epsilon(f) - \epsilon\rVert^2 + \lambda\,\mathcal L_\text{vb},\qquad \mathcal L_\text{vb} = \begin{cases}\mathrm{KL}\big(\mathcal N(\tilde\mu,\tilde\beta_t)\,\Vert\,\mathcal N(\mathrm{sg}[\hat\mu],\hat\sigma^2)\big)/\ln 2, & t>0,\\ -\log\mathcal N\big(x_0;\mathrm{sg}[\hat\mu],\hat\sigma^2\big)/\ln 2, & t=0,\end{cases}$$
with $\hat\sigma^2 = \tilde\beta_t e^{v}$ and $\lambda = 1$, which equals the paper's 0.001 on the sum over $T = 1000$ steps. $\mathrm{sg}[\cdot]$ stops the gradient, so $\mathcal L_\text{vb}$ trains only $v$. The table's "variance ÷ true" column is $\mathbb E[\hat\sigma^2/\tilde\beta_t]$, and its optimum is derived in C2.

**Section 7b, hallucination detection.** The live-noise ε VNN, with $K = 16$ extra forward passes at every step.
$$S_\text{VNN} = \operatorname*{mean}_{t<8}\ \operatorname*{mean}_{d}\ \operatorname*{std}_{k=1..K}\ \hat\epsilon^{(k)}_d,\qquad H_\text{Aithal} = \operatorname*{mean}_d\ \operatorname*{Var}_{t<8}\ \hat x_{0,d}^{(t)},\quad \hat x_0^{(t)} = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}.$$
AUROC is the probability that a random hallucinated sample scores higher than a random in-support one.

**Section 7c, shape check.** Width is the mean over modes and dimensions of the samples' standard deviation around their mode, divided by $s$. "Within $r\sigma$" is the share of in-support samples with $\lVert x - m_\text{nearest}\rVert < r s$. For an exact 2-D Gaussian
$$P(R<r) = 1 - e^{-r^2/2}\ \Rightarrow\ 39.3\%,\ 86.5\%,\ 98.9\%\ \text{for } r = 1, 2, 3.$$
Even the perfect model comes out at 0.53× width, because two sampler effects combine.
- The last step outputs the posterior mean $\mathbb E[x_0\mid x_{t=0}]$, which shrinks each mode by about $\sqrt{\bar\alpha_0 s^2/(\bar\alpha_0 s^2 + \beta_0)}$. On its own that would give 0.41×.
- The fixed-large variance $\beta_t > \tilde\beta_t$ widens the earlier steps.

**Section 7d, Gaussian25.** The same formulas at the paper's recipe (10,000 epochs and 100k samples), compared with the original authors' 8 independent generation-0 trainings.
"""

MATH_C = r"""
### C. Why it works: three results

**C1. Mean prediction is slow because of conditioning.** Every mean-type output has $\lvert\partial\hat\epsilon/\partial f\rvert = 1/c(t)$, which is 30–50 for $t<100$. Trained networks make errors roughly proportional to the size of their output (the relative-error model of Section 4), so the implied-noise error is about $(1/c)\,\mathrm{rms}(f)\,\delta$.
- *Plain μ.* $\mathrm{rms}(f)\approx\mathrm{rms}(A x_t)\approx 1$, so errors are amplified about $A/c$ times, 30–50 at low noise. The network would need about 50× better relative precision than an ε-network to sample equally well.
- *Skip $\mu - A x_t$.* $f = -c\,\epsilon$, so $\mathrm{rms}(f) = c$ and the amplification is 1, the same as for ε.
- *Naive skip $\mu - x_t$.* Close to that, since $A - 1\approx\beta_t/2$ is small at low $t$.

This is EDM's preconditioning principle (Karras et al. 2022), which chooses the output so that its target has unit-scale, input-independent size at every $t$. The ε target satisfies this by construction ($\mathrm{Var}\,\epsilon = I$ at every $t$). Loss weighting cannot fix plain μ (Section 5, 39% against 42% in-support), because it changes which timesteps matter but leaves the size of the relative error unchanged. *Open point.* C1 explains the final precision, and why the skip versions reach parity at 10,000 epochs. It does not fully explain why the skip versions also start slowly (Section 7 sample grid).

**C2. The learned variance converges to the right value.** For a fixed mean, minimise the expected KL over $\sigma^2$ (per dimension),
$$\frac{\partial}{\partial\sigma^2}\,\mathbb E\Big[\log\sigma^2 + \frac{\tilde\beta_t + (\tilde\mu - \hat\mu)^2}{\sigma^2}\Big] = 0\ \Rightarrow\ \sigma^{2*} = \tilde\beta_t + \mathbb E\big[(\tilde\mu - \hat\mu)^2\mid x_t\big].$$
For a perfect mean this is $\tilde\beta_t + c_1^2\,\mathrm{Var}[x_0\mid x_t] = \mathrm{Var}[x_{t-1}\mid x_t]$, the true reverse-step variance, which is never below $\tilde\beta_t$. For an imperfect mean it absorbs the model's own error.
- This is why every design gives $\hat\sigma^2/\tilde\beta_t\approx 1.00$–$1.02$, even those with a poor mean (Section 7 table).
- It is also why the variance head cannot detect hallucinations. It measures the spread of $x_{t-1}$ given $x_t$, which comes from the data and the diffusion process rather than from the model's uncertainty.
- *Why μ on its own loss collapses once a variance head is added.* Its mean term is $\lVert\hat\mu - \tilde\mu\rVert^2 \approx c^2\lVert\hat\epsilon - \epsilon\rVert^2\approx 10^{-4}$, while $\mathcal L_\text{vb} = O(10^{-2}$–$1)$, so the shared network serves the variance term. The ε-equivalent loss multiplies the mean term by $1/c^2\approx 2{,}500$, which restores the balance.

**C3. What the VNN's randomness is, and why MSE suppresses it.** Each variational layer (Oleksiienko et al.) computes
$$y = W_m h + b_m + (W_s h + b_s)\odot\xi,\qquad \xi\sim\mathcal N(0,I)\ \text{fresh on every pass},$$
so the noise is on each layer's outputs (activations), with a learned, input-dependent scale. The output layer's two maps are read without noise as the heads, $f = W_m^\text{out}h$ and $v = W_s^\text{out}h$. The hidden-layer noise makes $f(x_t,t;\xi)$ random. For the mean head,
$$\mathbb E_\xi\lVert\epsilon - f(\xi)\rVert^2 = \lVert\epsilon - \mathbb E_\xi f\rVert^2 + \mathrm{tr}\,\mathrm{Var}_\xi[f].$$
The second term is never negative and is minimised at zero noise, so the objective only ever penalises spread across passes. Oleksiienko et al. also train VNNs with the task loss alone, so this applies to standard VNN training and not only to our setup.
- Whatever spread remains marks where the network has not yet shrunk its noise. There is no reason to expect it to track the model's error.
- This plausibly explains why $S_\text{VNN}$ is informative (AUROC 0.89) but weaker than trajectory variance (0.975).
- Useful uncertainty would require departing from standard VNN training, either with a Bayes-by-Backprop-style KL term on the noise scales or with a term that rewards $\mathrm{Var}_\xi[f]\approx\mathbb E\lVert\epsilon - f\rVert^2$.
"""
