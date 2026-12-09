"""Markdown narrative for vb_prior_study.ipynb (built by make_notebook_vbkl.py)."""

SUMMARY = r"""
**Question.** Two follow-ups to the parameterisation study. Does training on the variational bound (VB) change its results? And can KL terms, the diffusion KL or a Bayes-by-Backprop-style prior on the VNN's noise, make the VNN's uncertainty more useful?

**Answer, in six points.**

1. **The VB losses change the speed of training and leave the end point almost unchanged.** At 3,000 epochs VB speeds up plain μ (42% → 67% in-support) and slows ε, x₀ and the skip versions, which are still climbing steeply. By 10,000 epochs every parameterisation reaches 98.8–100% under every loss, within about a point of its ε-equivalent run. Plain μ keeps a small advantage under VB (94% → 98%), and x₀ covers its modes more evenly. The conclusions of the parameterisation study stand (Section 2).
2. **On the VNN the choice of mean loss does not improve the uncertainty signal.** The best spread AUROC without a prior stays at 0.89, from the original configuration (ε-equivalent loss with the KL variance head). The full bound gives the best plain-μ VNN at 3,000 epochs (86%), still short of ε (Section 3).
3. **A narrow prior on the VNN's noise scales improves its spread as a hallucination detector, and the improvement holds on fresh seeds.** With prior scale σ_p = 0.3 and weight β = 0.01, chosen on seeds 0–2, the AUROC on five new seeds rises from 0.81 to **0.91**, on every seed, with no cost in sample quality. The 0.976 measured on the selection seeds was optimistic (Section 4).
4. **Trajectory variance stays the better detector at 3,000 epochs.** On the same fresh-seed models Aithal et al.'s score reaches 0.97, ahead of the VNN spread on every seed.
5. **At 10,000 epochs Gaussian8 no longer separates the detectors.** The converged ε VNN makes about ten times fewer hallucinations (0.1%), and the VNN spread flags them with AUROC 0.994 without a prior and 0.997 with it, level with trajectory variance (0.996). The prior matters for models that are still training, and a harder dataset is needed to compare detectors at convergence (Section 4).
6. **On Gaussian25 the VNN spread catches up with trajectory variance and then overtakes it.** With the prior chosen on Gaussian8 and not retuned, the two are level at 3,000 epochs (0.963 against 0.964). At 10,000 epochs the spread scores 0.991 against 0.984 and is ahead on every seed, with or without the prior (Section 5).

Gaussian8 in Sections 2–4, with 3 seeds per design for the losses and 5 fresh seeds (10–14) for the prior confirmation. Gaussian25 in Section 5, with 5 seeds.
"""

SETUP = r"""
## 1. What was asked, and the losses compared

The supervisor asked for two follow-ups to the parameterisation study (`parameterization_study.ipynb`).

1. **Train on the variational bound (VB)** and check whether the results change.
2. **Train the VNN under the KL losses**, comparing the diffusion KL with the earlier mean-only loss, and add a KL to a prior on the VNN's noise scales as in Bayes-by-Backprop.

Write the reverse-step mean as $\tilde\mu = A_t x_t - c_t\,\epsilon$ with $A_t = 1/\sqrt{\alpha_t}$ and $c_t = \beta_t/(\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t})$. Any network output implies a noise estimate $\hat\epsilon = (A_t x_t - \hat\mu)/c_t$, so that $\lVert\hat\mu - \tilde\mu\rVert^2 = c_t^2\,\lVert\hat\epsilon - \epsilon\rVert^2$. The losses are

| name | per-step loss | variance |
|---|---|---|
| ε-equivalent (all earlier results) | $\lVert\hat\epsilon - \epsilon\rVert^2$ | fixed $\beta_t$, or a learned head trained by the KL below |
| VB loss | $\lVert\hat\mu - \tilde\mu\rVert^2 / (2\beta_t) = \frac{c_t^2}{2\beta_t}\lVert\hat\epsilon - \epsilon\rVert^2$ | fixed $\beta_t$, or the learned head |
| full VB bound | $\mathrm{KL}\big(\mathcal N(\tilde\mu, \tilde\beta_t)\,\Vert\,\mathcal N(\hat\mu, \hat\sigma^2)\big)$, NLL at $t = 0$ | learned together with the mean |
| KL variance head | the same KL with a stop-gradient on $\hat\mu$, added with weight 1 | trains only $\hat\sigma^2 = \tilde\beta_t e^{v}$ |

The VB loss is the bound's mean term for a fixed variance $\beta_t$, i.e. DDPM's "true variational bound" setting. The full bound is Improved DDPM's $L_\text{vlb}$ on its own. The weight $c_t^2/(2\beta_t) = \beta_t/(2\alpha_t(1-\bar\alpha_t))$ is about ½ at small $t$ and about $\beta_t/2 \approx 0.01$ at large $t$, so both VB losses put roughly 50× more relative weight on the low-noise steps than the ε-equivalent loss does.

Everything else matches the parameterisation study. The data is Gaussian8 (Gaussian25 in Section 5), training runs for 3,000 epochs (10,000 in Sections 2b and 4b), there are 3 seeds per design (5 fresh seeds in Section 4b), and a sample is in-support if it lies within 6σ of a mode. Hallucination detection uses 16 extra forward passes per step on 20,000 samples and 2 sampling seeds per model, as in Section 7b of the parameterisation study.
"""

VB = r"""
**At 3,000 epochs the VB losses help plain μ prediction and leave every other parameterisation behind.** With a fixed variance, plain μ rises from 42% to 67% in-support. With a learned variance it rises from 52% (ε-equivalent loss with the KL head) to 74% (full bound). The seed spread is large (± 16–33 points), so the size of the gain is uncertain. For ε, x₀ and the two skip versions, every VB variant is behind the ε-equivalent loss at 3,000 epochs, by 1–4 points for ε and up to 36 points for μ − xₜ under the full bound.

**So far the gaps are a matter of speed.** The VB runs are still climbing steeply at 3,000 epochs. μ − xₜ under the full bound goes from 8% at 1,000 epochs to 61% at 3,000, and the skip-connected μ from 15% to 72% (table columns @1,000 and @3,000). The ε-equivalent runs behaved the same way earlier in the study, where μ − xₜ was at 93% after 3,000 epochs and 99.9% after 10,000. Every loss here is minimised by the true posterior mean at every step, so with enough training they all share the same optimum. The weighting changes the route there and may leave a small difference in where the remaining error falls. Section 2b measures the end point.

The sample grid shows how each run looks at 3,000 epochs. Under VB the skip versions and ε scatter more points between neighbouring modes. x₀ fails in a distinctive way, with a thin line of hallucinations joining each pair of neighbouring modes into an octagon. Plain μ under the ε-equivalent loss gives broad, smeared modes, and VB tightens them.

The weighting from Section 1 explains the pattern. VB moves weight onto the low-noise steps. Plain μ fails at exactly those steps and gains from the extra weight. The other parameterisations already learn them quickly and are slowed down at large t instead. This agrees with DDPM's ablation, where mean prediction worked only with the true bound, and with Nichol & Dhariwal's finding that the bound on its own is harder to optimise than the simple loss.

VB speeds up plain μ and slows the others down. Section 2b shows that all of them converge.
"""

VB10K = r"""
**Every parameterisation converges under every loss.** By 10,000 epochs all 25 combinations reach 98.8–100% in-support with all 8 modes covered. The VB runs catch up between 3,000 and 6,000 epochs. A small gap remains for the skip versions under the full bound (98.8% against 99.9% for the ε-equivalent loss), comparable to the seed spread and still shrinking between 6,000 and 10,000 epochs.

**Plain μ still does slightly better under VB.** With a fixed variance it reaches 97.8% against 94.1%, and with a learned variance 99.6% (VB loss + KL head) against 98.9%. The weighting that helps plain μ early on also helps it finish.

**x₀ covers its modes more evenly under VB.** Its histogram KL falls from 3.4 (ε-equivalent loss, fixed variance) to 1.5–1.9 under the VB losses. The ε-equivalent loss puts little weight on the low-noise steps, where x₀ prediction decides which mode a sample lands in. This is the uneven mode occupancy noted for x₀ in the parameterisation study. All other parameterisations have histogram KL between 0.3 and 0.8 under every loss.

The conclusions of the parameterisation study stand. Mean prediction converges more slowly than ε prediction, the skip parameterisations close the gap, and VB changes the speed much more than the result.
"""

VNN = r"""
**The VNN repeats the pattern.** At 3,000 epochs the ε VNN does best with the ε-equivalent loss (98.6–99.3%) and is a few points behind under VB. For plain μ the full bound gives the best μ VNN so far, 86% in-support with all 8 modes, against 64–71% with the ε-equivalent loss. That is still well short of ε.

**None of these losses makes the VNN's spread a better detector.** The best spread signal (AUROC 0.89 for the x̂₀ spread) comes from the ε-equivalent loss with the KL head, the configuration of the parameterisation study. Without a variance head (fixed variance) the spread flags hallucinations less well (0.71), so training the head seems to shape the trunk noise. The μ VNNs stay at 0.55–0.68, close to chance, since their errors are too large for the spread to single out the hallucinations. On every model Aithal et al.'s trajectory variance does better than the spread.

This is what the analysis predicts. For a task loss alone, $\mathbb E_\xi\lVert\epsilon - f(\xi)\rVert^2 = \lVert\epsilon - \mathbb E_\xi f\rVert^2 + \mathrm{tr}\,\mathrm{Var}_\xi[f]$, so the spread between passes is only ever penalised. Changing the weighting over t does not change this. A term that rewards spread is needed, which is what Section 4 adds.
"""

PRIOR_INTRO = r"""
## 4. A prior KL on the VNN's noise scales

Bayes-by-Backprop adds a KL to a prior so that the posterior keeps some spread, but it needs a distribution over the weights. This VNN (Oleksiienko et al.) has deterministic weights and puts its noise on the activations, $a = m + s\odot\xi$ with $\xi\sim\mathcal N(0, I)$ on every pass. The closest analogue is a KL per trunk activation to a prior $\mathcal N(0, \sigma_p^2)$, keeping only the part that acts on the noise scale,

$$\mathcal L_{\text{prior}} = \frac{1}{U}\sum_{\text{units}} \tfrac12\Big[\frac{s^2}{\sigma_p^2} - 1 - \log\frac{s^2}{\sigma_p^2}\Big], \qquad \mathcal L = \mathcal L_{\text{task}} + \beta_{\text{KL}}\,\mathcal L_{\text{prior}}.$$

It is minimised at $|s| = \sigma_p$, so it pulls the noise scales up from the small values the task loss drives them to (trained trunk scales are 0.01–0.65). The $m^2/\sigma_p^2$ term of the full KL is dropped because trunk activations reach $|m|\approx 19$, so that term would dominate the loss. This makes the method "BBB-style" rather than Bayes-by-Backprop proper. With $\beta_\text{KL} = 0$ it is the VNN of Section 3.

Section 4a is the selection sweep on seeds 0–2. It uses the ε VNN with the ε-equivalent loss and KL head (the best configuration in Section 3), with $\beta_\text{KL}$ from $10^{-4}$ to $0.1$ and $\sigma_p \in \{0.3, 1, 3\}$. The table also has the full-bound VNN and the μ VNNs at $\sigma_p = 1$. Section 4b tests the chosen setting on five fresh seeds and at 10,000 epochs.
"""

PRIOR = r"""
**On the selection seeds the prior makes the VNN's spread informative, and a narrow prior does it for free.** At σ_p = 1, the AUROC of the x̂₀ spread rises with the prior weight from 0.89 (β = 0) to 0.965 at β = 0.01, then falls again (0.90 at β = 0.03, 0.89 at β = 0.1). Sample quality falls steadily over the same range, from 99.3% to 95.0% in-support and from 0.70% to 4.8% hallucinations. A narrower prior, σ_p = 0.3, gives the best result of the sweep. At β = 0.01 the AUROC is **0.976 ± 0.009** (ε spread over all steps 0.948), and in-support and hallucination rates are unchanged from β = 0 (99.3%, 0.66%). A wider prior, σ_p = 3, costs quality quickly (93.7% at β = 0.03).

The trunk noise scales show what the prior does. Trained without it, the average |s| is about 0.4, with many units near 0.01–0.03. At σ_p = 0.3 the average settles at about 0.28. The prior mainly lifts the units the task loss had shrunk to almost nothing, so every unit keeps some noise. At σ_p = 1 and 3 it inflates the noise to about 0.9 and 2.5, which degrades the mean prediction and with it the samples. More noise is not better. What helps is noise spread evenly across the network.

**Trajectory variance improves too.** On the same models Aithal et al.'s metric rises from 0.975 to 0.990 at the best setting, so it stays ahead of the VNN spread. Both scores fall together when the prior is too strong. The prior seems to make the model's mistakes easier to see for either score, possibly because noisy training smooths how the network behaves around the modes.

**The other models gain less.** The full-bound ε VNN improves from 0.78 to 0.93 at β = 10⁻³ but loses sample quality fast above that (79% in-support at β = 0.01). The μ VNNs stay at 0.55–0.66 whatever the prior, because their errors are too large for any spread to single out the hallucinations.
"""

CONFIRM = r"""
**On fresh seeds the improvement holds and the headline number shrinks.** At 3,000 epochs the pre-selected setting (σ_p = 0.3, β = 0.01) raises the AUROC of the x̂₀ spread from 0.813 to 0.909 on seeds 10–14. Every seed improves, by 0.01 to 0.21. Sample quality improves slightly as well, with hallucinations falling from 1.25% to 0.78%. The wide prior from Section 4a (σ_p = 1, β = 0.01) gains less (0.870) and produces more hallucinations (1.79%).

The 0.976 measured on seeds 0–2 does not carry over. Part of the gap is the expected optimism of picking the best of 9 settings. The rest is that seeds 10–14 are harder for every score. Without a prior the spread scores 0.813 against 0.894 on seeds 0–2, and trajectory variance 0.929 against 0.975.

**The finer grid shows a broad plateau.** Prior scales from 0.2 to 0.5 with weights 0.01–0.02 all score 0.89–0.92, well within the seed spread. A weaker prior (β = 0.003) or a narrower one (σ_p = 0.1) does a little worse. σ_p = 0.5, β = 0.01 is nominally highest (0.919), but choosing it now would be a new selection on these seeds.

**Trajectory variance is ahead on every seed.** On the prior-trained models it scores 0.969 against 0.909 for the spread, with the largest gap on seed 11 (0.94 against 0.75).

**At 10,000 epochs every detector is close to perfect.** Converged models hallucinate far less (0.13% without a prior, 0.11% with it, against 1.25% and 0.78% at 3,000 epochs). The spread then scores 0.994 without a prior and 0.997 with it, and trajectory variance 0.996 for both. The prior's advantage mostly disappears, though it still shows in the ε spread over all steps (0.968 → 0.989) and makes the scores more consistent across seeds. The wide prior is worse at convergence too (0.955), since it keeps the trunk noise near 0.9 where σ_p = 0.3 holds it near 0.29.

These AUROCs rest on few hallucinations, between 4 and 51 per sampling run, which are probably the easiest cases. Gaussian8 at convergence leaves too little headroom to rank the detectors.
"""

CONCLUSIONS = r"""
**For the supervisor's two questions.**

1. **Training on the variational bound does not change the conclusions.** It changes how fast each parameterisation trains, speeding up plain μ and slowing the others, by the mechanism the analysis predicts. At 10,000 epochs all of them converge to within about a point of each other. VB leaves plain μ slightly ahead and spreads x₀ more evenly over the modes.
2. **Changing the VNN's mean loss does not help its uncertainty. Adding a prior on its noise scales does.** This matches the analysis (Section 3). A task loss only ever penalises the spread between passes, so a term that rewards spread is needed. On fresh seeds a narrow prior raises the spread's AUROC from 0.81 to 0.91 at 3,000 epochs with no cost in sample quality.

**What the detectors show on each dataset.**

- **On Gaussian8 the VNN spread does not beat trajectory variance.** It is behind at 3,000 epochs (0.91 against 0.97 on fresh seeds) and level at 10,000 epochs, where both are near perfect and the dataset is too saturated to rank them.
- **On Gaussian25 the VNN spread is ahead once trained.** It is level with trajectory variance at 3,000 epochs when the prior is used and ahead on every seed at 10,000 epochs (0.991 against 0.984). This is the first setting where the VNN's uncertainty does better than the baseline.

**What the results do not show yet.**

- **The Gaussian25 lead is small and rests on few hallucinations**, about 45–75 per sampling run at 10,000 epochs. It holds on 25 of 26 sampling runs but has not been checked on fresh seeds.
- **Both datasets are 2D mixtures of Gaussians.** Whether the result carries over to images is open.
- **The prior acts on activations, not weights.** A true Bayes-by-Backprop VNN with weight noise is a different model and may behave differently.

**Next steps, in order.**

1. Move to SIMPLE SHAPES, where the VNN's spatial uncertainty map is the argument the project rests on. If more evidence on toy data is wanted first, repeat Gaussian25 on fresh seeds.
2. Keep the prior at σ_p = 0.3, β = 0.01, and treat σ_p between 0.2 and 0.5 as equivalent.
3. Test whether combining the VNN spread with trajectory variance beats either one.
"""

G25_INTRO = r"""
## 5. Gaussian25

Gaussian8 at convergence leaves too few hallucinations to rank the detectors. Gaussian25 (Aithal et al.'s 5 × 5 grid of modes) has more boundaries between modes and so more room for interpolation. The model is the ε VNN with the ε-equivalent loss and KL head, as in Section 4b, trained on 100,000 points with batch size 10,000, as in the parameterisation study's Gaussian25 runs. The prior settings are the ones chosen on Gaussian8 and were not retuned. There are 5 seeds for no prior and σ_p = 0.3, and 3 seeds for σ_p = 1. Each AUROC averages 2 sampling runs of 30,000 samples per model. In-support is measured on 100,000 samples.
"""

G25 = r"""
**At 3,000 epochs the prior brings the VNN spread level with trajectory variance.** Without the prior the x̂₀ spread scores 0.948 and trajectory variance 0.966, with the spread behind on 4 of 5 seeds. With σ_p = 0.3, β = 0.01 the spread rises to 0.963 and trajectory variance stays at 0.964. The prior improves the spread on 4 of 5 seeds, and seed 4 drops from 0.977 to 0.965. The wide prior is lower on both scores (0.939 and 0.950) and doubles the hallucination rate (1.48% against 0.68%).

**At 10,000 epochs the VNN spread is ahead on every seed.** It scores 0.991 with or without the prior (0.993 for σ_p = 1), against 0.977–0.984 for trajectory variance. On Gaussian8 at the same point the two were level (0.994–0.997 against 0.996). All runs cover 25 of 25 modes with 99.6–99.9% in-support.

**Trajectory variance seems to suffer more from the prior than the spread does.** The prior-trained models hallucinate slightly more at 10,000 epochs (0.25% and 0.39% against 0.15%). Trajectory variance falls as that rate rises (0.984, 0.977, 0.972), while the spread stays at 0.991–0.993.

The sample grid shows where the hallucinations are. Most lie on the straight lines between neighbouring modes, the mode interpolation Aithal et al. describe, and a few sit just outside a mode.

The lead at 10,000 epochs is small (0.007 without the prior) and rests on about 45–75 hallucinations per sampling run. It is consistent, holding on 25 of the 26 sampling runs across the three settings. The prior setting was chosen on another dataset, so these numbers are not inflated by selection.
"""
