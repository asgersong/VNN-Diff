import math
import torch
from .. import diffusion
from ..functions import normal_kl, continuous_gaussian_loglik, flat_mean
from .vnn_toy_model import sigma_off


class GaussianDiffusion(diffusion.GaussianDiffusion):

    def __init__(
            self,
            betas,
            model_mean_type,
            model_var_type,
            loss_type,
            mc_samples=16,
            mc_samples_eval=16,
            vnn_floor=1e-6,
            vnn_sample_mode="k-mean",
            vnn_sample_split=False,
            vnn_mean_weight="schedule",
            vlb_weight=None,
            **kwargs
    ):
        super().__init__(betas, model_mean_type, model_var_type, loss_type, **kwargs)
        self.mc_samples = mc_samples
        self.mc_samples_eval = mc_samples_eval
        self.vnn_floor = vnn_floor
        self.vnn_sample_mode = vnn_sample_mode
        self.vnn_sample_split = vnn_sample_split
        assert vnn_mean_weight in ("schedule", "model")
        self.vnn_mean_weight = vnn_mean_weight
        # paper-faithful default: lambda = 0.001 on the full-sum L_vlb is T/1000 on
        # the per-t bits-per-dim term (= 1 at T = 1000)
        self.vlb_weight = (self.timesteps / 1000.0) if vlb_weight is None else float(vlb_weight)
        if self.loss_type in ("vnn_ddpm", "vnn_hybrid"):
            assert self.model_var_type == "fixed-small", \
                "vnn_ddpm anchors the learned variance to the posterior variance; run with --model-var-type fixed-small"
            # the floor must sit strictly below every KL anchor, otherwise the KL
            # gradient on mc_var is nonnegative everywhere and the spread collapses
            min_posterior_var = float(self.posterior_var[1:].min())
            assert self.vnn_floor < min_posterior_var, \
                f"vnn_floor={self.vnn_floor:g} must be < min_t posterior variance ({min_posterior_var:.3e})"
            assert self.mc_samples >= (4 if self.vnn_sample_split else 2)
            assert self.vnn_sample_mode == "epistemic" or self.mc_samples_eval >= 2

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        coef1 = self._extract(self.sqrt_alphas_bar, t, x_0)
        coef2 = self._extract(self.sqrt_one_minus_alphas_bar, t, x_0)
        return coef1 * x_0 + coef2 * noise

    def p_mean_var(self, denoise_fn, x_t, t, clip_denoised, return_pred):
        if self.loss_type in ("vnn_ddpm", "vnn_hybrid"):
            return self._p_mean_var_vnn(denoise_fn, x_t, t, return_pred)
        B, D = x_t.shape
        out = denoise_fn(x_t, t)

        if self.model_var_type == "learned":
            assert all(out.shape == (B, 2 * D))
            out, model_logvar = out.chunk(2, dim=1)
            model_var = torch.exp(model_logvar)
        elif self.model_var_type in ["fixed-small", "fixed-large"]:
            model_var, model_logvar = self._extract(self.fixed_model_var, t, x_t),\
                                      self._extract(self.fixed_model_logvar, t, x_t)
        else:
            raise NotImplementedError(self.model_var_type)

        # calculate the mean estimate
        _clip = lambda x: x  # (lambda x: x.clamp(-3., 3.)) if clip_denoised else (lambda x: x)
        if self.model_mean_type == "mean":  # noqa
            pred_x_0 = _clip(self._pred_x_0_from_mean(x_t=x_t, mean=out, t=t))
            model_mean = out
        elif self.model_mean_type == "x_0":
            pred_x_0 = _clip(out)
            model_mean, *_ = self.q_posterior_mean_var(x_0=pred_x_0, x_t=x_t, t=t)
        elif self.model_mean_type == "eps":
            pred_x_0 = _clip(self._pred_x_0_from_eps(x_t=x_t, eps=out, t=t))
            model_mean, *_ = self.q_posterior_mean_var(x_0=pred_x_0, x_t=x_t, t=t)
        else:
            raise NotImplementedError(self.model_mean_type)

        if return_pred:
            return model_mean, model_var, model_logvar, pred_x_0
        else:
            return model_mean, model_var, model_logvar
    # === log likelihood ===
    # bpd: bits per dimension

    def _loss_term_bpd(self, denoise_fn, x_0, x_t, t, clip_denoised, return_pred):
        # calculate L_t
        # t = 0: negative log likelihood of decoder, -\log p(x_0 | x_1)
        # t > 0: variational lower bound loss term, KL term
        true_mean, _, true_logvar = self.q_posterior_mean_var(x_0=x_0, x_t=x_t, t=t)  # noqa
        model_mean, _, model_logvar, pred_x_0 = self.p_mean_var(
            denoise_fn, x_t=x_t, t=t, clip_denoised=clip_denoised, return_pred=True)
        kl = normal_kl(true_mean, true_logvar, model_mean, model_logvar)
        kl = flat_mean(kl) / math.log(2.)  # natural base to base 2
        decoder_nll = continuous_gaussian_loglik(x_0, model_mean, logvar=model_logvar).neg()
        decoder_nll = flat_mean(decoder_nll) / math.log(2.)
        output = torch.where(t.to(kl.device) > 0, kl, decoder_nll)
        return (output, pred_x_0) if return_pred else output

    # === learned reverse-process variance from the VNN MC weight-sampling spread ===

    def _to_posterior_mean(self, out, x_t, t):
        # map a raw network output to posterior-mean space; the map is affine in
        # `out` for fixed (x_t, t), so MC mean/var of the passes are exact there
        if self.model_mean_type == "mean":
            return out
        elif self.model_mean_type == "x_0":
            pred_x_0 = out
        elif self.model_mean_type == "eps":
            pred_x_0 = self._pred_x_0_from_eps(x_t=x_t, eps=out, t=t)
        else:
            raise NotImplementedError(self.model_mean_type)
        mean, *_ = self.q_posterior_mean_var(x_0=pred_x_0, x_t=x_t, t=t)
        return mean

    def _vnn_mu_stack(self, denoise_fn, x_t, t, k, batched=True):
        # k reparameterized weight samples of the posterior-mean prediction, (k, B, D);
        # VariationalLinear draws fresh noise inside every call, so rows are i.i.d.
        if batched:
            # folding k into the batch is exact: noise is drawn per-row and the
            # model only uses row-local normalization (LayerNorm, no BatchNorm)
            B, D = x_t.shape
            x_rep = x_t.repeat(k, 1)
            t_rep = t.repeat(k)
            mu = self._to_posterior_mean(denoise_fn(x_rep, t_rep), x_rep, t_rep)
            return mu.view(k, B, D)
        return torch.stack([
            self._to_posterior_mean(denoise_fn(x_t, t), x_t, t) for _ in range(k)])

    def _p_mean_var_vnn(self, denoise_fn, x_t, t, return_pred):
        # sampling-time counterpart of _loss_term_vnn: the reverse-step variance is
        # the MC weight-sampling spread, not the fixed schedule
        if self.vnn_sample_mode == "det-mean":
            # the mean the hybrid loss trained (noise-free pass); the reverse-step
            # noise is the learned variance, floor + MC spread
            with sigma_off(denoise_fn):
                model_mean = self._to_posterior_mean(denoise_fn(x_t, t), x_t, t)
            mu_stack = self._vnn_mu_stack(
                denoise_fn, x_t, t, self.mc_samples_eval, batched=False)
            model_var = self.vnn_floor + mu_stack.var(dim=0, unbiased=True)
            model_logvar = torch.log(model_var)
        elif self.vnn_sample_mode == "epistemic":
            # one stochastic pass and no added reverse noise: the weight noise is
            # the only stochasticity in the reverse step
            model_mean = self._to_posterior_mean(denoise_fn(x_t, t), x_t, t)
            model_var = torch.zeros_like(model_mean)
            model_logvar = torch.full_like(model_mean, -float("inf"))
        else:
            # looped, not batched: eval batches are large and this runs every step
            mu_stack = self._vnn_mu_stack(
                denoise_fn, x_t, t, self.mc_samples_eval, batched=False)
            model_var = self.vnn_floor + mu_stack.var(dim=0, unbiased=True)
            model_logvar = torch.log(model_var)
            if self.vnn_sample_mode == "single":
                # one draw as the mean on top of the learned noise double-injects
                # the epistemic spread (deliberate hallucination knob)
                model_mean = mu_stack[0]
            else:  # "k-mean": faithful to the trained N(mean, floor + mc_var)
                model_mean = mu_stack.mean(dim=0)
        pred_x_0 = self._pred_x_0_from_mean(x_t=x_t, mean=model_mean, t=t)
        if return_pred:
            return model_mean, model_var, model_logvar, pred_x_0
        return model_mean, model_var, model_logvar

    def _loss_term_vnn(self, denoise_fn, x_0, x_t, t, clip_denoised, return_pred):
        # KL form of the VLB with the model variance learned from the MC spread of
        # k weight samples 
        # the variance signal lives entirely in
        # the stack, so no inference_mode / detach around the passes
        k = self.mc_samples
        mu_stack = self._vnn_mu_stack(denoise_fn, x_t, t, k)
        if self.vnn_sample_split:
            # disjoint halves decorrelate the two moment estimates
            model_mean = mu_stack[:k // 2].mean(dim=0)
            mc_var = mu_stack[k // 2:].var(dim=0, unbiased=True)
        else:
            model_mean = mu_stack.mean(dim=0)
            mc_var = mu_stack.var(dim=0, unbiased=True)

        # the floor must be a tiny constant strictly below min_t beta_tilde_t; with
        # a schedule-sized floor the KL gradient on mc_var is nonnegative
        # everywhere and the spread collapses to zero
        model_logvar = torch.log(self.vnn_floor + mc_var)

        true_mean, _, true_logvar = self.q_posterior_mean_var(x_0=x_0, x_t=x_t, t=t)
        # KL(q || p) split into variance and mean terms; detaching/replacing the
        # weight in the mean term keeps the mean residual from pushing the learned
        # variance around
        kl_var = 0.5 * (model_logvar - true_logvar - 1. + (true_logvar - model_logvar).exp())
        if self.vnn_mean_weight == "schedule":
            # weight the mean residual by 1/beta_tilde instead of the live
            # 1/(floor+mc_var): identical at calibration, but avoids the transient
            # amplification (up to beta_tilde/floor) while mc_var is still small,
            # and makes the mean's training signal equal the fixed-variance kl loss
            kl_mean = 0.5 * (true_mean - model_mean).pow(2) * (-true_logvar).exp()
            decoder_logvar = torch.maximum(model_logvar, true_logvar)
        else:  # "model": exact (hybrid) KL value
            kl_mean = 0.5 * (true_mean - model_mean).pow(2) * (-model_logvar.detach()).exp()
            decoder_logvar = model_logvar
        kl = flat_mean(kl_var + kl_mean) / math.log(2.)

        decoder_nll = continuous_gaussian_loglik(x_0, model_mean, logvar=decoder_logvar).neg()
        decoder_nll = flat_mean(decoder_nll) / math.log(2.)
        output = torch.where(t.to(kl.device) > 0, kl, decoder_nll)

        self._log_vnn_stats(denoise_fn, mc_var, t)
        if return_pred:
            return output, self._pred_x_0_from_mean(x_t=x_t, mean=model_mean, t=t)
        return output

    def _loss_term_vnn_hybrid(self, denoise_fn, x_0, x_t, t, noise, return_pred):
        # Improved-DDPM hybrid (Nichol & Dhariwal 2021) with the VNN MC spread as the
        # learned variance: mse on the noise-free pass + vlb_weight * per-t bpd VLB
        # term whose mean is frozen, so the KL trains only the spread
        with sigma_off(denoise_fn):
            out_det = denoise_fn(x_t, t)

        if self.model_mean_type == "mean":
            target = self.q_posterior_mean_var(x_0=x_0, x_t=x_t, t=t)[0]
        elif self.model_mean_type == "x_0":
            target = x_0
        elif self.model_mean_type == "eps":
            target = noise
        else:
            raise NotImplementedError(self.model_mean_type)
        mse = flat_mean((target - out_det).pow(2))

        mu_stack = self._vnn_mu_stack(denoise_fn, x_t, t, self.mc_samples)
        mc_var = mu_stack.var(dim=0, unbiased=True)
        model_logvar = torch.log(self.vnn_floor + mc_var)
        # the mean the sampler will actually use (det-mean), frozen: the vb term's
        # mean-residual then only pushes the spread to cover mean error, as upstream
        model_mean = self._to_posterior_mean(out_det, x_t, t).detach()

        true_mean, _, true_logvar = self.q_posterior_mean_var(x_0=x_0, x_t=x_t, t=t)
        kl = flat_mean(normal_kl(true_mean, true_logvar, model_mean, model_logvar)) / math.log(2.)
        decoder_nll = continuous_gaussian_loglik(x_0, model_mean, logvar=model_logvar).neg()
        decoder_nll = flat_mean(decoder_nll) / math.log(2.)
        vb = torch.where(t.to(kl.device) > 0, kl, decoder_nll)

        output = mse + self.vlb_weight * vb

        self._log_vnn_stats(denoise_fn, mc_var, t, extra={"vnn/mse": mse, "vnn/vb": vb})
        if return_pred:
            return output, self._pred_x_0_from_mean(x_t=x_t, mean=self._to_posterior_mean(out_det, x_t, t), t=t)
        return output

    def _log_vnn_stats(self, denoise_fn, mc_var, t, extra=None):
        # collapse/blow-up diagnostic: mc_var relative to its KL anchor beta_tilde_t,
        # overall and per t-quartile; lands in the model's vnn_stats dict, which the
        # trainer already logs to wandb
        stats = getattr(denoise_fn, "vnn_stats", None)
        if not isinstance(stats, dict):
            return
        with torch.no_grad():
            if extra:
                stats.update({k: v.mean().item() for k, v in extra.items()})
            anchor = torch.exp(self._extract(self.posterior_logvar_clipped, t, mc_var))
            ratio = (mc_var / anchor).mean(dim=1)
            stats["vnn/mc_var_ratio"] = ratio.median().item()
            for i in range(4):
                lo = i * self.timesteps // 4
                hi = (i + 1) * self.timesteps // 4
                mask = (t >= lo) & (t < hi)
                if mask.any():
                    stats[f"vnn/mc_var_ratio_q{i + 1}"] = ratio[mask].median().item()
