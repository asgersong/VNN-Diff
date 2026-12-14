"""Audit tests for core.py. Run:  python tests_audit.py   (CPU only, ~1-2 min).

Each test checks core.py either against a textbook identity or directly against
the ORIGINAL authors' code (external/diffusion-model-hallucination/gaussian_experiments).
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import math
import os
import sys
import traceback

import numpy as np
import torch

HERE = layout.workdir("param_study")
ORIG = os.path.abspath(os.path.join(layout.ROOT, "external", "diffusion-model-hallucination",
                                    "gaussian_experiments"))
sys.path.insert(0, ORIG)

import core  # noqa: E402
from core import PARAMS, Schedule, Oracle, to_mean, from_mean, mean_to_eps, oracle_target, loss_fn  # noqa: E402
from ddpm_torch.toy import GaussianDiffusion, Decoder, Evaluator, get_beta_schedule  # noqa: E402
from ddpm_torch.functions import get_timestep_embedding, normal_kl  # noqa: E402
from ddpm_torch.utils import infer_range  # noqa: E402

DEV = "cpu"
S = Schedule()
REAL, MODES, SCOMP = core.gaussian8(10000, seed=1234)
SIGMA = core.empirical_sigma(REAL, MODES)


def orig_diffusion(var_type="fixed-large"):
    betas = get_beta_schedule("linear", beta_start=1e-3, beta_end=0.2, timesteps=1000)
    return GaussianDiffusion(betas=betas, model_mean_type="eps", model_var_type=var_type, loss_type="mse")


def batch(n=4096, seed=0, tlo=0, thi=1000):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(REAL), (n,), generator=g)
    x0 = torch.as_tensor(REAL)[idx]
    t = torch.randint(tlo, thi, (n,), generator=g)
    eps = torch.randn(n, 2, generator=g)
    xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
    return x0, eps, xt, t


def close(a, b, tol, what):
    err = float((torch.as_tensor(a, dtype=torch.float64) - torch.as_tensor(b, dtype=torch.float64)).abs().max())
    assert err <= tol, f"{what}: max abs err {err:.3e} > {tol:.1e}"
    return err


# ----------------------------------------------------------------------------- schedule
def test_schedule_matches_original():
    D = orig_diffusion()
    close(S.betas, D.betas, 0, "betas")
    close(S.ab, D.alphas_bar, 0, "alphas_bar")
    close(S.sqrt_ab, D.sqrt_alphas_bar, 0, "sqrt_ab")
    close(S.sqrt_1mab, D.sqrt_one_minus_alphas_bar, 0, "sqrt_1mab")
    close(S.post_var, D.posterior_var, 0, "posterior var")
    close(S.post_logvar, D.posterior_logvar_clipped, 0, "posterior logvar clipped")
    close(S.c1, D.posterior_mean_coef1, 0, "posterior coef1")
    close(S.c2, D.posterior_mean_coef2, 0, "posterior coef2")
    close(S.betas, D.fixed_model_var, 0, "fixed-large var = beta_t")


def test_eps_mean_textbook():
    """mu = 1/sqrt(alpha_t) (x_t - beta_t/sqrt(1-alphabar_t) eps), in float64."""
    a = 1 - S.betas
    close(S.A, 1 / a.sqrt(), 1e-15, "A")
    close(S.c, S.betas / (a.sqrt() * (1 - S.ab).sqrt()), 1e-15, "c")
    # and equals the posterior mean with x0 = (x_t - sqrt(1-ab) eps)/sqrt(ab): A = c2 + c1/sqrt(ab), c = c1 sqrt(1-ab)/sqrt(ab)
    t = slice(0, 900)  # beyond ~900 sqrt(ab)->1e-20 and the identity is ill-conditioned in any precision
    close(S.A[t], S.c2[t] + S.c1[t] / S.sqrt_ab[t], 1e-10, "A identity")
    close(S.c[t], S.c1[t] * S.sqrt_1mab[t] / S.sqrt_ab[t], 1e-10, "c identity")


def test_eps_mean_matches_original_sampler_path():
    """Original computes mean = c1 * pred_x0(eps) + c2 * x_t in float32."""
    D = orig_diffusion()
    _, eps, xt, t = batch()
    f = torch.randn_like(eps)
    mu_orig, *_ = D.q_posterior_mean_var(x_0=D._pred_x_0_from_eps(x_t=xt, eps=f, t=t), x_t=xt, t=t)
    close(to_mean("eps", f, xt, t, S), mu_orig, 1e-4, "eps -> mean vs original")


# ----------------------------------------------------------------------------- parameterizations
def test_roundtrip_all_params():
    _, _, xt, t = batch(tlo=0, thi=800)
    mu = torch.randn_like(xt)
    ok = S.ex("c1", t).squeeze(1) > 1e-2  # x0 is unidentifiable from mu in float32 once c1 -> 0 (t >~ 300)
    for p in PARAMS:
        f = from_mean(p, mu, xt, t, S)
        close(to_mean(p, f, xt, t, S), mu, 2e-4, f"to_mean(from_mean) {p}")
        f2 = torch.randn_like(xt)
        back = from_mean(p, to_mean(p, f2, xt, t, S), xt, t, S)
        if p == "x0":
            back, f2 = back[ok], f2[ok]
        close(back, f2, 2e-3, f"from_mean(to_mean) {p}")


def test_oracle_target_maps_to_true_posterior_mean():
    x0, eps, xt, t = batch()
    true_mu = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
    for p in PARAMS:
        close(to_mean(p, oracle_target(p, x0, eps, xt, t, S), xt, t, S), true_mu, 2e-5, f"oracle_target {p}")
    # and implied eps from the true posterior mean is the true eps
    _, eps, xt, t = batch(tlo=0, thi=900)
    x0 = torch.as_tensor(REAL[:len(xt)])
    xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
    mu = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
    close(mean_to_eps(mu, xt, t, S), eps, 2e-3, "mean_to_eps(true mean) == eps")


# ----------------------------------------------------------------------------- losses
def test_perfect_prediction_zero_loss():
    x0, eps, xt, t = batch()
    for p in PARAMS:
        f = oracle_target(p, x0, eps, xt, t, S)
        for lk in ("native", "eps_space", "vlb_weighted"):
            l, _ = loss_fn(p, lk, f, x0, eps, xt, t, S)
            assert l.shape == (len(x0),)
            # eps_space amplifies float32 rounding of mu by 1/c ~ 30; still tiny
            assert float(l.mean()) < 1e-6, f"{p}/{lk} perfect-prediction loss {float(l.mean()):.2e}"


def test_native_eps_matches_original_train_loss():
    D = orig_diffusion()
    torch.manual_seed(0)
    model = Decoder(2, 128, 3)
    x0, eps, xt, t = batch(n=512)
    l_orig = D.train_losses(model, x_0=x0, t=t, noise=eps)
    l_ours, _ = loss_fn("eps", "native", model(xt, t), x0, eps, xt, t, S)
    close(l_ours, l_orig, 1e-6, "native eps loss vs original train_losses")
    l_es, _ = loss_fn("eps", "eps_space", model(xt, t), x0, eps, xt, t, S)
    close(l_es, l_orig, 1e-3 * float(l_orig.max()), "eps_space == native for eps")


def test_vlb_weighted_formula():
    x0, eps, xt, t = batch()
    f = torch.randn_like(eps)
    l, _ = loss_fn("eps", "vlb_weighted", f, x0, eps, xt, t, S)
    w = (S.ex("c", t) ** 2 / (2 * S.ex("betas", t))).squeeze(1)
    close(l, w * ((f - eps) ** 2).mean(1), 1e-4, "vlb_weighted == c^2/(2 beta) ||eps err||^2")


def test_learned_var_terms():
    x0, eps, xt, t = batch(tlo=1)
    mu = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
    f = oracle_target("eps", x0, eps, xt, t, S)
    out = torch.cat([f, torch.zeros_like(f)], 1)  # v=0 -> var = floor + beta~_t
    l, st = loss_fn("eps", "native", out, x0, eps, xt, t, S, learned_var=True)
    assert abs(st["vb"]) < 1e-3, f"KL at perfect mean & true var should be ~0, got {st['vb']}"
    # KL agrees with the original normal_kl for an arbitrary head
    v = 0.5 * torch.randn_like(f)
    out = torch.cat([f + 0.1 * torch.randn_like(f), v], 1)
    _, st2 = loss_fn("eps", "native", out, x0, eps, xt, t, S, learned_var=True, floor=0.0)
    mu_m = to_mean("eps", out[:, :2], xt, t, S)
    tl = S.ex("post_logvar", t)
    kl = normal_kl(mu, tl, mu_m, tl + v).mean(1) / math.log(2)
    assert abs(st2["vb"] - float(kl.mean())) < 1e-3 * max(1, abs(float(kl.mean()))), (st2["vb"], float(kl.mean()))


# ----------------------------------------------------------------------------- architecture
def test_denoiser_equals_original_decoder():
    torch.manual_seed(42)
    orig = Decoder(2, 128, 3)
    torch.manual_seed(42)
    ours = core.Denoiser()
    n_o = sum(p.numel() for p in orig.parameters())
    n_c = sum(p.numel() for p in ours.parameters())
    assert n_o == n_c, f"param count {n_o} vs {n_c}"
    assert len(list(orig.parameters())) == len(list(ours.parameters()))
    # same seed -> identical init (same module order & RNG consumption) -> identical outputs
    x = torch.randn(256, 2)
    t = torch.randint(1000, (256,))
    close(ours(x, t), orig(x, t), 1e-5, "Denoiser(seed) vs Decoder(seed) outputs")
    # shared-layer quirk: one TemporalLayer instance
    assert ours.layers[0] is ours.layers[1] is ours.layers[2]
    assert orig.temp_fc[0] is orig.temp_fc[2]
    # unshared ablation has 3x the temporal parameters
    un = core.Denoiser(share_layers=False)
    assert sum(p.numel() for p in un.parameters()) > n_c


def test_timestep_embedding():
    t = torch.arange(1000)
    close(core.timestep_embedding(t, 128), get_timestep_embedding(t, 128), 1e-5, "timestep embedding")


# ----------------------------------------------------------------------------- oracle
def test_oracle_x0_monte_carlo():
    """E[x0|x_t] by importance-weighting a large sample from the exact mixture."""
    g = np.random.default_rng(0)
    n = 400000
    x0s = MODES[g.integers(0, 8, n)] + SCOMP * g.standard_normal((n, 2))
    orc = Oracle(MODES, SCOMP, S, DEV)
    for ti in (5, 30, 100, 300):
        ab = float(S.ab[ti])
        for _ in range(4):
            xt = math.sqrt(ab) * MODES[g.integers(0, 8)] + math.sqrt(1 - ab) * g.standard_normal(2) * 0.7
            lw = -((xt - math.sqrt(ab) * x0s) ** 2).sum(1) / (2 * (1 - ab))
            w = np.exp(lw - lw.max())
            ess = w.sum() ** 2 / (w ** 2).sum()
            mc = (w[:, None] * x0s).sum(0) / w.sum()
            got = orc.x0(torch.tensor(xt[None], dtype=torch.float32), torch.tensor([ti]))[0].numpy()
            post_sd = np.sqrt((w[:, None] * (x0s - mc) ** 2).sum(0) / w.sum()).max()
            tol = 5 * post_sd / math.sqrt(max(ess, 1)) + 1e-4
            assert np.abs(got - mc).max() < tol, f"t={ti} oracle {got} vs MC {mc} (ess {ess:.0f})"


def test_oracle_eps_error_below_chance():
    orc = Oracle(MODES, SCOMP, S, DEV)
    res = core.eps_error_by_t(lambda x, t: orc.output("eps", x, t), "eps", S, REAL, DEV, n=4000)
    assert all(v < 1.0 for v in res.values()), res
    assert res["500-1000"] < 0.05, res  # at large t the optimal eps is ~x_t


# ----------------------------------------------------------------------------- sampler
def test_sampler_matches_original_p_sample():
    """Same weights, same generator seed -> core.sample == original GaussianDiffusion.p_sample."""
    D = orig_diffusion()
    torch.manual_seed(3)
    dec = Decoder(2, 128, 3).eval()
    orc = Oracle(MODES, SCOMP, S, DEV)
    model = lambda x, t: orc.output("eps", x, t) + 0.05 * dec(x, t)  # noqa: E731 (an untrained net alone diverges)
    a = core.sample(model, "eps", S, 500, DEV, seed=11)
    b = D.p_sample(model, shape=(500, 2), device=torch.device(DEV), seed=11)
    close(a, b, 1e-3, "core.sample vs original p_sample (fixed-large, eps)")


def test_oracle_sampler_all_params_identical_and_good():
    orc = Oracle(MODES, SCOMP, S, DEV)
    outs = {p: core.sample(lambda x, t, p=p: orc.output(p, x, t), p, S, 4000, DEV, seed=0).numpy() for p in PARAMS}
    for p in PARAMS:
        assert np.abs(outs[p] - outs["eps"]).max() < 1e-3, f"oracle sample {p} differs from eps"
    m = core.sample_metrics(outs["eps"], MODES, SIGMA, real=REAL)
    assert m["modes_covered"] == 8 and m["in6"] > 0.995, m
    # per-mode occupancy balanced (8 equal modes). Within-mode spread is NOT the data's: the last
    # step returns E[x0|x_1] with no noise, and sqrt(1-ab_1)=0.045 >> s=0.014, so even the
    # Bayes-optimal sampler shrinks each mode to ~0.5 s (inherent to DDPM + this schedule; same
    # in the original code). Pin that behaviour so a change in it is noticed.
    x = outs["eps"]
    near = np.argmin(((x[:, None] - MODES[None]) ** 2).sum(-1), 1)
    occ = np.bincount(near, minlength=8) / len(x)
    assert np.abs(occ - 1 / 8).max() < 0.03, occ
    spread = (x - MODES[near]).std()
    assert 0.35 * SIGMA < spread < 0.75 * SIGMA, (spread, SIGMA)


def test_learned_var_sampler_reduces_to_post_var():
    """learned_var with v=0 must use floor + beta~_t (fixed-small), not beta_t."""
    orc = Oracle(MODES, SCOMP, S, DEV)
    D = orig_diffusion("fixed-small")
    net = lambda x, t: torch.cat([orc.output("eps", x, t), torch.zeros_like(x)], 1)  # noqa: E731
    a = core.sample(net, "eps", S, 300, DEV, seed=5, learned_var=True, floor=0.0)
    b = D.p_sample(lambda x, t: orc.output("eps", x, t), shape=(300, 2), device=torch.device(DEV), seed=5)
    close(a, b, 1e-3, "learned_var(v=0) sampler vs original fixed-small")


# ----------------------------------------------------------------------------- metrics
def test_hist_kld_matches_repo_evaluator():
    g = np.random.default_rng(1)
    gen = (REAL + 0.03 * g.standard_normal(REAL.shape)).astype(np.float32)
    class DS:  # noqa: E701
        data = REAL
    ev = Evaluator(true_data=REAL, eval_batch_size=10000, max_eval_count=10000, value_range=infer_range(DS))
    ref = ev.eval(lambda n: gen[:n])["kld"]
    assert abs(core.hist_kld(gen, REAL) - ref) < 1e-6, (core.hist_kld(gen, REAL), ref)


def test_metrics_on_real_data():
    m = core.sample_metrics(REAL, MODES, SIGMA, real=REAL)
    assert m["modes_covered"] == 8 and m["in6"] > 0.9999 and m["kld"] < 1e-6, m
    assert abs(SIGMA - SCOMP) / SCOMP < 0.03, (SIGMA, SCOMP)
    # 6-sigma radius: a point 7 sigma away from every mode is a hallucination
    far = MODES[:1] + np.array([[7 * SIGMA, 0.0]])
    assert core.sample_metrics(far, MODES, SIGMA)["in6"] == 0.0


def test_gaussian8_data():
    x, m, s = core.gaussian8(100000, seed=0)
    assert abs(x.std(0) - 1).max() < 0.02, x.std(0)
    near = np.argmin(((x[:, None] - m[None]) ** 2).sum(-1), 1)
    assert np.abs(np.bincount(near) / len(x) - 1 / 8).max() < 0.01
    std = math.sqrt(0.02 ** 2 + 2.0)
    ref = np.array([(2 * math.cos(math.pi * k / 4), 2 * math.sin(math.pi * k / 4)) for k in range(8)]) / std
    assert np.abs(m - ref).max() < 1e-12 and abs(s - 0.02 / std) < 1e-12


# ----------------------------------------------------------------------------- training loop
def test_training_loop_bit_matches_original_trainer():
    """core.run vs the original Trainer on the same data/seed: same init, same t/eps RNG order,
    same fixed batch order, same Adam -> identical weights after 2 epochs (CPU)."""
    import tempfile
    from types import SimpleNamespace
    from ddpm_torch.toy import Trainer
    seed = 5
    data = REAL[:3000]
    orig_g8, orig_ds = core.gaussian8, dict(core.DATASETS)
    core.gaussian8 = lambda n, seed: (data, MODES, SCOMP)
    core.DATASETS["gaussian8"] = (core.gaussian8, orig_ds["gaussian8"][1])  # core.run reads data through DATASETS
    try:
        with tempfile.TemporaryDirectory() as d:
            core.run(dict(name="loop", param="eps", loss="native", seed=seed, evals=[2], n_samples=16,
                          save_model=True), d, device=DEV, log=lambda *a: None)
            ours = torch.load(os.path.join(d, "loop.pt"))
    finally:
        core.gaussian8 = orig_g8
        core.DATASETS.clear(); core.DATASETS.update(orig_ds)
    torch.manual_seed(seed)
    model = Decoder(2, 128, 3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))
    loader = [torch.as_tensor(data[i:i + 1000]) for i in range(0, len(data), 1000)]
    tr = Trainer(model, opt, orig_diffusion(), 2, loader, device=torch.device(DEV),
                 args=SimpleNamespace(log_results=False))
    for _ in range(2):
        for x in loader:
            tr.step(x)
    ref = model.state_dict()
    mapping = {k: k.replace("layers.0.", "temp_fc.0.") for k in ours if not k.startswith(("layers.1.", "layers.2."))}
    for k_ours, k_orig in mapping.items():
        close(ours[k_ours], ref[k_orig], 1e-5, f"weight {k_ours}")


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            fails += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
