"""Self-contained study of how the reverse-step mean is parameterized in a DDPM.

Every arm shares this file; the ONLY thing that varies between arms is the
config (parameterization, loss, architecture flag, variance mode). Data,
architecture, schedule, sampler and metrics follow Aithal et al.'s toy setup
(ddpm-torch lineage) so results are comparable to the original baseline.

Parameterizations — what the network output f means:
    eps     f = epsilon                      mu = A(t) x_t - c(t) eps
    x0      f = x_0                          mu = c1(t) x0 + c2(t) x_t
    mu      f = mu (the next-step mean)      mu = f
    mu_res  f = mu - x_t (naive skip)        mu = x_t + f
    mu_skipA f = mu - A(t) x_t (exact skip)  mu = A(t) x_t + f

For fixed (x_t, t) every map f -> mu is affine, so all four describe the same
family of reverse kernels; they differ only in what the network must output.
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARAMS = ("eps", "x0", "mu", "mu_res", "mu_skipA")


# ----------------------------------------------------------------------------- data
def gaussian8(n, seed, noise=0.02, scale=2.0):
    """Aithal et al.'s Gaussian8: 8 modes on a ring, normalized to unit stdev.

    Returns (data[n,2] float32, normalized mode centres[8,2], per-dim component std).
    """
    rng = np.random.default_rng(seed)
    modes = scale * np.array([(math.cos(0.25 * k * math.pi), math.sin(0.25 * k * math.pi)) for k in range(8)])
    std = math.sqrt(noise ** 2 + scale ** 2 * 0.5)
    x = noise * rng.standard_normal((n, 2)) + modes[rng.integers(0, 8, size=n)]
    return (x / std).astype(np.float32), modes / std, noise / std


def gaussian25(n, seed, noise=0.05, scale=2.0):
    """Aithal et al.'s Gaussian25: a 5x5 grid of modes (balanced assignment), unit-stdev normalized."""
    rng = np.random.default_rng(seed)
    modes = scale * np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=np.float64)
    std = math.sqrt(noise ** 2 + scale ** 2 * 2.0)
    x = noise * rng.standard_normal((n, 2)) + modes[np.arange(n) % 25]
    return (x / std).astype(np.float32), modes / std, noise / std


def gaussian1d(n, seed, noise=0.05, means=(1.0, 2.0, 3.0)):
    """Aithal et al.'s 1D mixture (Sec. 4.1): modes at 1, 2, 3, std 0.05, round-robin assignment,
    not normalized (as in the repo's Gaussian1D). Returns data[n,1], modes[3,1], std."""
    rng = np.random.default_rng(seed)
    modes = np.asarray(means, dtype=np.float64)[:, None]
    x = noise * rng.standard_normal((n, 1)) + modes[np.arange(n) % len(modes)]
    return x.astype(np.float32), modes, noise


DATASETS = {"gaussian8": (gaussian8, 10000), "gaussian25": (gaussian25, 100000), "gaussian1d": (gaussian1d, 50000)}


def get_data(cfg):
    fn, n_default = DATASETS[cfg.get("dataset", "gaussian8")]
    return fn(cfg.get("n_data", n_default), seed=cfg.get("data_seed", cfg["seed"]))


def train_data(cfg, real):
    """The points a run trains on: the dataset itself, or cfg["data_file"] (an npz with x, e.g. the
    filtered samples of the previous generation in recursive training). Metrics, sigma and the
    hallucination rule always use the true dataset and modes."""
    if cfg.get("data_file"):
        return np.load(cfg["data_file"])["x"].astype(real.dtype)
    return real


def data_dim(cfg):
    return 1 if cfg.get("dataset") == "gaussian1d" else 2


# ----------------------------------------------------------------------------- schedule
class Schedule:
    """Linear beta schedule, T=1000, beta 1e-3 -> 0.2 (the repo's defaults).

    Coefficients are computed in float64 and gathered to float32 per batch.
    """

    def __init__(self, T=1000, beta_start=1e-3, beta_end=0.2):
        b = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        a = 1.0 - b
        ab = torch.cumprod(a, 0)
        ab_prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
        self.T = T
        self.betas = b
        self.ab = ab
        self.sqrt_ab = ab.sqrt()
        self.sqrt_1mab = (1.0 - ab).sqrt()
        self.post_var = b * (1.0 - ab_prev) / (1.0 - ab)
        self.post_logvar = torch.log(torch.cat([self.post_var[1:2], self.post_var[1:]]))
        self.c1 = b * ab_prev.sqrt() / (1.0 - ab)              # posterior coef on x0
        self.c2 = a.sqrt() * (1.0 - ab_prev) / (1.0 - ab)      # posterior coef on x_t
        self.A = 1.0 / a.sqrt()                                # mu = A x_t - c eps
        self.c = b / (a.sqrt() * (1.0 - ab).sqrt())

    def ex(self, name, t):
        return getattr(self, name).to(t.device)[t].float().unsqueeze(1)


# ----------------------------------------------------------------------------- parameterizations
def to_mean(param, f, xt, t, S):
    if param == "eps":
        return S.ex("A", t) * xt - S.ex("c", t) * f
    if param == "x0":
        return S.ex("c1", t) * f + S.ex("c2", t) * xt
    if param == "mu":
        return f
    if param == "mu_res":
        return xt + f
    if param == "mu_skipA":
        return S.ex("A", t) * xt + f
    raise ValueError(param)


def mean_to_eps(mu, xt, t, S):
    return (S.ex("A", t) * xt - mu) / S.ex("c", t)


def oracle_target(param, x0, eps, xt, t, S):
    """The value the network output SHOULD take for a training example."""
    if param == "eps":
        return eps
    if param == "x0":
        return x0
    mu = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
    if param == "mu_skipA":
        return mu - S.ex("A", t) * xt
    if param == "mu":
        return mu
    if param == "mu_res":
        return mu - xt
    raise ValueError(param)


def from_mean(param, mu, xt, t, S):
    """Inverse of to_mean: express a posterior mean in a parameterization."""
    if param == "eps":
        return mean_to_eps(mu, xt, t, S)
    if param == "x0":
        return (mu - S.ex("c2", t) * xt) / S.ex("c1", t)
    if param == "mu":
        return mu
    if param == "mu_res":
        return mu - xt
    if param == "mu_skipA":
        return mu - S.ex("A", t) * xt
    raise ValueError(param)


# ----------------------------------------------------------------------------- model
def timestep_embedding(t, dim):
    half = dim // 2
    freq = torch.exp(-torch.arange(half, dtype=torch.float32, device=t.device) * (math.log(10000) / (half - 1)))
    arg = t.float()[:, None] * freq[None]
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=1)


class XLinear(nn.Linear):
    """Linear with Xavier-uniform weights and zero bias (ddpm_torch.modules.Linear)."""

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class TemporalLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.fc1 = XLinear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.fc2 = XLinear(d, d, bias=False)
        self.enc = XLinear(d, d)

    def forward(self, x, temb):
        out = self.fc1(F.leaky_relu(self.norm1(x), 0.02))
        out = out + self.enc(temb)
        out = self.fc2(F.leaky_relu(self.norm2(out), 0.02))
        return out + x


class Denoiser(nn.Module):
    """Aithal et al.'s toy Decoder.

    share_layers=True reproduces the upstream quirk `[TemporalLayer(...)] * n`,
    which repeats ONE layer instance (shared weights) n times. out_norm=False
    drops the LayerNorm in front of the output layer (ablation). out_mult=2
    adds a second output head for a learned variance.
    """

    def __init__(self, d_in=2, mid=128, n_layers=3, share_layers=True, out_norm=True, out_mult=1):
        super().__init__()
        self.mid, self.dim = mid, d_in
        self.in_fc = XLinear(d_in, mid, bias=False)
        if share_layers:
            layer = TemporalLayer(mid)
            self.layers = nn.ModuleList([layer] * n_layers)
        else:
            self.layers = nn.ModuleList([TemporalLayer(mid) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(mid) if out_norm else nn.Identity()
        self.out_fc = XLinear(mid, d_in * out_mult)
        self.t_proj = nn.Sequential(XLinear(mid, mid), nn.LeakyReLU(0.02))

    def forward(self, x, t):
        temb = self.t_proj(timestep_embedding(t, self.mid))
        h = self.in_fc(x)
        for layer in self.layers:
            h = layer(h, temb)
        return self.out_fc(self.out_norm(h))


# ----------------------------------------------------------------------------- oracle
class Oracle:
    """Bayes-optimal denoiser for an equal-weight isotropic Gaussian mixture.

    x0|k ~ N(m_k, s^2 I), x_t = sqrt(ab) x0 + sqrt(1-ab) eps, so
    E[x0|x_t,k] = m_k + (sqrt(ab) s^2 / v)(x_t - sqrt(ab) m_k), v = ab s^2 + 1-ab,
    p(k|x_t) ∝ N(x_t; sqrt(ab) m_k, v I). E[x_{t-1}|x_t] follows by linearity.
    """

    def __init__(self, modes, s, S, device):
        self.m = torch.as_tensor(modes, dtype=torch.float32, device=device)
        self.s2 = float(s) ** 2
        self.S = S

    def x0(self, xt, t):
        ab = self.S.ex("ab", t)
        sab = ab.sqrt()
        v = ab * self.s2 + (1.0 - ab)
        diff = xt[:, None, :] - sab[:, None, :] * self.m[None]
        w = torch.softmax(-(diff ** 2).sum(-1) / (2 * v), dim=1)
        x0k = self.m[None] + (sab * self.s2 / v)[:, None, :] * diff
        return (w[..., None] * x0k).sum(1)

    def mean(self, xt, t):
        return self.S.ex("c1", t) * self.x0(xt, t) + self.S.ex("c2", t) * xt

    def output(self, param, xt, t):
        return from_mean(param, self.mean(xt, t), xt, t, self.S)


# ----------------------------------------------------------------------------- sampling
SAMPLE_CHUNK = 250_000


@torch.no_grad()
def sample(net_fn, param, S, n, device, seed=0, learned_var=False, floor=1e-6, dim=2):
    """Ancestral DDPM sampling. net_fn(x, t) returns the raw network output.

    Fixed variance is 'fixed-large' (beta_t), the original authors' choice;
    with learned_var the second output half is a log-ratio v and the step
    variance is floor + beta~_t * exp(v).
    More than SAMPLE_CHUNK points are drawn in chunks (chunk k seeded seed + k) to bound memory;
    n <= SAMPLE_CHUNK gives the same draws as before.
    """
    if n > SAMPLE_CHUNK:
        return torch.cat([sample(net_fn, param, S, min(SAMPLE_CHUNK, n - i), device, seed + k, learned_var, floor, dim)
                          for k, i in enumerate(range(0, n, SAMPLE_CHUNK))])
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n, dim, generator=g, device=device)
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        out = net_fn(x, t)
        if learned_var:
            f, v = out.chunk(2, dim=1)
            var = floor + torch.exp(S.ex("post_logvar", t)) * torch.exp(v)
        else:
            f, var = out, S.ex("betas", t).expand(n, dim)
        mu = to_mean(param, f, x, t, S)
        x = mu + var.sqrt() * torch.randn(n, dim, generator=g, device=device) if ti > 0 else mu
    return x


# ----------------------------------------------------------------------------- metrics
def sample_metrics(x, modes, sigma, real=None):
    """Mode coverage, 6-sigma hallucination rate, mean distance, histogram KL.

    sigma is the per-dim component std estimated from the training data, so the
    numbers match the earlier analyses (g8cov.py) exactly.
    """
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(modes, dtype=np.float64)
    d = np.sqrt(((x[:, None] - m[None]) ** 2).sum(-1))
    dmin, near = d.min(1), d.argmin(1)
    inm = dmin < 6 * sigma
    occ = np.bincount(near[inm], minlength=len(m))
    out = dict(
        modes_covered=int((occ > 0.02 * len(x)).sum()),
        in6=float(inm.mean()),
        hall=float(1 - inm.mean()),
        mean_dist=float(dmin.mean()),
        occ_min=int(occ.min()),
        occ_max=int(occ.max()),
    )
    if real is not None:
        out["kld"] = hist_kld(x, real, n_eval=len(x))
    return out


def hist_kld(gen, real, n_eval=10000):
    """The repo Evaluator's metric: KL(true || gen) on a 2D histogram (1D for 1D data)."""
    bins = math.floor(math.sqrt(n_eval // 10))
    if real.shape[1] == 1:
        lo, hi = real.min(), real.max()
        pad = 0.05 * (hi - lo)
        th = np.histogram(real[:, 0], bins=bins, range=(lo - pad, hi + pad))[0].astype(np.float64)
        gh = np.histogram(gen[:, 0], bins=bins, range=(lo - pad, hi + pad))[0].astype(np.float64)
        th /= th.sum() + 1e-9
        gh /= gh.sum() + 1e-9
        return float(np.sum(th * (np.log(th + 1e-9) - np.log(gh + 1e-9))))
    lo, hi = real.min(0), real.max(0)
    pad = 0.05 * (hi - lo)
    rng = [(lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])]
    th = np.histogram2d(real[:, 0], real[:, 1], bins=bins, range=rng)[0]
    gh = np.histogram2d(gen[:, 0], gen[:, 1], bins=bins, range=rng)[0]
    th /= th.sum() + 1e-9
    gh /= gh.sum() + 1e-9
    return float(np.sum(th * (np.log(th + 1e-9) - np.log(gh + 1e-9))))


def empirical_sigma(real, modes):
    near = np.argmin(((real[:, None] - modes[None]) ** 2).sum(-1), 1)
    return float((real - modes[near]).std())


class WandbLog:
    """Optional Weights & Biases logging, enabled with cfg["wandb"]=True. Per epoch: the training
    losses (and variance calibration for learned-variance models). Per evaluation: sample metrics,
    implied-noise error by timestep, and a scatter of the samples."""

    def __init__(self, cfg):
        self.run = None
        if not cfg.get("wandb"):
            return
        import wandb
        self.wandb = wandb
        self.run = wandb.init(project=cfg.get("wandb_project", "vnn_param_study"),
                              entity=cfg.get("wandb_entity", "asgersong-aarhus-university"),
                              name=cfg["name"], group=cfg.get("wandb_group"), config=cfg, reinit=True)

    def train(self, ep, stats):
        if self.run:
            self.wandb.log({f"train/{k}": v for k, v in stats.items()}, step=ep)

    def eval(self, ep, met, diag, x, modes, sigma, extra=None):
        if not self.run:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
        hall = d >= 6 * sigma
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.scatter(x[~hall, 0], x[~hall, 1], s=0.6, c="#2a78d6", alpha=0.5, linewidths=0, label="within 6σ")
        ax.scatter(x[hall, 0], x[hall, 1], s=0.9, c="#e34948", alpha=0.6, linewidths=0, label="beyond 6σ")
        lim = 1.15 * np.abs(modes).max() + 0.25
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"epoch {ep}: {100 * met['in6']:.1f}% in-support, {met['modes_covered']}/{len(modes)} modes",
                     fontsize=9)
        ax.legend(fontsize=7, loc="lower right", markerscale=6)
        log = {f"eval/{k}": v for k, v in met.items()}
        log.update({f"eps_err/t{k}": v for k, v in diag.items()})
        log["eval/samples"] = self.wandb.Image(fig)
        log.update(extra or {})
        self.wandb.log(log, step=ep)
        plt.close(fig)

    def finish(self):
        if self.run:
            self.run.finish()


T_BUCKETS = ((0, 10), (10, 50), (50, 200), (200, 500), (500, 1000))


@torch.no_grad()
def eps_error_by_t(net_fn, param, S, real, device, n=20000, seed=7, learned_var=False):
    """Implied-epsilon MSE per timestep bucket on fresh noised data.

    1.0 is chance level (predicting zero noise); this is the precision with
    which a model knows the correction that moves a sample, whatever it outputs.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randint(len(real), (n,), generator=g, device=device)
    x0 = torch.as_tensor(real, device=device)[idx]
    res = {}
    for lo, hi in ((lo, min(hi, S.T)) for lo, hi in T_BUCKETS if lo < S.T):  # T = 500 runs
        t = torch.randint(lo, hi, (n,), generator=g, device=device)
        eps = torch.randn(n, x0.shape[1], generator=g, device=device)
        xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
        out = net_fn(xt, t)
        f = out.chunk(2, dim=1)[0] if learned_var else out
        eps_hat = mean_to_eps(to_mean(param, f, xt, t, S), xt, t, S)
        res[f"{lo}-{hi}"] = float(((eps_hat - eps) ** 2).mean())
    return res


# ----------------------------------------------------------------------------- training
def loss_fn(param, loss_kind, out, x0, eps, xt, t, S, learned_var=False, vlb_weight=1.0, floor=1e-6):
    """Per-example loss.

    native     : MSE between the network output and its own target
    eps_space  : MSE between the IMPLIED epsilon and the true epsilon — the same
                 objective for every parameterization (the controlled comparison;
                 identical to native for eps)
    vlb_weighted : ||mu~ - mu||^2 / (2 beta_t), DDPM's true-bound weighting for the
                 mean (their Table 2 configuration under which mu-prediction works)
    vlb_full   : Improved DDPM's L_vlb alone (needs learned_var): the per-t KL below
                 with NO stop-gradient, so it trains mean and variance together. The
                 eps-space MSE is still computed, detached, for logging only.
    With learned_var, add vlb_weight * (per-t KL in bits/dim, mean frozen), as in
    Improved DDPM's hybrid objective, with the variance head as a log-ratio. The
    paper's lambda=0.001 multiplies the FULL sum over T terms; one sampled t is
    T * L_t, so the per-t weight is T/1000 = 1.0 here (as in their RESCALED_MSE).
    """
    f = out.chunk(2, dim=1)[0] if learned_var else out
    if loss_kind == "native":
        mse = ((oracle_target(param, x0, eps, xt, t, S) - f) ** 2).mean(1)
    elif loss_kind == "eps_space":
        mse = ((mean_to_eps(to_mean(param, f, xt, t, S), xt, t, S) - eps) ** 2).mean(1)
    elif loss_kind == "vlb_weighted":
        # DDPM's true-bound mean term for fixed variance beta_t: ||mu~ - mu||^2 / (2 beta_t)
        true_mean = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
        mse = ((true_mean - to_mean(param, f, xt, t, S)) ** 2).mean(1) / (2 * S.ex("betas", t).squeeze(1))
    elif loss_kind == "vlb_full":
        if not learned_var:
            raise ValueError("vlb_full needs learned_var")
        mse = ((mean_to_eps(to_mean(param, f, xt, t, S), xt, t, S) - eps) ** 2).mean(1).detach()
    else:
        raise ValueError(loss_kind)
    if not learned_var:
        return mse, {"mse": mse.mean().item()}

    v = out.chunk(2, dim=1)[1]
    true_logvar = S.ex("post_logvar", t)
    model_var = floor + torch.exp(true_logvar) * torch.exp(v)
    model_logvar = torch.log(model_var)
    mu_kl = to_mean(param, f, xt, t, S)  # stop-gradient on the mean, except for vlb_full
    if loss_kind != "vlb_full":
        mu_kl = mu_kl.detach()
    true_mean = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
    kl = 0.5 * (-1.0 + model_logvar - true_logvar + torch.exp(true_logvar - model_logvar)
                + (true_mean - mu_kl) ** 2 * torch.exp(-model_logvar))
    nll = 0.5 * ((x0 - mu_kl) ** 2 / model_var + math.log(2 * math.pi) + model_logvar)
    vb = torch.where(t == 0, nll.mean(1), kl.mean(1)) / math.log(2.0)
    ratio = (model_var / torch.exp(true_logvar)).mean().item()
    if loss_kind == "vlb_full":
        return vb, {"mse": mse.mean().item(), "vb": vb.mean().item(), "var_ratio": ratio}
    return mse + vlb_weight * vb, {"mse": mse.mean().item(), "vb": vb.mean().item(), "var_ratio": ratio}


def make_model(cfg):
    return Denoiser(d_in=data_dim(cfg), mid=cfg.get("mid", 128), n_layers=cfg.get("n_layers", 3),
                    share_layers=cfg.get("share_layers", True), out_norm=cfg.get("out_norm", True),
                    out_mult=2 if cfg.get("learned_var") else 1)


def run(cfg, out_dir, device="cuda:0", log=print):
    """Train one config and evaluate at cfg['evals'] epochs. Writes <name>.json
    (config, per-eval metrics + diagnostics, loss curve) and one samples .npz per eval."""
    os.makedirs(out_dir, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    real, modes, _ = get_data(cfg)
    sigma = empirical_sigma(real, modes)
    S = Schedule(T=cfg.get("T", 1000))
    model = make_model(cfg).to(device)
    wb = WandbLog(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3), betas=(0.9, 0.999))
    data = torch.as_tensor(train_data(cfg, real), device=device)
    bs = cfg.get("batch_size", 1000)
    param, loss_kind, lv = cfg["param"], cfg["loss"], cfg.get("learned_var", False)
    evals = sorted(cfg["evals"])
    record = {"config": cfg, "sigma": sigma, "evals": [], "loss_curve": []}
    t0 = time.time()
    for ep in range(1, evals[-1] + 1):
        model.train()
        ep_loss, ep_stats = 0.0, {}
        for i in range(0, len(data), bs):
            x0 = data[i:i + bs]
            t = torch.randint(S.T, (len(x0),), device=device)
            eps = torch.randn_like(x0)
            xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
            loss, stats = loss_fn(param, loss_kind, model(xt, t), x0, eps, xt, t, S,
                                  learned_var=lv, vlb_weight=cfg.get("vlb_weight", 1.0))
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            opt.step()
            ep_loss += loss.mean().item()
            for k, v in stats.items():
                ep_stats[k] = ep_stats.get(k, 0.0) + v
        nb = math.ceil(len(data) / bs)
        ep_record = {"loss": ep_loss / nb, **{k: v / nb for k, v in ep_stats.items()}}
        wb.train(ep, ep_record)
        if ep % max(1, evals[-1] // 200) == 0 or ep in evals:
            record["loss_curve"].append({"epoch": ep, **ep_record})
        if ep in evals:
            model.eval()
            x = sample(model, param, S, cfg.get("n_samples", 10000), device, seed=cfg.get("sample_seed", 0),
                       learned_var=lv, dim=data_dim(cfg)).cpu().numpy()
            met = sample_metrics(x, modes, sigma, real=real)
            diag = eps_error_by_t(model, param, S, real, device, learned_var=lv)
            wb.eval(ep, met, diag, x, modes, sigma)
            record["evals"].append({"epoch": ep, "metrics": met, "eps_err": diag, "elapsed_s": time.time() - t0})
            np.savez_compressed(os.path.join(out_dir, f"{cfg['name']}_e{ep}.npz"), x=x.astype(np.float32))
            if ep in cfg.get("save_at", []):  # intermediate checkpoints, e.g. for spread_halluc.py
                torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}_e{ep}.pt"))
            log(f"[{cfg['name']}] e{ep}: modes {met['modes_covered']}/{len(modes)} in6 {100*met['in6']:.1f}% "
                f"meanD {met['mean_dist']:.4f} kld {met['kld']:.3f} | eps_err " +
                " ".join(f"{k}:{v:.3f}" for k, v in diag.items()))
            with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
                json.dump(record, fh, indent=1)
    if cfg.get("save_model"):
        torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}.pt"))
    wb.finish()
    return record
