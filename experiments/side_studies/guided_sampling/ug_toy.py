"""Uncertainty-guided sampling for the toy DDPMs (Gaussian25, 1D).

Every arm is ancestral DDPM sampling as in core.sample (fixed-large variance for det, learned variance for
the VNN) plus an optional intervention. Network evaluations (NFE) are counted per sample. Each of the K
stochastic VNN passes counts as one, and a backward pass counts as one more.

To save compute and to pair the arms, the chain from t = T-1 down to t = TC is run once per (model, seed)
and cached (`head`). Each arm then runs only the tail t = TC-1..0 from that state with the same tail
noise seed, so arms differ only where the intervention changes the path. NFE still counts the head.

Signals (per sample, over the scoring window t = W-1..0, W = 8 in 2D, 15 in 1D):
  spread   VNN x0 spread: std over K passes at the same (x_t, t), mean over coords, mean over the window
  jspread  det analogue at matched NFE: std of x0 over K passes at jittered inputs x_t + sqrt(beta_t) xi
  hal      Aithal et al.'s Hal(x): population variance of the driving pass's x0 over the window (free)
  random   uniform random score (control)

Step interventions at t < TU (per coordinate, triggered where the per-step signal exceeds a per-step
threshold thr_c[t] taken from the plain run of the same model):
  damp     use the mean x0 (mean eps) over the K passes on triggered coordinates
  churn    multiply the step variance on triggered coordinates by (1 + gamma)
  medoid   drive the step with the pass whose x0 is nearest the mean of the K passes (always on, VNN)
Guidance at t < TG:
  udesc    x_t <- x_t - lam * grad_x U(x_t), U = sum_d var_k x0_k (VNN passes or det jittered passes,
           the noise held fixed inside the gradient). Uncertainty descent.
  lss      Laplacian score sharpening (Chandran et al. 2025, arXiv:2511.07496): s <- s - alpha L,
           L = Hutchinson finite-difference Laplacian of the score with 3 Rademacher probes.
Restart (after the tail): samples whose window score exceeds thr are re-noised from x_0 to t_r with
q(x_tr | x_0) and resampled to 0 (with the same step options), up to R rounds.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import math
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/unc_guided")
import core  # noqa: E402
from vnn_model import make_vnn  # noqa: E402
from vnn.variational import VariationalBase  # noqa: E402


def _fast_forward(self, x):
    """Same distribution as VariationalBase.forward for the plain layers used here (no batch norm, no end
    activation, global_std_mode none): torch.normal(0, ones_like) is replaced by randn_like, which is much
    faster on a shared GPU. Only patched inside the processes of this study."""
    m = self.means(x)
    if self.stds is None:
        return m
    return m + self.stds(x) * torch.randn_like(m)


VariationalBase.forward = _fast_forward

MODELS = os.path.join(HERE, "models")


class Toy:
    def __init__(self, name, device):
        cfg = json.load(open(os.path.join(MODELS, name + ".json")))["config"]
        self.cfg, self.name = cfg, name
        self.vnn = cfg.get("runner") == "vnn" and cfg.get("trunk") == "on"
        self.lv = cfg.get("learned_var", cfg.get("runner") == "vnn")
        m = make_vnn(cfg) if cfg.get("runner") == "vnn" else core.make_model(cfg)
        m.load_state_dict(torch.load(os.path.join(MODELS, name + ".pt"), map_location=device))
        self.m = m.to(device).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.dim = core.data_dim(cfg)
        self.S = core.Schedule(T=cfg.get("T", 1000))
        self.device = device
        self.real, self.modes, _ = core.get_data(cfg)
        self.sigma = core.empirical_sigma(self.real, self.modes)

    def raw(self, x, t):
        out = self.m(x, t)
        if self.lv:
            return out[:, :self.dim], out[:, self.dim:]
        return out, torch.zeros_like(out)

    def x0_of(self, x, t, eps):
        return (x - self.S.ex("sqrt_1mab", t) * eps) / self.S.ex("sqrt_ab", t)

    def kpasses(self, x, t, K, jitter=False):
        """K passes at (x_t, t): stochastic VNN passes, or det passes at jittered inputs. Returns x0, eps, v
        as (K,n,d). With jitter the x0 is for the jittered input (a perturbation spread)."""
        xs, fs, vs = [], [], []
        for k in range(K):
            xi = x + (self.S.ex("betas", t).sqrt() * torch.randn_like(x) if (jitter and k > 0) else 0.0)
            f, v = self.raw(xi, t)
            xs.append(self.x0_of(xi, t, f)); fs.append(f); vs.append(v)
        return torch.stack(xs), torch.stack(fs), torch.stack(vs)


def score_eps(toy, x, t):
    """eps of one driving pass (VNN: one stochastic pass)."""
    return toy.raw(x, t)[0]


def lss_eps(toy, x, t, f, alpha, delta, probes=3):
    """Laplacian score sharpening in eps units. s = -eps/sqrt(1-ab); s <- s - alpha * Lap(s)."""
    s1 = toy.S.ex("sqrt_1mab", t)
    s = -f / s1
    lap = torch.zeros_like(s)
    for _ in range(probes):
        v = torch.randint(0, 2, x.shape, device=x.device).float() * 2 - 1
        sp = -score_eps(toy, x + delta * v, t) / s1
        sm = -score_eps(toy, x - delta * v, t) / s1
        lap += (sp - 2 * s + sm) / delta ** 2
    lap /= probes
    return -(s - alpha * lap) * s1


def udesc_step(toy, x, t, K, lam, jitter, clip):
    """One uncertainty-descent step on x_t. Returns the moved x and U before the move."""
    grs, Us = [], []
    for c in range(0, len(x), 10000):  # chunked: the K-pass graph for 100k points does not fit in 3 GB
        with torch.enable_grad():
            xg = x[c:c + 10000].detach().requires_grad_(True)
            x0k, _, _ = toy.kpasses(xg, t[c:c + 10000], K, jitter=jitter)
            Uc = x0k.var(0, unbiased=False).sum(1)
            (gc,) = torch.autograd.grad(Uc.sum(), xg)
        grs.append(gc); Us.append(Uc.detach())
    gr, U = torch.cat(grs), torch.cat(Us)
    step = lam * gr
    if clip is not None:  # cap the move at clip * sqrt(beta_t) per sample
        cap = clip * toy.S.ex("betas", t).sqrt()
        nrm = step.norm(dim=1, keepdim=True)
        step = step * torch.clamp(cap / (nrm + 1e-12), max=1.0)
    return (x - step).detach(), U.detach()


@torch.no_grad()
def tail(toy, x, t_start, g, opt, thr_c=None):
    """Reverse chain from state x at t_start down to 0. Returns x, scores, nfe (n,), n_trig."""
    S, n, d = toy.S, x.shape[0], toy.dim
    W, K = opt["W"], opt.get("K", 8)
    TU, TG = opt.get("TU", 0), opt.get("TG", 0)
    mode, guide = opt.get("step", "plain"), opt.get("guide", None)
    jit = opt.get("jspread", False) and not toy.vnn
    nfe = torch.zeros(n, device=x.device)
    sp_acc = torch.zeros(n, device=x.device)
    x0_hist, n_trig = [], 0
    snap = opt.get("snap")
    for ti in range(t_start, -1, -1):
        if snap is not None and ti in snap:
            snap[ti] = (x.clone(), g.get_state(), nfe.clone())
        t = torch.full((n,), ti, device=x.device, dtype=torch.long)
        if guide == "udesc" and ti < TG and (toy.vnn or jit):
            x, _ = udesc_step(toy, x, t, K, opt["lam"], jit, opt.get("clip"))
            nfe += 2 * K
        rec = opt.get("rec")
        uses_k = opt.get("step_signal", "spread") == "spread" or mode == "medoid"
        need_k = (toy.vnn or jit) and (ti < W or (ti < TU and uses_k and (mode != "plain" or rec is not None)))
        k_here = K if need_k else 1
        x0k, fk, vk = toy.kpasses(x, t, k_here, jitter=jit)
        nfe += k_here
        f, v, x0 = fk[0], vk[0], x0k[0]
        spc = x0k.std(0) if k_here > 1 else None
        if ti < TU and (mode != "plain" or rec is not None):
            if opt.get("step_signal", "spread") == "spread":
                u = spc
                alt = fk.mean(0)
            else:  # running variance of the driving x0 over the last 4 steps (det-compatible, free)
                hist = torch.stack(x0_hist[-3:] + [x0])
                u = hist.var(0, unbiased=False)
                alt = (x - S.ex("sqrt_ab", t) * hist.mean(0)) / S.ex("sqrt_1mab", t)
            if rec is not None:
                rec[ti] = torch.quantile(u.flatten()[:200000].float(), opt["qc"]).item()
            if mode == "plain":
                pass
            elif mode == "medoid":
                if k_here > 1:
                    j = ((x0k - x0k.mean(0, keepdim=True)) ** 2).sum(-1).argmin(0)
                    ar = torch.arange(n, device=x.device)
                    f, v, x0 = fk[j, ar], vk[j, ar], x0k[j, ar]
            else:
                trig = u > thr_c[ti]
                n_trig += int(trig.any(1).sum())
                if mode == "damp":
                    f = torch.where(trig, alt, f)
                    x0 = toy.x0_of(x, t, f)
        if guide == "lss" and ti < TG:
            f = lss_eps(toy, x, t, f, opt["alpha"], opt["delta"])
            x0 = toy.x0_of(x, t, f)
            nfe += 6
        if ti < max(W, TU):
            x0_hist.append(x0)
        if ti < W and spc is not None:
            sp_acc += spc.mean(1)
        if toy.lv:
            var = 1e-6 + torch.exp(S.ex("post_logvar", t)) * torch.exp(v)
        else:
            var = S.ex("betas", t).expand(n, d)
        if ti < TU and mode == "churn":
            var = torch.where(trig, var * (1 + opt.get("gamma", 1.0)), var)
        mu = core.to_mean("eps", f, x, t, S)
        x = mu + var.sqrt() * torch.randn(n, d, generator=g, device=x.device) if ti > 0 else mu
    hw = torch.stack(x0_hist[-W:])
    scores = {"hal": hw.var(0, unbiased=False).mean(1), "random": torch.rand(n, generator=g, device=x.device)}
    if toy.vnn or jit:
        scores["spread"] = sp_acc / W
    return x, scores, nfe, n_trig


@torch.no_grad()
def head(toy, n, seed, TC):
    """Plain chain from T-1 down to TC (inclusive start of the tail is TC-1). Returns x_TC-state, nfe."""
    S, dev = toy.S, toy.device
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, toy.dim, generator=g, device=dev)
    for ti in range(S.T - 1, TC - 1, -1):
        t = torch.full((n,), ti, device=dev, dtype=torch.long)
        f, v = toy.raw(x, t)
        var = (1e-6 + torch.exp(S.ex("post_logvar", t)) * torch.exp(v)) if toy.lv else S.ex("betas", t).expand(n, toy.dim)
        x = core.to_mean("eps", f, x, t, S) + var.sqrt() * torch.randn(n, toy.dim, generator=g, device=dev)
    return x, float(S.T - TC)


@torch.no_grad()
def run_arm(toy, xh, nfe_head, TC, seed, opt, thr=None, thr_c=None, pre=None):
    """Tail from the cached head state plus optional restart rounds. pre = (x, scores, nfe) of a finished
    plain tail (torch tensors) to restart from instead of re-running the tail."""
    dev, S, n = toy.device, toy.S, xh.shape[0]
    torch.manual_seed(seed + 7)
    g = torch.Generator(device=dev).manual_seed(seed + 7)
    if opt.get("from_snap") is not None:  # resume the paired plain run at a cached step
        ts, (xs, gs, nfs) = opt["from_snap"]
        g.set_state(gs)
        o = {k: v for k, v in opt.items() if k not in ("from_snap", "snap")}
        x, sc, nfe, ntr = tail(toy, xs.clone(), ts, g, o, thr_c)
        nfe = nfe + nfs + nfe_head
    elif pre is None:
        x, sc, nfe, ntr = tail(toy, xh.clone(), TC - 1, g, opt, thr_c)
        nfe = nfe + nfe_head
    else:
        x, sc, nfe, ntr = pre[0].clone(), {k: v.clone() for k, v in pre[1].items()}, pre[2].clone(), 0
        g.manual_seed(seed + 11)
    info = {"trig_steps": ntr, "restarted": []}
    sig, R = opt.get("signal"), opt.get("R", 0)
    if sig and R:
        tr = opt["t_r"]
        ab = S.ab[tr].item()
        for r in range(R):
            if sig == "random":
                flag = (torch.rand(n, generator=g, device=dev) < opt["q"]) if r == 0 else torch.zeros(n, dtype=torch.bool, device=dev)
            else:
                flag = sc[sig] > thr
            idx = flag.nonzero().squeeze(1)
            info["restarted"].append(int(len(idx)))
            if len(idx) == 0:
                break
            xr = math.sqrt(ab) * x[idx] + math.sqrt(1 - ab) * torch.randn(len(idx), toy.dim, generator=g, device=dev)
            xn, scn, nfen, _ = tail(toy, xr, tr, g, opt, thr_c)
            x[idx] = xn
            for k in sc:
                sc[k][idx] = scn[k]
            nfe[idx] += nfen
    if opt.get("torch_out"):
        return x, sc, nfe, info
    return x.cpu().numpy(), {k: v.cpu().numpy() for k, v in sc.items()}, nfe.cpu().numpy(), info


def knn_pr(gen, real, k=5, n=10000, seed=0):
    """Improved precision/recall (Kynkaanniemi et al. 2019) with k-NN balls, n points each."""
    rng = np.random.default_rng(seed)
    gen = torch.as_tensor(gen[rng.choice(len(gen), min(n, len(gen)), replace=False)], dtype=torch.float32, device="cuda")
    real = torch.as_tensor(real[rng.choice(len(real), min(n, len(real)), replace=False)], dtype=torch.float32, device="cuda")

    def radii(a):
        return torch.cdist(a, a).kthvalue(k + 1, dim=1).values

    rr, rg = radii(real), radii(gen)
    prec = (torch.cdist(gen, real) <= rr[None]).any(1).float().mean().item()
    rec = (torch.cdist(real, gen) <= rg[None]).any(1).float().mean().item()
    return prec, rec


def is_hall(toy, x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=1e3, posinf=1e3, neginf=-1e3)
    return np.sqrt(((x[:, None] - toy.modes[None]) ** 2).sum(-1)).min(1) >= 6 * toy.sigma


def metrics(toy, x, n_eval):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=1e3, posinf=1e3, neginf=-1e3)
    m = toy.modes
    d = np.sqrt(((x[:, None] - m[None]) ** 2).sum(-1))
    dmin, near = d.min(1), d.argmin(1)
    inm = dmin < 6 * toy.sigma
    occ = np.bincount(near[inm], minlength=len(m))
    res = x[inm] - m[near[inm]]
    prec, rec = knn_pr(x, toy.real)
    return dict(hall=100 * float(1 - inm.mean()), modes=int((occ > 0.02 * len(x)).sum()),
                occ_cv=float(occ.std() / occ.mean()), kld=core.hist_kld(x, toy.real, n_eval=n_eval),
                width=float(res.std() / toy.sigma), prec=prec, rec=rec)
