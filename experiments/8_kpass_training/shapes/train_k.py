"""SIMPLE SHAPES VNN trained with K forward passes per step.

vnndiff/shapes/train.py draws the VNN noise once per step, so its loss E_xi ||eps - f||^2 equals the error of the
mean prediction plus the spread across xi, and training pushes the spread down. Here each step runs K passes:
  mu = mean of the K outputs, v = per-pixel variance across them (ddof=1)
  loss = ||eps - mu||^2 + var_weight * 0.5 * [ r^2 / (v + var_floor) + log(v + var_floor) ],  r = (eps - mu) held fixed
The first term trains the mean as det is trained. The second is a Gaussian likelihood in v alone (the mean frozen,
as the learned-variance head's vb term), so the spread is rewarded when it matches the error. The prior KL, the vb
term (on the K-mean output) and everything else follow train.py. With noise "middle" or "dec" the encoder runs once
and the middle block and decoder run K times. With noise "all" the whole network runs K times.

The spread term's weight is 0 for the first var_start epochs (the mean trains first, since the zero-initialised
output gives v near 0 and r^2 / v near 1e8 at the start) and then ramps linearly to var_weight over var_ramp epochs.

With var_params="stds" (default) the spread term's gradient reaches only the noise-scale layers (Noisy.stds), so the
mean path (encoder, means, decoder) is trained by the MSE, the vb term and nothing else. A one-epoch check from the
trained fix_mid_s1 with the gradient reaching every weight drove the spread from 5e-8 to 0.23 and the MSE from 0.001
to 0.20. var_params="all" restores that behaviour.

cfg: train.py's keys plus var_params, train_K, var_weight, var_floor, var_start, var_ramp, per_pass (added 11 December:
the squared error and the vb term are computed per pass and averaged over the K passes, as train_step(samples=K) of
the VNN reference library does, where the default takes both on the K-mean output), and init (optional path of a
state dict to start from). Sampling and scoring are train.sample_and_score.
Usage: python train_k.py '<json cfg>' <out_dir>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import train  # noqa: E402  (first: it puts param_study on the path)
import labels  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
import unets  # noqa: E402
from diffusion import GaussianDiffusion, vb_term  # noqa: E402

# The authors' AttentionBlock always runs through their custom checkpoint, which frees its inputs after one backward.
# var_params="stds" needs two backward passes through the graph, so attention runs without checkpointing here
# (same numbers, more memory).
unets.AttentionBlock.forward = lambda self, x: self._forward(x)

class SharedDropout(nn.Module):
    """Dropout whose mask is shared by the K copies of each input in forward_k, so the passes differ only through the
    VNN noise. Plain nn.Dropout draws a fresh mask per copy, and in training mode that alone gave a K-pass spread of
    5e-4 while the VNN noise gave 2e-13 (k8_fix_mid_s0_resumed). Outside forward_k (K = 1) it is ordinary dropout."""

    def __init__(self, p):
        super().__init__()
        self.p, self.K = p, 1

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        n = len(x) // self.K
        mask = (torch.rand((n, *x.shape[1:]), device=x.device) >= self.p).to(x.dtype) / (1 - self.p)
        return x * mask.repeat(self.K, *[1] * (x.dim() - 1))


def share_dropout(model):
    """Swap every nn.Dropout in the UNet for SharedDropout."""
    for part in (model.net.input_blocks, model.net.middle_block, model.net.output_blocks):
        for mod in list(part.modules()):
            for name, child in mod.named_children():
                if isinstance(child, nn.Dropout):
                    setattr(mod, name, SharedDropout(child.p))
    return model


DEFAULTS = {**train.DEFAULTS, "model": "vnn", "noise": "middle", "train_K": 8, "var_weight": 1.0, "var_floor": 1e-6,
            "var_start": 10, "var_ramp": 10, "init": None, "var_params": "stds", "per_pass": False}


def set_k(model, K):
    for m in model.modules():
        if isinstance(m, SharedDropout):
            m.K = K


def forward_k(model, x, t, K):
    """K passes of a VNNUNet, sharing one encoder pass unless the noise is in every layer. Returns [K, N, C, H, W]."""
    net = model.net
    rep = lambda a: a.repeat(K, *[1] * (a.dim() - 1))  # pass-major: rows k*N .. (k+1)*N - 1
    if model.noise == "all":
        set_k(model, K)
        out = net(rep(x), rep(t))
        set_k(model, 1)
        return out.view(K, len(x), *out.shape[1:])
    emb = net.time_embed(unets.timestep_embedding(t, net.model_channels))
    h, hs = x.type(net.dtype), []
    for module in net.input_blocks:
        h = module(h, emb)
        hs.append(h)
    set_k(model, K)
    emb, h, hs = rep(emb), rep(h), [rep(a) for a in hs]
    h = net.middle_block(h, emb)
    for module in net.output_blocks:
        h = torch.cat([h, hs.pop()], dim=1)
        h = module(h, emb)
    out = net.out(h.type(x.dtype))
    set_k(model, 1)
    return out.view(K, len(x), *out.shape[1:])


@torch.no_grad()
def eval_spread(model, diff, K, device, n=256, seed=777):
    """Spread across K passes in eval mode (dropout off), on n validation images at fixed t, in float64."""
    model.eval()
    X = np.load(os.path.join(os.path.dirname(train.DEFAULTS["data"]), "val.npz"))["X"][:n]
    x0 = torch.as_tensor(X, dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
    g = torch.Generator(device=device).manual_seed(seed)
    res = {}
    for tv in (10, 200, 500, 800, 950):
        t = torch.full((n,), tv, device=device)
        eps = torch.randn(x0.shape, generator=g, device=device)
        ab = diff.s["alpha_bar"][t].float().view(-1, 1, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        outs = torch.cat([forward_k(model, xt[i:i + 8], t[i:i + 8], K)[:, :, :1] for i in range(0, n, 8)], 1).double()
        mu = outs.mean(0)
        res[str(tv)] = dict(spread=outs.var(0).mean().item(), mse=((mu - eps) ** 2).mean().item())
    return res


def run(cfg, out_dir, device="cuda:0", log=print):
    cfg = {**DEFAULTS, **cfg}
    if cfg["model"] != "vnn":
        raise ValueError("train_k needs a VNN")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    X = np.load(cfg["data"])["X"]
    data = torch.as_tensor(X, dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
    model = share_dropout(train.make_model(cfg)).to(device)
    model.noise = cfg["noise"]
    if cfg["init"]:
        model.load_state_dict(torch.load(cfg["init"], map_location=device))
    diff = GaussianDiffusion(1000, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bs, mb, K, beta_kl = cfg["batch_size"], cfg["micro_batch"], cfg["train_K"], cfg["prior_kl"]
    record = {"config": cfg, "loss_curve": []}
    var_ps = [p for m in model.noisy() for p in m.stds.parameters()] if cfg["var_params"] == "stds" else None
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        lam = cfg["var_weight"] * min(1.0, max(0.0, (ep - cfg["var_start"] + 1) / max(cfg["var_ramp"], 1)))
        perm = torch.randperm(len(data), device=device)
        tot, nb, stats = 0.0, 0, {}
        add = lambda k, v, w: stats.__setitem__(k, stats.get(k, 0.0) + v * w)
        for i in range(0, len(data), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), mb):
                x0 = data[idx[j:j + mb]]
                w = len(x0) / len(idx)
                t = torch.randint(diff.T, (len(x0),), device=device)
                xt, eps = diff.q_sample(x0, t)
                acts = model.record(True) if beta_kl > 0 else None
                outs = forward_k(model, xt, t, K)
                mu, v = outs[:, :, :1].mean(0), outs[:, :, :1].var(0)
                if cfg["per_pass"]:      # VNN reference library (train_step(samples=K)): the loss of each pass, averaged
                    mse = ((outs[:, :, :1] - eps) ** 2).mean()
                    add("mse_kmean", ((mu - eps) ** 2).mean().item(), w)
                else:
                    mse = ((mu - eps) ** 2).mean()
                r2 = ((eps - mu) ** 2).detach()
                nll = 0.5 * (r2 / (v + cfg["var_floor"]) + torch.log(v + cfg["var_floor"])).mean()
                loss = mse if var_ps is not None else mse + lam * nll
                add("mse", mse.item(), w); add("nll", nll.item(), w); add("spread", v.mean().item(), w)
                if cfg["learned_var"]:
                    vb = (torch.stack([vb_term(diff, o, x0, xt, t).mean() for o in outs]).mean() if cfg["per_pass"]
                          else vb_term(diff, outs.mean(0), x0, xt, t).mean())
                    loss = loss + cfg["vlb_weight"] * vb
                    add("vb", vb.item(), w)
                if beta_kl > 0:
                    model.record(False)
                    kl, s_abs = model.prior_kl(acts, cfg["prior_std"])
                    loss = loss + beta_kl * kl
                    add("prior_kl", kl.item(), w); add("trunk_std", s_abs, w)
                loss = loss * w
                if var_ps is not None and lam > 0:
                    gs = torch.autograd.grad(lam * nll * w, var_ps, retain_graph=True)
                    for p, g in zip(var_ps, gs):
                        p.grad = g if p.grad is None else p.grad + g
                loss.backward()
                tot += loss.item()
            opt.step()
            nb += 1
            with torch.no_grad():
                for k, val in model.state_dict().items():
                    if val.dtype.is_floating_point:
                        ema[k].mul_(cfg["ema"]).add_(val, alpha=1 - cfg["ema"])
                    else:
                        ema[k].copy_(val)
        st = {k: val / nb for k, val in stats.items()}
        record["loss_curve"].append({"epoch": ep + 1, "loss": tot / nb, "var_weight": lam, **st, "elapsed_s": time.time() - t0})
        log(f"[{cfg['name']}] epoch {ep + 1}/{cfg['epochs']} loss {tot / nb:.4f} " +
            " ".join(f"{k} {val:.4g}" for k, val in st.items()) + f" ({time.time() - t0:.0f}s)")
        if not np.isfinite(tot):
            raise FloatingPointError("non-finite loss")
        if cfg["save_every"] and (ep + 1) % cfg["save_every"] == 0:
            torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}_e{ep + 1}.pt"))
    torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}.pt"))
    torch.save(ema, os.path.join(out_dir, f"{cfg['name']}_ema.pt"))
    record["train_s"] = time.time() - t0
    record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    record["eval_spread"] = eval_spread(model, diff, K, device)
    log(f"[{cfg['name']}] eval-mode spread by t: " +
        " ".join(f"{k}: {v['spread']:.2e}" for k, v in record["eval_spread"].items()))

    Xs, res = train.sample_and_score(model, diff, cfg, device, log)
    lab = labels.label(Xs)
    record["labels"] = labels.summary(lab)
    record["n_hall"] = int(lab["hall"].sum())
    record["scores"] = {k: pm.report(res[k], lab["hall"]) for k in ("hal", "spread", "hal_traj", "spread_traj") if k in res}
    record["sample_s"] = time.time() - t0 - record["train_s"]
    np.savez_compressed(os.path.join(out_dir, f"{cfg['name']}_samples.npz"), X=Xs,
                        **{k: val.astype(np.float16 if val.ndim > 1 else np.float32) for k, val in res.items()},
                        **{f"lab_{k}": val for k, val in lab.items()})
    with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    log(f"[{cfg['name']}] hallucinations {100 * lab['hall'].mean():.2f}% | " +
        " ".join(f"{k}: AUROC {val['auroc']:.3f}" for k, val in record["scores"].items()))
    return record


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])
