"""VNN version of core.Denoiser, plus a train/eval loop mirroring core.run.

Architecture mirrors core.Denoiser exactly (LayerNorms, LeakyReLU(0.02), the
shared-TemporalLayer quirk, core.timestep_embedding, widths), with every XLinear
replaced by vnn.variational.VariationalLinear. Both sub-layers (.means, .stds)
get core.XLinear's init (Xavier-uniform weights, zero bias).

The OUTPUT layer VariationalLinear(mid, 2) is never sampled: its sub-nets are read
directly as the two heads,
    head1 = out_fc.means(h)  -> f, the mean-type output (interpreted per cfg param)
    head2 = out_fc.stds(h)   -> v, the variance log-ratio (var = floor + beta~_t e^v)
and forward() returns cat([head1, head2]), i.e. core's learned_var layout.

trunk="off": stds=None on every non-output VariationalLinear (deterministic model).
trunk="on" : trunk stds live; each forward draws fresh noise, so the heads vary
             between passes (the VNN's own epistemic-style spread).

learned_var=False (default True): forward() returns head1 only, the variance is the
fixed beta_t and the loss is the mean loss alone. out_fc.stds is then unused.

prior_kl > 0 (trunk on only) adds a BBB-style penalty on the trunk activations
a = m + s*xi. The VNN has deterministic weights, so this is a KL per activation
unit to a prior N(0, prior_std^2), averaged over all trunk units:
    prior_mode="std" : 0.5 [s^2/sp^2 - 1 - log(s^2/sp^2)]   (pulls |s| towards sp)
    prior_mode="full": the full KL, i.e. the above + 0.5 m^2/sp^2
and the training loss becomes task + prior_kl * KL_prior.

Usage: python vnn_model.py '<cfg json>' <out_dir>   (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vnn.variational import VariationalLinear

import core
from calib import calibration_by_t


def VLinear(i, o, bias=True):
    layer = VariationalLinear(i, o, bias=bias)
    for sub in (layer.means, layer.stds):
        nn.init.xavier_uniform_(sub.weight)
        if sub.bias is not None:
            nn.init.zeros_(sub.bias)
    return layer


class VTemporalLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.fc1 = VLinear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.fc2 = VLinear(d, d, bias=False)
        self.enc = VLinear(d, d)

    def forward(self, x, temb):
        out = self.fc1(F.leaky_relu(self.norm1(x), 0.02))
        out = out + self.enc(temb)
        out = self.fc2(F.leaky_relu(self.norm2(out), 0.02))
        return out + x


class VNNDenoiser(nn.Module):
    def __init__(self, d_in=2, mid=128, n_layers=3, share_layers=True, trunk="off", learned_var=True):
        super().__init__()
        self.mid, self.dim = mid, d_in
        self.learned_var = learned_var
        self.acts = None  # set to a list to record (m, s) of every trunk activation
        self.in_fc = VLinear(d_in, mid, bias=False)
        if share_layers:
            layer = VTemporalLayer(mid)
            self.layers = nn.ModuleList([layer] * n_layers)
        else:
            self.layers = nn.ModuleList([VTemporalLayer(mid) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(mid)
        self.out_fc = VLinear(mid, d_in)
        self.t_proj = nn.Sequential(VLinear(mid, mid), nn.LeakyReLU(0.02))
        if trunk == "off":
            for m in self.trunk_layers():
                m.stds = None
        elif trunk != "on":
            raise ValueError(trunk)
        for m in self.trunk_layers():
            m.means.register_forward_hook(self._record("m"))
            if m.stds is not None:
                m.stds.register_forward_hook(self._record("s"))

    def _record(self, kind):
        def hook(module, inp, out):
            if self.acts is not None:
                self.acts.append((kind, out))
        return hook

    def prior_kl(self, prior_std, mode="std", eps=1e-8):
        """Mean per-unit KL(N(m, s^2) || N(0, prior_std^2)) over the recorded activations."""
        ms = [o for k, o in self.acts if k == "m"]
        ss = [o for k, o in self.acts if k == "s"]
        sp2 = prior_std ** 2
        tot, n = 0.0, 0
        for m, s in zip(ms, ss):
            s2 = s ** 2 + eps
            kl = 0.5 * (s2 / sp2 - 1.0 - torch.log(s2 / sp2))
            if mode == "full":
                kl = kl + 0.5 * m ** 2 / sp2
            elif mode != "std":
                raise ValueError(mode)
            tot, n = tot + kl.sum(), n + kl.numel()
        return tot / n, float(torch.cat([s.detach().abs().flatten() for s in ss]).mean())

    def trunk_layers(self):
        return [m for m in self.modules() if isinstance(m, VariationalLinear) and m is not self.out_fc]

    def heads(self, x, t):
        temb = self.t_proj(timestep_embedding(t, self.mid))
        h = self.in_fc(x)
        for layer in self.layers:
            h = layer(h, temb)
        h = self.out_norm(h)
        return self.out_fc.means(h), self.out_fc.stds(h)

    def forward(self, x, t):
        if not self.learned_var:
            return self.heads(x, t)[0]
        return torch.cat(self.heads(x, t), dim=1)


timestep_embedding = core.timestep_embedding


def make_vnn(cfg):
    return VNNDenoiser(d_in=core.data_dim(cfg), mid=cfg.get("mid", 128), n_layers=cfg.get("n_layers", 3),
                       share_layers=cfg.get("share_layers", True), trunk=cfg["trunk"],
                       learned_var=cfg.get("learned_var", True))


class MeanPass:
    """Context manager: temporarily silence trunk noise (means-only forward)."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.saved = [(m, m.stds) for m in self.model.trunk_layers()]
        for m, _ in self.saved:
            m.stds = None

    def __exit__(self, *a):
        for m, s in self.saved:
            m.stds = s


def run_vnn(cfg, out_dir, device="cuda:0", log=print):
    os.makedirs(out_dir, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    real, modes, s = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    model = make_vnn(cfg).to(device)
    wb = core.WandbLog(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3), betas=(0.9, 0.999))
    data = torch.as_tensor(core.train_data(cfg, real), device=device)
    bs = cfg.get("batch_size", 1000)
    param, loss_kind = cfg["param"], cfg["loss"]
    lv = cfg.get("learned_var", True)
    beta_kl = cfg.get("prior_kl", 0.0)
    if beta_kl > 0 and cfg["trunk"] != "on":
        raise ValueError("prior_kl needs trunk='on'")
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
            if beta_kl > 0:
                model.acts = []
            loss, stats = core.loss_fn(param, loss_kind, model(xt, t), x0, eps, xt, t, S,
                                       learned_var=lv, vlb_weight=cfg.get("vlb_weight", 1.0))
            if beta_kl > 0:
                kl_prior, trunk_std = model.prior_kl(cfg.get("prior_std", 1.0), cfg.get("prior_mode", "std"))
                model.acts = None
                loss = loss + beta_kl * kl_prior
                stats.update(prior_kl=kl_prior.item(), trunk_std=trunk_std)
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
            ns, ss = cfg.get("n_samples", 10000), cfg.get("sample_seed", 0)
            x = core.sample(model, param, S, ns, device, seed=ss, learned_var=lv, dim=real.shape[1]).cpu().numpy()
            met = core.sample_metrics(x, modes, sigma, real=real)
            diag = core.eps_error_by_t(model, param, S, real, device, learned_var=lv)
            cal = calibration_by_t(model, param, S, real, modes, s, device) if lv else {}
            ev = {"epoch": ep, "metrics": met, "eps_err": diag, "calib": cal}
            if cfg["trunk"] == "on":
                with MeanPass(model):
                    xm = core.sample(model, param, S, ns, device, seed=ss, learned_var=lv,
                                     dim=real.shape[1]).cpu().numpy()
                    ev["metrics_meanpass"] = core.sample_metrics(xm, modes, sigma, real=real)
                    if lv:
                        ev["calib_meanpass"] = calibration_by_t(model, param, S, real, modes, s, device)
            ev["elapsed_s"] = time.time() - t0
            extra = {f"calib/variance_ratio_t{k}": c["model_ratio"] for k, c in cal.items()}
            if "metrics_meanpass" in ev:
                extra.update({f"eval_noise_silenced/{k}": v for k, v in ev["metrics_meanpass"].items()})
            wb.eval(ep, met, diag, x, modes, sigma, extra=extra)
            record["evals"].append(ev)
            np.savez_compressed(os.path.join(out_dir, f"{cfg['name']}_e{ep}.npz"), x=x.astype(np.float32))
            if ep in cfg.get("save_at", []):  # intermediate checkpoints, e.g. for spread_halluc.py
                torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}_e{ep}.pt"))
            log(f"[{cfg['name']}] e{ep}: modes {met['modes_covered']}/{len(modes)} in6 {100*met['in6']:.2f}% "
                f"meanD {met['mean_dist']:.4f} kld {met['kld']:.3f} | eps_err " +
                " ".join(f"{k}:{v:.3f}" for k, v in diag.items()) + " | ratio/oracle " +
                " ".join(f"{k}:{c['model_ratio']:.2f}/{c['oracle_ratio']:.2f}" for k, c in cal.items()))
            with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
                json.dump(record, fh, indent=1)
    if cfg.get("save_model", True):
        torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}.pt"))
    wb.finish()
    return record


if __name__ == "__main__":
    run_vnn(json.loads(sys.argv[1]), sys.argv[2], device="cuda:0")
