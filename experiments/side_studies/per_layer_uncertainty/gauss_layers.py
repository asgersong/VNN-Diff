"""Per-layer output-distribution uncertainty of the toy VNN (vnndiff/gaussians/vnn_model.py) during reverse sampling.

Sampling is the same ancestral loop as param_study/spread_halluc.run (one stochastic pass drives each step,
learned variance as in core.sample). At every step t and for every trunk VariationalLinear CALL (the shared
TemporalLayer is applied three times, so each application is its own site) we record, per sample:
  an_s   analytic std of the layer output, mean over units of |s(h)|, from the driving pass
  an_r   relative analytic std, mean|s| / mean|m| over units, from the driving pass
  emp    empirical std of the layer output a = m + s xi across K extra passes at the same x_t, mean over
         units (this includes the noise propagated from the layers below)
and at the output: x0_sp (std of predicted x0 across the K passes, mean over dims, the "x0 spread").
Per-sample features are averaged within log-spaced t bins. Full per-step trajectories are kept for every
hallucinated sample plus up to N_TRAJ_NORMAL in-support samples per chunk.

The K extra passes run at every step with t < 64 and every 8th step above (see K_ALL_BELOW), so the emp and
x0_sp bins above t = 64 average fewer steps, and the trajectories hold NaN there at the skipped steps.

Usage: python gauss_layers.py <model.pt> <run json> <out.npz> [n] [K] [seed] [chunk]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/layer_unc")
import core  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from vnn_model import make_vnn  # noqa: E402
from vnn.variational import VariationalLinear  # noqa: E402

EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1000])
FEATS = ("an_s", "an_r", "emp")
N_TRAJ_NORMAL = 200
K_ALL_BELOW, K_EVERY = 64, 8  # the K extra passes run at every step with t < 64 and at every 8th step above


class Recorder:
    """Hooks every trunk VariationalLinear; after a forward, self.calls holds (site, m, s, a) per call."""

    def __init__(self, model):
        self.names = {m: n for n, m in model.named_modules() if isinstance(m, VariationalLinear) and m is not model.out_fc}
        self.calls, self._last = [], {}
        for mod in self.names:
            mod.means.register_forward_hook(lambda md, i, o, mod=mod: self._last.__setitem__((mod, "m"), o))
            mod.stds.register_forward_hook(lambda md, i, o, mod=mod: self._last.__setitem__((mod, "s"), o))
            mod.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.calls.append((self.names[mod], self._last[(mod, "m")], self._last[(mod, "s")], out))

    def reset(self):
        self.calls = []

    def site_names(self):
        seen, out = {}, []
        for n, *_ in self.calls:
            seen[n] = seen.get(n, 0) + 1
            out.append(f"{n}#{seen[n]}" if n.startswith("layers") else n)
        return [o.replace("layers.0.", "L").replace("t_proj.0", "t_proj") for o in out]


@torch.no_grad()
def run_chunk(model, rec, param, S, n, K, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)  # trunk noise uses the global RNG
    dim = model.dim
    x = torch.randn(n, dim, generator=g, device=device)
    tbin = np.searchsorted(EDGES, np.arange(S.T), side="right") - 1
    nb = len(EDGES) - 1
    acc, out_acc, names, traj, last_x0 = None, None, None, [], []
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        rec.reset()
        out = model(x, t)
        f, v = out.chunk(2, dim=1)
        if names is None:
            names = rec.site_names()
            L = len(names)
            acc = torch.zeros(n, L, nb, 3, device=device)
            out_acc = torch.zeros(n, nb, 2, device=device)  # x0_sp, eps_sp
        an_s = torch.stack([s.abs().mean(-1) for _, m, s, a in rec.calls], 1)
        an_r = torch.stack([s.abs().mean(-1) / (m.abs().mean(-1) + 1e-6) for _, m, s, a in rec.calls], 1)
        sab, s1 = S.ex("sqrt_ab", t), S.ex("sqrt_1mab", t)
        mu = core.to_mean(param, f, x, t, S)
        x0_hat = (x - s1 * core.mean_to_eps(mu, x, t, S)) / sab
        # K extra passes: Welford over passes for every site's output, and the output x0
        do_k = ti < K_ALL_BELOW or ti % K_EVERY == 0
        s1a = [torch.zeros_like(a) for *_, a in rec.calls]
        s2a = [torch.zeros_like(a) for *_, a in rec.calls]
        xk = []
        for _ in range(K if do_k else 0):
            rec.reset()
            fk = model(x, t)[:, :dim]
            for j, (_, _, _, a) in enumerate(rec.calls):
                s1a[j] += a
                s2a[j] += a * a
            xk.append((x - s1 * core.mean_to_eps(core.to_mean(param, fk, x, t, S), x, t, S)) / sab)
        b = tbin[ti]
        if do_k:
            emp = torch.stack([((q - p * p / K).clamp_min(0) / (K - 1)).sqrt().mean(-1) for p, q in zip(s1a, s2a)], 1)
            x0_sp = torch.stack(xk).std(0).mean(1)
            acc[:, :, b, 2] += emp
            out_acc[:, b, 0] += x0_sp
        else:
            emp = torch.full_like(an_s, float("nan"))
            x0_sp = torch.full_like(an_s[:, 0], float("nan"))
        feats = torch.stack([an_s, an_r, emp], -1)  # n, L, 3
        acc[:, :, b, :2] += feats[..., :2]
        traj.append(torch.cat([feats.flatten(1), x0_sp[:, None], x0_hat, x], 1).half().cpu())
        if ti < 15:
            last_x0.append(x0_hat)
        lv = S.ex("post_logvar", t)
        var = 1e-6 + torch.exp(lv) * torch.exp(v)
        x = mu + var.sqrt() * torch.randn(n, dim, generator=g, device=device) if ti > 0 else mu
    cnt = torch.tensor(np.bincount(tbin, minlength=nb), device=device, dtype=torch.float32)
    tk = np.array([ti for ti in range(S.T) if ti < K_ALL_BELOW or ti % K_EVERY == 0])
    cntk = torch.tensor(np.bincount(tbin[tk], minlength=nb), device=device, dtype=torch.float32)
    acc[..., :2] /= cnt[None, None, :, None]
    acc[..., 2] /= cntk[None, None, :]
    out_acc = out_acc / cntk[None, :, None]
    lx = torch.stack(last_x0).cpu().numpy()  # t = 14..0
    hal = {"hal_t<8": pm.hal_score(lx[-8:]), "hal_t<=8": pm.hal_score(lx[-9:]), "hal_t<15": pm.hal_score(lx)}
    traj = torch.stack(traj[::-1], 1)  # n, T (t ascending), D
    return x.cpu().numpy(), acc.cpu().numpy(), out_acc[..., 0].cpu().numpy(), hal, traj, names


def main():
    pt, cfg_path, out_path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 100
    chunk = int(sys.argv[7]) if len(sys.argv) > 7 else 25000
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.3")))
    cfg = json.load(open(cfg_path))["config"]
    model = make_vnn(cfg).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    rec = Recorder(model)
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    X, A, O, H, TR, TRH, IDX = [], [], [], {}, [], [], []
    for k, i in enumerate(range(0, n, chunk)):
        m = min(chunk, n - i)
        x, acc, out, hal, traj, names = run_chunk(model, rec, cfg["param"], S, m, K, device, seed * 1000 + k)
        d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
        hall = ~(d < 6 * sigma)
        keep = np.concatenate([np.where(hall)[0], np.where(~hall)[0][:N_TRAJ_NORMAL]])
        TR.append(traj[keep].numpy())
        TRH.append(hall[keep])
        IDX.append(keep + i)
        X.append(x), A.append(acc), O.append(out)
        for kk, vv in hal.items():
            H.setdefault(kk, []).append(vv)
        print(f"chunk {k}: n {m} hall {hall.sum()} ({100 * hall.mean():.3f}%)", flush=True)
    x = np.concatenate(X)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = ~(d < 6 * sigma)
    np.savez_compressed(out_path, x=x, hall=hall, dist_sigma=d / sigma, feats=np.concatenate(A).astype(np.float32),
                        x0_sp=np.concatenate(O).astype(np.float32), edges=EDGES, names=np.array(names),
                        feat_names=np.array(FEATS), traj=np.concatenate(TR), traj_hall=np.concatenate(TRH),
                        traj_idx=np.concatenate(IDX), modes=modes, sigma=sigma,
                        **{k: np.concatenate(v) for k, v in H.items()})
    print(f"total hall {hall.sum()}/{len(hall)}; sites {names}")
    print("AUROC x0_sp t<8:", pm.auroc(np.concatenate(O)[:, :6].mean(1), hall), "hal t<8:", pm.auroc(np.concatenate(H["hal_t<8"]), hall))


if __name__ == "__main__":
    main()
