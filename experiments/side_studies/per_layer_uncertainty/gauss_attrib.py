"""Per-layer attribution of the output x0 spread of the toy VNN.

Same sampler as gauss_layers.py (one fully stochastic pass drives each step). At every step with t < T_ATTR we run,
for each noise site j (each call of a trunk VariationalLinear, 11 in total), K passes in which only site j keeps
its noise (every other site returns its mean m), and record the std of the predicted x0 across those passes
(mean over dims). This is the part of the output spread that the noise injected at layer j produces on its own.
The all-sites x0 spread (K passes, every site noisy) is recorded alongside.

Usage: python gauss_attrib.py <model.pt> <run json> <out.npz> [n] [K] [seed] [chunk]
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

T_ATTR = 16


class Gate:
    """Forward hooks on the trunk VariationalLinear modules. With self.only = j, every call except call j returns
    its mean (the stds sub-layer output is still computed but not used)."""

    def __init__(self, model):
        self.only, self.k, self._m = None, 0, {}
        mods = [m for m in model.modules() if isinstance(m, VariationalLinear) and m is not model.out_fc]
        for mod in mods:
            mod.means.register_forward_hook(lambda md, i, o, mod=mod: self._m.__setitem__(mod, o))
            mod.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        j = self.k
        self.k += 1
        if self.only is not None and j != self.only:
            return self._m[mod]
        return out


@torch.no_grad()
def run_chunk(model, gate, param, S, n, K, device, seed, n_sites=11):
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    dim = model.dim
    x = torch.randn(n, dim, generator=g, device=device)
    att = torch.zeros(n, T_ATTR, n_sites + 1, device=device)
    last_x0 = []
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        sab, s1 = S.ex("sqrt_ab", t), S.ex("sqrt_1mab", t)
        x0_of = lambda f: (x - s1 * core.mean_to_eps(core.to_mean(param, f, x, t, S), x, t, S)) / sab
        gate.only, gate.k = None, 0
        out = model(x, t)
        f, v = out.chunk(2, dim=1)
        mu = core.to_mean(param, f, x, t, S)
        if ti < 15:
            last_x0.append(x0_of(f))
        if ti < T_ATTR:
            for j in list(range(n_sites)) + [None]:
                xs = []
                for _ in range(K):
                    gate.only, gate.k = j, 0
                    xs.append(x0_of(model(x, t)[:, :dim]))
                att[:, ti, n_sites if j is None else j] = torch.stack(xs).std(0).mean(1)
            gate.only = None
        var = 1e-6 + torch.exp(S.ex("post_logvar", t)) * torch.exp(v)
        x = mu + var.sqrt() * torch.randn(n, dim, generator=g, device=device) if ti > 0 else mu
    lx = torch.stack(last_x0).cpu().numpy()
    return x.cpu().numpy(), att.cpu().numpy(), pm.hal_score(lx[-8:])


def main():
    pt, cfg_path, out_path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 30000
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 200
    chunk = int(sys.argv[7]) if len(sys.argv) > 7 else 30000
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.1")))
    cfg = json.load(open(cfg_path))["config"]
    model = make_vnn(cfg).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    gate = Gate(model)
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    X, A, H = [], [], []
    for k, i in enumerate(range(0, n, chunk)):
        x, att, hal = run_chunk(model, gate, cfg["param"], S, min(chunk, n - i), K, device, seed * 1000 + k)
        X.append(x), A.append(att), H.append(hal)
    x = np.concatenate(X)
    att = np.concatenate(A)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = ~(d < 6 * sigma)
    np.savez_compressed(out_path, x=x, hall=hall, att=att.astype(np.float32), hal_t8=np.concatenate(H))
    print(f"hall {hall.sum()}/{len(hall)}")
    a8 = att[:, :8].mean(1)
    for j in range(a8.shape[1]):
        print(f"  site {j:2d} x0 spread t<8 AUROC {pm.auroc(a8[:, j], hall):.3f}  mean hall {a8[hall, j].mean():.3e} in {a8[~hall, j].mean():.3e}")
    print(f"  Hal t<8 AUROC {pm.auroc(np.concatenate(H), hall):.3f}")


if __name__ == "__main__":
    main()
