"""Copy test: can the architecture output A(t) x_t (the part of mu that is a copy of
its input) precisely enough? Train f(x_t,t) -> A(t) x_t with the eps-space weighting
1/c(t)^2 (i.e. the error measured in implied-eps units, exactly how mu+eps_space
judges the copy). Report the residual implied-eps error per t bucket: anything not
far below the eps baseline's error (~0.1-0.4 at t<50) means the architecture cannot
even copy its input well enough for mu-prediction. CPU only."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json, sys, torch, numpy as np
import core
torch.set_num_threads(4)
S = core.Schedule()
real, modes, _ = core.gaussian8(10000, 0)
data = torch.as_tensor(real)
variants = {"default": {}, "nonorm": dict(out_norm=False), "noshare": dict(share_layers=False),
            "nonorm_noshare": dict(out_norm=False, share_layers=False), "mid512": dict(mid=512)}
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
out = {}
for vname, kw in variants.items():
    torch.manual_seed(0)
    m = core.make_model(kw)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for it in range(steps):
        x0 = data[torch.randint(len(data), (1000,))]
        t = torch.randint(S.T, (1000,))
        xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * torch.randn_like(x0)
        loss = (((m(xt, t) - S.ex("A", t) * xt) / S.ex("c", t)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for lo, hi in core.T_BUCKETS:
            x0 = data[torch.randint(len(data), (20000,))]
            t = torch.randint(lo, hi, (20000,))
            xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * torch.randn_like(x0)
            res[f"{lo}-{hi}"] = float((((m(xt, t) - S.ex("A", t) * xt) / S.ex("c", t)) ** 2).mean())
    out[vname] = res
    print(vname, {k: round(v, 4) for k, v in res.items()}, flush=True)
json.dump(out, open("results/d_rescue_mu/copy_test.json", "w"), indent=1)
