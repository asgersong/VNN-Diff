"""Gate before any experiment: (1) parameterizations are consistent, (2) the sampler
is correct (oracle in every parameterization samples identically and near-perfectly),
(3) training reproduces the original baseline on gaussian8."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys, time, torch, numpy as np
from core import *

dev = "cuda:0"
S = Schedule()
real, modes, s = gaussian8(10000, seed=1234)
sigma = empirical_sigma(real, modes)
orc = Oracle(modes, s, S, dev)

# (1) consistency: every parameterization maps the oracle back to the same mean / eps
torch.manual_seed(0)
xt = torch.randn(4096, 2, device=dev) * 1.3
t = torch.randint(S.T, (4096,), device=dev)
mu = orc.mean(xt, t)
worst = 0.0
for p in PARAMS:
    mu_p = to_mean(p, orc.output(p, xt, t), xt, t, S)
    worst = max(worst, ((mu_p - mu).abs().max() / mu.abs().max()).item())
eps_o = orc.output("eps", xt, t)
eps_back = mean_to_eps(mu, xt, t, S)
print(f"(1) param round-trip max rel err {worst:.2e}; eps round-trip {((eps_o-eps_back).abs().max()).item():.2e}")
assert worst < 1e-4

# (2) oracle sampling: identical trajectories across parameterizations, near-perfect quality
outs = {}
for p in PARAMS:
    x = sample(lambda x, t, p=p: orc.output(p, x, t), p, S, 10000, dev, seed=0).cpu().numpy()
    outs[p] = x
    m = sample_metrics(x, modes, sigma, real=real)
    print(f"(2) oracle[{p:6s}] modes {m['modes_covered']}/8 in6 {100*m['in6']:.2f}% meanD {m['mean_dist']:.4f} kld {m['kld']:.4f}")
diff = max(np.abs(outs[p] - outs["eps"]).max() for p in PARAMS)
print(f"    max |sample - eps-oracle sample| across params: {diff:.2e}")

# (3) training reproduces the original baseline (expect ~78% in6, 8/8 modes at e300)
t0 = time.time()
rec = run(dict(name="validate_eps_e300", param="eps", loss="native", seed=1234, evals=[300]),
          "results/_validate", device=dev, log=lambda *a: None)
m = rec["evals"][-1]["metrics"]
print(f"(3) trained eps e300: modes {m['modes_covered']}/8 in6 {100*m['in6']:.1f}% meanD {m['mean_dist']:.4f} "
      f"kld {m['kld']:.3f}  [{time.time()-t0:.0f}s]   (original baseline: 8/8, 78.5%, meanD 0.0629)")
