"""Post-hoc Hal(x) for SIMPLE SHAPES, as the authors' filter_by_variance_x0 (filter.py) run with the
README flags --start_timestep 700 --end_timestep 850 --num_timesteps 15: forward-noise the final
image to t = 700, 710, ..., 840 (fresh noise per t), predict the clamped x0, take the per-pixel
population variance over the 15 steps and average over pixels.
With K > 1 and a stochastic model, also the VNN spread: per-pixel std of x0 across K passes at the
same x_t, averaged over the steps.
With jitter=True (det control, "jspread", as overnight/unc_guided): the K passes each take a fresh forward-noise
draw at the same t, so a deterministic model gets a spread at the same cost. These draws use their own generator,
so hal is unchanged by it."""
import numpy as np
import torch

from diffusion import u3


@torch.no_grad()
def score(model, diff, X, lo=700, hi=850, n_t=15, K=0, batch=100, seed=0, device="cuda:0", jitter=False):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    gj = torch.Generator(device=device).manual_seed(seed + 1)
    ts = np.arange(lo, hi, (hi - lo) // n_t)
    hal, spread, hal_map, spread_map = [], [], [], []
    for i in range(0, len(X), batch):
        x0 = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
        preds, sp = [], torch.zeros_like(x0)
        for t in ts:
            tt = torch.full((len(x0),), int(t), device=device, dtype=torch.long)
            ab = diff.s["alpha_bar"][tt]
            xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g, device=device)
            f = lambda: ((xt - u3((1 - ab).sqrt()) * model(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
            preds.append(f())
            if K > 1 and jitter:
                noisy = lambda: u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=gj, device=device)
                x0k = lambda xj: ((xj - u3((1 - ab).sqrt()) * model(xj, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
                sp += torch.stack([x0k(noisy()) for _ in range(K)]).std(0)
            elif K > 1:
                sp += torch.stack([f() for _ in range(K)]).std(0)
        v = torch.stack(preds).var(0, unbiased=False)
        hal.append(v.flatten(1).mean(1).cpu().numpy()); hal_map.append(v.half().cpu().numpy())
        if K > 1:
            sp /= len(ts)
            spread.append(sp.flatten(1).mean(1).cpu().numpy()); spread_map.append(sp.half().cpu().numpy())
    out = {"hal": np.concatenate(hal), "hal_map": np.concatenate(hal_map)}
    if K > 1:
        out.update(spread=np.concatenate(spread), spread_map=np.concatenate(spread_map))
    return out
