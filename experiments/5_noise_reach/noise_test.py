"""Do the VNN's blanks come from activation noise (or the learned variance) at sampling time?
For each saved VNN model, sample the same N starting points with the same sampler noise under conditions
  on      bottleneck noise live, learned variance (as in the recursive runs)
  off     bottleneck noise off (mean network), learned variance
  on_fix  noise live, fixed variance beta_tilde
  off_fix noise off, fixed variance
and label the images. Ancestral sampler copied from vnndiff/shapes/diffusion.py (same respacing and update).
Usage: python noise_test.py <shapes_study dir> <out json> <N> <steps> <conds comma> model1.pt [model2.pt ...]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, os, sys, time
import numpy as np, torch
SD = sys.argv[1]; sys.path.insert(0, SD)
import labels, vnn_unet  # noqa
from diffusion import GaussianDiffusion, to_uint8, u3  # noqa


@torch.no_grad()
def sample(model, diff, xT, steps, fixed_var, seed):
    g = torch.Generator(device=xT.device).manual_seed(seed)
    ts, s = diff.respaced(steps); x = xT; n = len(x)
    for i, t in zip(np.arange(steps)[::-1], ts[::-1]):
        tt = torch.full((n,), int(t), device=x.device, dtype=torch.long)
        ii = torch.full((n,), int(i), device=x.device, dtype=torch.long)
        ab = s["alpha_bar"][ii]
        out = model(x, tt)
        x0 = ((x - u3((1 - ab).sqrt()) * out[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
        beta, alpha = s["beta"][ii], s["alpha"][ii]
        mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
        if out.shape[1] > 1 and not fixed_var:
            frac = (out[:, 1:] + 1) / 2
            std = torch.exp(0.5 * (frac * u3(beta.log()) + (1 - frac) * u3(s["beta_tilde"][ii].log())))
        else:
            std = u3(s["beta_tilde"][ii].sqrt())
        x = mu if i == 0 else mu + std * torch.randn(x.shape, generator=g, device=x.device)
    return x


def main():
    out_js, N, steps, conds = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
    dev = "cuda:0"; diff = GaussianDiffusion(1000, dev)
    res = json.load(open(out_js)) if os.path.exists(out_js) else {}
    for mp in sys.argv[6:]:
        name = os.path.basename(mp)[:-3]
        model = vnn_unet.VNNUNet(learned_var=True, noise="middle").to(dev)
        model.load_state_dict(torch.load(mp, map_location=dev)); model.eval()
        for c in conds:
            key = f"{name}|{c}"
            if key in res: continue
            torch.manual_seed(123)
            model.set_live(c.startswith("on"))
            gx = torch.Generator(device=dev).manual_seed(777)
            xs, t0 = [], time.time()
            for b in range(0, N, 250):
                xT = torch.randn(min(250, N - b), 1, 64, 64, generator=gx, device=dev)
                xs.append(to_uint8(sample(model, diff, xT, steps, c.endswith("fix"), 1000 + b)))
            X = np.concatenate(xs); L = labels.label(X)
            n = np.where(L["blank"], 0, L["px"].sum(1))
            res[key] = dict(N=N, steps=steps, blank=float(L["blank"].mean()), hall=float(L["hall"].mean()),
                            mean_n=float(n.mean()), dist=[float((np.minimum(n, 4) == k).mean()) for k in range(5)],
                            pres=(np.where(L["blank"][:, None], 0, L["px"]) > 0).mean(0).tolist(), secs=time.time() - t0)
            np.savez_compressed(out_js.replace(".json", f"_{name}_{c}.npz"), X=X, blank=L["blank"], px=L["px"])
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()}, flush=True)
            json.dump(res, open(out_js, "w"), indent=1)


if __name__ == "__main__":
    main()
