"""Per-layer output-distribution uncertainty of the SIMPLE SHAPES VNN UNet (vnndiff/shapes/vnn_unet.py).

Every Noisy layer computes a = m(h) + s(h) xi. Hooks on .means, .stds and the Noisy module record, per call,
  an_s   analytic std |s(h)|, averaged over channels (a spatial map for conv layers)
  an_r   relative analytic std, channel-mean |s| / channel-mean |m| at each position
  emp    empirical std of a across K extra passes at the same input, averaged over channels
and at the output the per-pixel std of the clamped x0 across the K passes (x0_sp).
Linear layers (time-embedding projections) give one value per sample (a 1x1 map).

Two modes.
  traj     reverse sampling with the 250-step respaced sampler of vnndiff/shapes/diffusion.py. Per-layer scalars
           are kept at every step, maps are averaged within original-t windows (WINDOWS).
  posthoc  the authors' post-hoc recipe (vnndiff/shapes/posthoc.py): forward-noise a final image to
           t = 700, 710, ..., 840 with fresh noise per t, D independent draws. Per-layer scalars and maps are
           averaged over the 15 t and the D draws. Hal is the per-draw Hal averaged over draws (Stage A).
Maps are kept per layer at native resolution when the model has at most MAX_LAYER_MAPS noisy layers, else per
block (all layers of input_blocks.i, middle_block or output_blocks.i resized to the block's largest map).

Usage:
  python shapes_layers.py traj    <model.pt> <out.npz> [n] [K] [batch] [seed]
  python shapes_layers.py posthoc <model.pt> <samples.npz> <out.npz> [n_normal] [K] [D] [batch]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = layout.workdir("overnight/layer_unc")
import labels  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
import vnn_unet  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8, u3  # noqa: E402

WINDOWS = [(0, 100), (100, 300), (300, 500), (500, 700), (700, 851), (851, 1000)]
MAX_LAYER_MAPS = 16


def load_model(pt, device):
    sd = torch.load(pt, map_location=device)
    lv = sd["net.out.2.weight"].shape[0] == 2
    noise = "all" if any(k.startswith("net.input_blocks") and ".stds." in k for k in sd) else "middle"
    model = vnn_unet.VNNUNet(learned_var=lv, noise=noise).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, lv, noise


def to_map(z):
    """Channel mean -> (B, H, W). Conv1d outputs (B, C, L) are square attention maps, Linear gives (B, 1, 1)."""
    if z.dim() == 4:
        return z.mean(1)
    if z.dim() == 3:
        b, c, L = z.shape
        r = int(round(L ** 0.5))
        return z.mean(1).reshape(b, r, r)
    return z.mean(1).reshape(-1, 1, 1)


class Recorder:
    def __init__(self, model):
        self.layers = [(n, m) for n, m in model.named_modules() if isinstance(m, vnn_unet.Noisy)]
        self.names = [n.replace("net.", "") for n, _ in self.layers]
        self.idx = {m: i for i, (_, m) in enumerate(self.layers)}
        self.calls, self._last, self.keep_a = {}, {}, False
        for _, mod in self.layers:
            mod.means.register_forward_hook(lambda md, i, o, mod=mod: self._last.__setitem__((mod, "m"), o))
            mod.stds.register_forward_hook(lambda md, i, o, mod=mod: self._last.__setitem__((mod, "s"), o))
            mod.register_forward_hook(self._hook)
        self.blocks = [n.split(".")[0] + ("." + n.split(".")[1] if n.split(".")[0] in ("input_blocks", "output_blocks") else "")
                       for n in self.names]
        self.block_names = list(dict.fromkeys(self.blocks))
        self.per_layer_maps = len(self.layers) <= MAX_LAYER_MAPS

    def _hook(self, mod, inp, out):
        i = self.idx[mod]
        m, s = self._last.pop((mod, "m")), self._last.pop((mod, "s"))
        if self.keep_a:
            self.calls[i] = out
        else:
            self.calls[i] = (to_map(s.abs()), to_map(m.abs()))

    def map_keys(self):
        return self.names if self.per_layer_maps else self.block_names


def group_maps(rec, maps):
    """maps: list over layers of (B, h, w). Returns list over map keys of (B, H, W)."""
    if rec.per_layer_maps:
        return maps
    out = []
    for b in rec.block_names:
        ms = [mp for mp, bb in zip(maps, rec.blocks) if bb == b]
        H = max(mp.shape[-1] for mp in ms)
        out.append(torch.stack([F.interpolate(mp[:, None], size=(H, H), mode="nearest")[:, 0] if mp.shape[-1] != H
                                else mp for mp in ms]).mean(0))
    return out


@torch.no_grad()
def layer_pass(model, rec, x, t, K, x0_fn):
    """One driving pass plus K extra passes at (x, t). Returns the driving output, per-layer analytic maps,
    per-layer empirical maps (None if K < 2) and the x0 std map."""
    rec.calls, rec.keep_a = {}, False
    out = model(x, t)
    an = [rec.calls[i] for i in range(len(rec.layers))]
    an_s = [a for a, _ in an]
    an_r = [a / (m + 1e-6) for a, m in an]
    emp, x0_sp = None, None
    if K > 1:
        s1, s2, xs = None, None, []
        rec.keep_a = True
        for _ in range(K):
            rec.calls = {}
            o = model(x, t)
            a = [rec.calls[i] for i in range(len(rec.layers))]
            if s1 is None:
                s1 = [z.clone() for z in a]
                s2 = [z * z for z in a]
            else:
                for j, z in enumerate(a):
                    s1[j] += z
                    s2[j] += z * z
            xs.append(x0_fn(o))
        rec.keep_a = False
        emp = [to_map(((q - p * p / K).clamp_min(0) / (K - 1)).sqrt()) for p, q in zip(s1, s2)]
        # NOTE: the runs of 13 Nov used a sum / sum-of-squares formula here, which cancels catastrophically when the
        # x0 std (~1e-6 for the bottleneck VNNs) is far below |x0| (~1); their x0_sp outputs are invalid for those models.
        x0_sp = torch.stack(xs).std(0)[:, 0]
        del s1, s2
    return out, an_s, an_r, emp, x0_sp


def scal(maps):
    return torch.stack([m.flatten(1).mean(1) for m in maps], 1)  # B, L


@torch.no_grad()
def traj_batch(model, rec, diff, xT, K, steps=250):
    ts, s = diff.respaced(steps)
    x, n = xT, len(xT)
    sc = []  # per step (B, L, 3) and x0_sp scalar
    wmaps = [None] * len(WINDOWS)
    wcnt = [0] * len(WINDOWS)
    hal_cnt, hal_mean, hal_m2 = 0, torch.zeros_like(x), torch.zeros_like(x)
    for i, t in zip(np.arange(steps)[::-1], ts[::-1]):
        tt = torch.full((n,), int(t), device=x.device, dtype=torch.long)
        ii = torch.full((n,), int(i), device=x.device, dtype=torch.long)
        ab = s["alpha_bar"][ii]
        x0_fn = lambda o: ((x - u3((1 - ab).sqrt()) * o[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
        out, an_s, an_r, emp, x0_sp = layer_pass(model, rec, x, tt, K, x0_fn)
        sc.append(torch.cat([torch.stack([scal(an_s), scal(an_r), scal(emp)], -1).flatten(1),
                             x0_sp.flatten(1).mean(1, keepdim=True)], 1).half().cpu())
        w = [k for k, (lo, hi) in enumerate(WINDOWS) if lo <= t < hi][0]
        g = [group_maps(rec, an_s), group_maps(rec, an_r), group_maps(rec, emp)]
        if wmaps[w] is None:
            wmaps[w] = [[z.clone() for z in gg] for gg in g] + [x0_sp.clone()]
        else:
            for f in range(3):
                for j, z in enumerate(g[f]):
                    wmaps[w][f][j] += z
            wmaps[w][3] += x0_sp
        wcnt[w] += 1
        x0 = x0_fn(out)
        if 700 <= t <= 850:
            hal_cnt += 1
            d = x0 - hal_mean
            hal_mean += d / hal_cnt
            hal_m2 += d * (x0 - hal_mean)
        beta, alpha = s["beta"][ii], s["alpha"][ii]
        mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
        if out.shape[1] > 1:
            frac = (out[:, 1:] + 1) / 2
            std = torch.exp(0.5 * (frac * u3(beta.log()) + (1 - frac) * u3(s["beta_tilde"][ii].log())))
        else:
            std = u3(s["beta_tilde"][ii].sqrt())
        x = mu if i == 0 else mu + std * torch.randn_like(x)
    for w in range(len(WINDOWS)):
        for f in range(3):
            wmaps[w][f] = [(z / wcnt[w]).half().cpu() for z in wmaps[w][f]]
        wmaps[w][3] = (wmaps[w][3] / wcnt[w]).half().cpu()
    hal = (hal_m2 / hal_cnt).flatten(1).mean(1).cpu().numpy()
    return x, torch.stack(sc, 1).numpy(), wmaps, hal, ts[::-1].copy()


@torch.no_grad()
def posthoc_batch(model, rec, diff, X, K, D, gen, lo=700, hi=850, n_t=15):
    x0 = torch.as_tensor(X, dtype=torch.float32, device=diff.device)[:, None] / 255.0 * 2 - 1
    n = len(x0)
    ts = np.arange(lo, hi, (hi - lo) // n_t)
    acc_sc, acc_maps, acc_x0sp, hal = 0, None, 0, 0
    for d in range(D):
        preds = []
        for t in ts:
            tt = torch.full((n,), int(t), device=x0.device, dtype=torch.long)
            ab = diff.s["alpha_bar"][tt]
            xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=gen, device=x0.device)
            x0_fn = lambda o: ((xt - u3((1 - ab).sqrt()) * o[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
            out, an_s, an_r, emp, x0_sp = layer_pass(model, rec, xt, tt, K, x0_fn)
            preds.append(x0_fn(out))
            acc_sc = acc_sc + torch.stack([scal(an_s), scal(an_r), scal(emp)], -1)
            g = [group_maps(rec, an_s), group_maps(rec, an_r), group_maps(rec, emp)]
            if acc_maps is None:
                acc_maps = [[z.clone() for z in gg] for gg in g]
            else:
                for f in range(3):
                    for j, z in enumerate(g[f]):
                        acc_maps[f][j] += z
            acc_x0sp = acc_x0sp + x0_sp
        hal = hal + torch.stack(preds).var(0, unbiased=False).flatten(1).mean(1)
    m = D * len(ts)
    maps = [[(z / m).half().cpu() for z in acc_maps[f]] for f in range(3)]
    return (acc_sc / m).cpu().numpy(), maps, (acc_x0sp / m).half().cpu(), (hal / D).cpu().numpy()


def stack_maps(chunks):
    """chunks: list over batches of [feat][key] tensors -> dict 'feat|key' -> array (N, h, w)."""
    out = {}
    for f, fn in enumerate(("an_s", "an_r", "emp")):
        for j in range(len(chunks[0][f])):
            out[(fn, j)] = np.concatenate([c[f][j].numpy() for c in chunks])
    return out


def main():
    mode = sys.argv[1]
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.33")))
    diff = GaussianDiffusion(1000, device)
    if mode == "traj":
        pt, out_path = sys.argv[2:4]
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 400
        K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        batch = int(sys.argv[6]) if len(sys.argv) > 6 else 50
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 777
        model, lv, noise = load_model(pt, device)
        rec = Recorder(model)
        torch.manual_seed(seed)
        g = torch.Generator(device=device).manual_seed(seed)
        Xs, SC, WM, HAL = [], [], [], []
        for i in range(0, n, batch):
            xT = torch.randn(min(batch, n - i), 1, 64, 64, generator=g, device=device)
            x, sc, wmaps, hal, ts = traj_batch(model, rec, diff, xT, K)
            Xs.append(to_uint8(x)), SC.append(sc), WM.append(wmaps), HAL.append(hal)
            print(f"traj {i + len(x)}/{n}", flush=True)
        X = np.concatenate(Xs)
        lab = labels.label(X)
        res = dict(X=X, sc=np.concatenate(SC), hal_traj=np.concatenate(HAL), ts=ts, names=np.array(rec.names),
                   map_keys=np.array(rec.map_keys()), windows=np.array(WINDOWS), lv=lv, noise=noise,
                   **{f"lab_{k}": v for k, v in lab.items()})
        for w in range(len(WINDOWS)):
            for (fn, j), arr in stack_maps([wm[w] for wm in WM]).items():
                res[f"map_w{w}_{fn}_{j}"] = arr
            res[f"map_w{w}_x0sp"] = np.concatenate([wm[w][3].numpy() for wm in WM])
        np.savez_compressed(out_path, **res)
        print(f"hall {lab['hall'].sum()}/{len(X)}; AUROC hal_traj {pm.auroc(res['hal_traj'], lab['hall']):.3f}")
    elif mode == "posthoc":
        pt, smp, out_path = sys.argv[2:5]
        n_normal = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
        K = int(sys.argv[6]) if len(sys.argv) > 6 else 4
        D = int(sys.argv[7]) if len(sys.argv) > 7 else 4
        batch = int(sys.argv[8]) if len(sys.argv) > 8 else 50
        model, lv, noise = load_model(pt, device)
        rec = Recorder(model)
        S = np.load(smp)
        X = S["X"]
        lab = labels.label(X)
        rng = np.random.default_rng(0)
        idx = np.sort(np.concatenate([np.where(lab["hall"])[0][:int(os.environ.get("MAX_HALL", "1500"))],
                                      rng.permutation(np.where(~lab["hall"])[0])[:n_normal]]))
        X = X[idx]
        lab = labels.label(X)
        torch.manual_seed(1)
        gen = torch.Generator(device=device).manual_seed(20_000)
        SC, MP, XS, HAL = [], [], [], []
        for i in range(0, len(X), batch):
            sc, maps, x0sp, hal = posthoc_batch(model, rec, diff, X[i:i + batch], K, D, gen)
            SC.append(sc), MP.append(maps), XS.append(x0sp.numpy()), HAL.append(hal)
            print(f"posthoc {i + len(sc)}/{len(X)}", flush=True)
        res = dict(X=X, idx=idx, sc=np.concatenate(SC), x0sp_map=np.concatenate(XS), hal=np.concatenate(HAL),
                   names=np.array(rec.names), map_keys=np.array(rec.map_keys()), lv=lv, noise=noise, K=K, D=D,
                   **{f"lab_{k}": v for k, v in lab.items()})
        for (fn, j), arr in stack_maps(MP).items():
            res[f"map_{fn}_{j}"] = arr
        np.savez_compressed(out_path, **res)
        h = lab["hall"]
        print(f"hall {h.sum()}/{len(X)}; AUROC hal {pm.auroc(res['hal'], h):.3f} "
              f"x0sp {pm.auroc(res['x0sp_map'].reshape(len(X), -1).astype(np.float32).mean(1), h):.3f}")
        for L, nm in enumerate(rec.names[:40]):
            print(f"  {nm:40s} " + " ".join(f"{fn} {pm.auroc(res['sc'][:, L, f], h):.3f}"
                                            for f, fn in enumerate(('an_s', 'an_r', 'emp'))))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
