"""Train one SIMPLE SHAPES diffusion model, sample from it, label the samples and score them.
Single-GPU port of the authors' main.py (train_one_epoch, sample_N_images, the end of each
generation): UNet, AdamW lr 1e-4, batch 128, 100 epochs, EMA 0.9995 (saved, not used for
sampling, as in the original), 250 sampling steps, 5500 samples.

cfg keys (defaults in DEFAULTS):
  name, seed, data (npz with X, uint8 n x 64 x 64; default data/train.npz), epochs, batch_size,
  micro_batch (gradient accumulation; same update as batch_size), lr, ema, n_samples,
  sample_batch, steps, window (sampling-trajectory window, a secondary score), posthoc ([lo, hi, n]:
  the authors' post-hoc filter window, the primary score), K (VNN spread passes), traj_K (passes for
  the trajectory spread, default K; 0 skips it and roughly halves VNN sampling), model ("unet" or "vnn"), noise ("all" or "middle":
  which VNN layers carry noise), learned_var
  (variance head trained by the frozen-mean VB term, weight vlb_weight), prior_kl and prior_std
  (the prior on the VNN's noise scales, as in param_study), save_every, attn_prior (run attention without the
  authors' checkpoint, whose no_grad forward leaves the noise scales recorded inside attention out of the prior KL;
  default False, as all runs before 2026-12-03), jitter (post-hoc spread from K fresh forward-noise draws per t,
  the det control "jspread"; use with model "unet" and K > 1).
Scores: hal and spread are post hoc (posthoc.py, as the authors' README flags), hal_traj and
spread_traj come from the sampling trajectory over `window` (our first reading of the paper; it
gives AUROC 0.68 on the deterministic gate run against 0.96 post hoc).
Writes <out>/<name>.pt, <name>_ema.pt, <name>_samples.npz (X uint8, scores, post-hoc maps as float16),
<name>.json (config, loss curve, label summary, detection numbers).

Usage: python train.py '<json cfg>' <out_dir>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("shapes_study")
from vnndiff import metrics as pm  # noqa: E402

import labels  # noqa: E402
import posthoc  # noqa: E402
import unets  # noqa: E402
import vnn_unet  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8, vb_term  # noqa: E402

DEFAULTS = dict(seed=0, data=os.path.join(HERE, "data", "train.npz"), epochs=100, batch_size=128, micro_batch=128,
                lr=1e-4, ema=0.9995, n_samples=5500, sample_batch=200, steps=250, window=[700, 850],
                posthoc=[700, 850, 15], K=0,
                model="unet", noise="all", learned_var=False, vlb_weight=1.0, prior_kl=0.0, prior_std=0.3, save_every=0,
                attn_prior=False, jitter=False)


def make_model(cfg):
    if cfg["model"] == "unet":
        return unets.UNet(image_size=64, in_channels=1, out_channels=2 if cfg["learned_var"] else 1)
    if cfg["model"] == "vnn":
        model = vnn_unet.VNNUNet(learned_var=cfg["learned_var"], noise=cfg["noise"])
        if cfg.get("attn_prior"):
            for m in model.modules():
                if isinstance(m, unets.AttentionBlock):
                    m.forward = m._forward
        return model
    raise ValueError(cfg["model"])


def sample_and_score(model, diff, cfg, device, log=print):
    g = torch.Generator(device=device).manual_seed(cfg["seed"] + 10_000)
    xs, res = [], {}
    n, b = cfg["n_samples"], cfg["sample_batch"]
    for i in range(0, n, b):
        xT = torch.randn(min(b, n - i), 1, 64, 64, generator=g, device=device)
        x, out = diff.sample(model, xT, cfg["steps"], tuple(cfg["window"]), K=cfg.get("traj_K", cfg["K"]))
        xs.append(to_uint8(x))
        for k in ("hal", "spread"):
            if k in out:
                res.setdefault(f"{k}_traj", []).append(out[k].cpu().numpy())
        log(f"  sampled {i + len(x)}/{n}")
    X = np.concatenate(xs)
    res = {k: np.concatenate(v) for k, v in res.items()}
    lo, hi, n_t = cfg["posthoc"]
    res.update(posthoc.score(model, diff, X, lo, hi, n_t, K=cfg["K"], seed=cfg["seed"] + 20_000, device=device,
                              jitter=cfg["jitter"]))
    return X, res


def run(cfg, out_dir, device="cuda:0", log=print):
    cfg = {**DEFAULTS, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    X = np.load(cfg["data"])["X"]
    data = torch.as_tensor(X, dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
    model = make_model(cfg).to(device)
    diff = GaussianDiffusion(1000, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bs, mb = cfg["batch_size"], cfg["micro_batch"]
    record = {"config": cfg, "loss_curve": []}
    beta_kl = cfg["prior_kl"]
    if beta_kl > 0 and cfg["model"] != "vnn":
        raise ValueError("prior_kl needs model='vnn'")
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(data), device=device)
        tot, nb, stats = 0.0, 0, {}
        for i in range(0, len(data), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), mb):
                x0 = data[idx[j:j + mb]]
                t = torch.randint(diff.T, (len(x0),), device=device)
                xt, eps = diff.q_sample(x0, t)
                acts = model.record(True) if beta_kl > 0 else None
                out = model(xt, t)
                loss = ((out[:, :1] - eps) ** 2).mean()
                if cfg["learned_var"]:
                    vb = vb_term(diff, out, x0, xt, t).mean()
                    loss = loss + cfg["vlb_weight"] * vb
                    stats["vb"] = stats.get("vb", 0.0) + vb.item() * len(x0) / len(idx)
                if beta_kl > 0:
                    model.record(False)
                    kl, s_abs = model.prior_kl(acts, cfg["prior_std"])
                    loss = loss + beta_kl * kl
                    stats["prior_kl"] = stats.get("prior_kl", 0.0) + kl.item() * len(x0) / len(idx)
                    stats["trunk_std"] = stats.get("trunk_std", 0.0) + s_abs * len(x0) / len(idx)
                loss = loss * len(x0) / len(idx)
                loss.backward()
                tot += loss.item()
            opt.step()
            nb += 1
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(cfg["ema"]).add_(v, alpha=1 - cfg["ema"])
                    else:
                        ema[k].copy_(v)
        st = {k: v / nb for k, v in stats.items()}
        record["loss_curve"].append({"epoch": ep + 1, "loss": tot / nb, **st, "elapsed_s": time.time() - t0})
        log(f"[{cfg['name']}] epoch {ep + 1}/{cfg['epochs']} loss {tot / nb:.4f} " +
            " ".join(f"{k} {v:.4g}" for k, v in st.items()) + f" ({time.time() - t0:.0f}s)")
        if not np.isfinite(tot):
            raise FloatingPointError("non-finite loss")
        if cfg["save_every"] and (ep + 1) % cfg["save_every"] == 0:
            torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}_e{ep + 1}.pt"))
    torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}.pt"))
    torch.save(ema, os.path.join(out_dir, f"{cfg['name']}_ema.pt"))
    record["train_s"] = time.time() - t0
    record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9 if "cuda" in str(device) else None

    Xs, res = sample_and_score(model, diff, cfg, device, log)
    lab = labels.label(Xs)
    record["labels"] = labels.summary(lab)
    record["n_hall"] = int(lab["hall"].sum())
    record["scores"] = {k: pm.report(res[k], lab["hall"]) for k in ("hal", "spread", "hal_traj", "spread_traj") if k in res}
    record["sample_s"] = time.time() - t0 - record["train_s"]
    np.savez_compressed(os.path.join(out_dir, f"{cfg['name']}_samples.npz"), X=Xs,
                        **{k: v.astype(np.float16 if v.ndim > 1 else np.float32) for k, v in res.items()},
                        **{f"lab_{k}": v for k, v in lab.items()})
    with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    log(f"[{cfg['name']}] hallucinations {100 * lab['hall'].mean():.2f}% "
        f"(paper-code ratio {100 * lab['paper_code_hall'].mean():.2f}%) | " +
        " ".join(f"{k}: AUROC {v['auroc']:.3f} keep95 {v.get('keep95', {}).get('removed', float('nan')):.0f}/"
                 f"{v.get('keep95', {}).get('kept', float('nan')):.0f}" for k, v in record["scores"].items()))
    return record


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])
