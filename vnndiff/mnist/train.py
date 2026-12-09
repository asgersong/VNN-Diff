"""Train one MNIST generation, sample from it, score and evaluate the samples.
Single-GPU port of one generation of the authors' train_mnist (train_mnist_ddpm_ddp.py), with the
README flags: ContextUnet (n_feat 256), Adam lr 1e-4 decayed linearly per epoch, batch 512,
50 epochs, T = 500, then 60,000 + 20,000 samples with labels cycling through the digits, w = 0.

cfg keys (defaults in DEFAULTS):
  name, seed, data (npz with X uint8 n x 28 x 28 and Y; default data/train.npz), epochs,
  batch_size, micro_batch (gradient accumulation), lr, n_feat, n_samples, sample_batch,
  posthoc ([lo, hi, n], the README filter window), posthoc_paper (the paper text's window),
  K (VNN spread passes), model ("unet" or "vnn"), prior_kl and prior_std (prior on the VNN's
  noise scales), maps (keep per-pixel maps for the first n_maps samples), jitter (det control "jspread": the
  post-hoc spread from K fresh forward-noise draws per t; use with model "unet" and K > 1).
Scores: hal (README window), hal_paper (paper window), spread and spread_paper (VNN only).
Writes <out>/<name>.pt, <name>_samples.npz (X, Y, scores, maps) and <name>.json (config, loss
curve, metrics of all samples). Resumable: an existing .pt skips training and an existing
_samples.npz skips sampling.

Usage: python train.py '<json cfg>' <out_dir>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys
import time

import numpy as np
import torch

import metrics
import vnn_unet
from ddpm import DDPM, to_uint8
from unet import ContextUnet

HERE = layout.workdir("mnist_study")
DEFAULTS = dict(seed=0, data=os.path.join(HERE, "data", "train.npz"), epochs=50, batch_size=512, micro_batch=512,
                lr=1e-4, n_feat=256, n_samples=80000, sample_batch=1000, posthoc=[200, 250, 10],
                posthoc_paper=[100, 150, 10], K=0, model="unet", prior_kl=0.0, prior_std=0.3, n_maps=2000,
                jitter=False)


def make_model(cfg):
    if cfg["model"] == "unet":
        return ContextUnet(in_channels=1, n_feat=cfg["n_feat"], n_classes=10)
    if cfg["model"] == "vnn":
        return vnn_unet.VNNContextUnet(n_feat=cfg["n_feat"], noise=cfg.get("noise", "all"))
    raise ValueError(cfg["model"])


def real_train():
    return np.load(os.path.join(HERE, "data", "train.npz"))["X"]


def sample_and_score(model, ddpm, cfg, device, log=print):
    g = torch.Generator(device=device).manual_seed(cfg["seed"] + 10_000)
    n, b = cfg["n_samples"], cfg["sample_batch"]
    xs, ys = [], []
    for i in range(0, n, b):
        c = torch.arange(10, device=device).repeat(b // 10)[:min(b, n - i)]
        xs.append(to_uint8(ddpm.sample(model, c, generator=g)))
        ys.append(c.cpu().numpy())
        log(f"  sampled {i + len(c)}/{n}")
    X, Y = np.concatenate(xs), np.concatenate(ys)
    res = {}
    for key, win in (("", cfg["posthoc"]), ("_paper", cfg["posthoc_paper"])):
        r = ddpm.posthoc(model, X, Y, *win, K=cfg["K"], seed=cfg["seed"] + 20_000, maps=False,
                          jitter=cfg["jitter"])
        res.update({f"{k}{key}": v for k, v in r.items()})
    m = cfg["n_maps"]
    if m:
        r = ddpm.posthoc(model, X[:m], Y[:m], *cfg["posthoc"], K=cfg["K"], seed=cfg["seed"] + 20_000, maps=True,
                          jitter=cfg["jitter"])
        res.update({k: v for k, v in r.items() if k.endswith("_map")})
    return X, Y, res


def run(cfg, out_dir, device="cuda:0", log=print):
    cfg = {**DEFAULTS, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    D = np.load(cfg["data"])
    data = torch.as_tensor(D["X"], dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
    labels = torch.as_tensor(D["Y"], dtype=torch.long, device=device)
    model = make_model(cfg).to(device)
    ddpm = DDPM(device=device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    bs, mb, beta_kl = cfg["batch_size"], cfg["micro_batch"], cfg["prior_kl"]
    if beta_kl > 0 and cfg["model"] != "vnn":
        raise ValueError("prior_kl needs model='vnn'")
    record = {"config": cfg, "loss_curve": []}
    t0 = time.time()
    pt = os.path.join(out_dir, f"{cfg['name']}.pt")
    if os.path.exists(pt):  # trained before (e.g. a crash after training): reuse the weights, the loss curve is in the log
        model.load_state_dict(torch.load(pt, map_location=device))
        record.update(resumed_from_pt=True, train_s=0.0)
    else:
        for ep in range(cfg["epochs"]):
            opt.param_groups[0]["lr"] = cfg["lr"] * (1 - ep / cfg["epochs"])
            model.train()
            perm = torch.randperm(len(data), device=device)
            tot, nb, stats = 0.0, 0, {}
            for i in range(0, len(data), bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                for j in range(0, len(idx), mb):
                    sub = idx[j:j + mb]
                    acts = model.record(True) if beta_kl > 0 else None
                    loss = ddpm.loss(model, data[sub], labels[sub])
                    if beta_kl > 0:
                        model.record(False)
                        kl, s_abs = model.prior_kl(acts, cfg["prior_std"])
                        loss = loss + beta_kl * kl
                        stats["prior_kl"] = stats.get("prior_kl", 0.0) + kl.item() * len(sub) / len(idx)
                        stats["trunk_std"] = stats.get("trunk_std", 0.0) + s_abs * len(sub) / len(idx)
                    loss = loss * len(sub) / len(idx)
                    loss.backward()
                    tot += loss.item()
                opt.step()
                nb += 1
            st = {k: v / nb for k, v in stats.items()}
            record["loss_curve"].append({"epoch": ep + 1, "loss": tot / nb, **st, "elapsed_s": time.time() - t0})
            log(f"[{cfg['name']}] epoch {ep + 1}/{cfg['epochs']} loss {tot / nb:.4f} " +
                " ".join(f"{k} {v:.4g}" for k, v in st.items()) + f" ({time.time() - t0:.0f}s)")
            if not np.isfinite(tot):
                raise FloatingPointError("non-finite loss")
        torch.save(model.state_dict(), pt)
        record["train_s"] = time.time() - t0
        record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9 if "cuda" in str(device) else None
    npz = os.path.join(out_dir, f"{cfg['name']}_samples.npz")
    if os.path.exists(npz):
        S = np.load(npz)
        X, Y, res = S["X"], S["Y"], {k: S[k].astype(np.float32) for k in S.files if k not in ("X", "Y")}
    else:
        X, Y, res = sample_and_score(model, ddpm, cfg, device, log)
        np.savez_compressed(npz, X=X, Y=Y, **{k: v.astype(np.float16 if v.ndim > 1 else np.float32) for k, v in res.items()})
    record["sample_s"] = time.time() - t0 - record["train_s"]
    record["metrics"] = metrics.evaluate(X, Y, real_train(), device)
    with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    log(f"[{cfg['name']}] all {len(X)}: " + " ".join(f"{k} {v:.4g}" for k, v in record["metrics"].items()))
    return record


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])
