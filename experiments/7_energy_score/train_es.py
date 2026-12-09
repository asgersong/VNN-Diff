"""SIMPLE SHAPES VNN trained with the energy score over K forward passes.

The one-pass training in vnndiff/shapes/train.py averages the MSE over the VNN noise, which rewards zero sensitivity to
the noise, and the K-pass Gaussian NLL in ktrain/train_k.py reached only the noise scales. The energy score
(Gneiting & Raftery 2007) is a strictly proper scoring rule for the whole predictive distribution of eps:
  ES = mean_k ||e_k - eps|| - 1/2 mean_{k != l} ||e_k - e_l||
where e_1..e_K are the K passes' eps predictions for one noisy image, and norms are over pixels (divided by sqrt(D)
so ES is on the scale of an rms error). Its expected value is minimised only when the passes are draws from the
true conditional distribution of eps, so it rewards spread where the target is uncertain and its gradient reaches
every weight (mean and noise scales together, nothing detached). The second term needs K >= 2.

loss = ES + mse_weight * ||mean_k e_k - eps||^2 + vlb_weight * vb(K-mean) + prior_kl * KL, as train_k.py otherwise.
K passes share one encoder pass for noise "middle"/"dec" (ktrain.forward_k). Sampling and scoring are
train.sample_and_score (VNN spread over cfg["K"] passes post hoc, plus Hal(x)).

cfg: train.py's keys plus train_K, mse_weight, es_eps, init. Usage: python train_es.py '<json cfg>' <out_dir>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes", "experiments/3_image_vnn_detection/kpass_training")
import json
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/energy")
import train  # noqa: E402
import train_k as tk  # noqa: E402  (also patches unets.AttentionBlock to run without checkpointing)
import labels  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion, vb_term  # noqa: E402

DEFAULTS = {**train.DEFAULTS, "model": "vnn", "noise": "dec", "train_K": 4, "mse_weight": 0.0, "es_eps": 1e-8,
            "init": None}


def energy_score(e, eps, tiny):
    """e: [K, N, D] pass predictions, eps: [N, D] target. Returns (ES per image [N], term1 [N], term2 [N])."""
    K, D = e.shape[0], e.shape[-1]
    t1 = (((e - eps[None]) ** 2).sum(-1) + tiny).sqrt().mean(0) / D ** 0.5
    pair = (((e[:, None] - e[None]) ** 2).sum(-1) + tiny).sqrt() / D ** 0.5          # [K, K, N], zero diagonal
    t2 = pair.sum((0, 1)) / (K * (K - 1))
    return t1 - 0.5 * t2, t1, t2


def run(cfg, out_dir, device="cuda:0", log=print):
    cfg = {**DEFAULTS, **cfg}
    if cfg["model"] != "vnn" or cfg["train_K"] < 2:
        raise ValueError("train_es needs a VNN and train_K >= 2")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    data = torch.as_tensor(np.load(cfg["data"])["X"], dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
    model = tk.share_dropout(train.make_model(cfg)).to(device)
    model.noise = cfg["noise"]
    if cfg["init"]:
        model.load_state_dict(torch.load(cfg["init"], map_location=device))
    diff = GaussianDiffusion(1000, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bs, mb, K, beta_kl = cfg["batch_size"], cfg["micro_batch"], cfg["train_K"], cfg["prior_kl"]
    record = {"config": cfg, "loss_curve": []}
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(data), device=device)
        tot, nb, stats = 0.0, 0, {}
        add = lambda k, v, w: stats.__setitem__(k, stats.get(k, 0.0) + v * w)
        for i in range(0, len(data), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), mb):
                x0 = data[idx[j:j + mb]]
                w = len(x0) / len(idx)
                t = torch.randint(diff.T, (len(x0),), device=device)
                xt, eps = diff.q_sample(x0, t)
                acts = model.record(True) if beta_kl > 0 else None
                outs = tk.forward_k(model, xt, t, K)                       # [K, N, C, H, W]
                e = outs[:, :, :1].flatten(2)
                es, t1, t2 = energy_score(e, eps.flatten(1), cfg["es_eps"])
                es = es.mean()
                mse = ((e.mean(0) - eps.flatten(1)) ** 2).mean()
                loss = es + cfg["mse_weight"] * mse
                add("es", es.item(), w); add("es_err", t1.mean().item(), w); add("es_spread", t2.mean().item(), w)
                add("mse", mse.item(), w); add("spread", e.var(0).mean().item(), w)
                if cfg["learned_var"]:
                    vb = vb_term(diff, outs.mean(0), x0, xt, t).mean()
                    loss = loss + cfg["vlb_weight"] * vb
                    add("vb", vb.item(), w)
                if beta_kl > 0:
                    model.record(False)
                    kl, s_abs = model.prior_kl(acts, cfg["prior_std"])
                    loss = loss + beta_kl * kl
                    add("prior_kl", kl.item(), w); add("trunk_std", s_abs, w)
                (loss * w).backward()
                tot += loss.item() * w
            opt.step()
            nb += 1
            with torch.no_grad():
                for k, val in model.state_dict().items():
                    if val.dtype.is_floating_point:
                        ema[k].mul_(cfg["ema"]).add_(val, alpha=1 - cfg["ema"])
                    else:
                        ema[k].copy_(val)
        st = {k: val / nb for k, val in stats.items()}
        record["loss_curve"].append({"epoch": ep + 1, "loss": tot / nb, **st, "elapsed_s": time.time() - t0})
        log(f"[{cfg['name']}] epoch {ep + 1}/{cfg['epochs']} loss {tot / nb:.4f} " +
            " ".join(f"{k} {val:.4g}" for k, val in st.items()) + f" ({time.time() - t0:.0f}s)")
        if not np.isfinite(tot):
            raise FloatingPointError("non-finite loss")
        if cfg["save_every"] and (ep + 1) % cfg["save_every"] == 0:
            torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}_e{ep + 1}.pt"))
    torch.save(model.state_dict(), os.path.join(out_dir, f"{cfg['name']}.pt"))
    torch.save(ema, os.path.join(out_dir, f"{cfg['name']}_ema.pt"))
    record["train_s"] = time.time() - t0
    record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    record["eval_spread"] = tk.eval_spread(model, diff, cfg["K"], device)
    log(f"[{cfg['name']}] eval-mode spread / mse by t: " +
        " ".join(f"{k}: {v['spread']:.2e}/{v['mse']:.2e}" for k, v in record["eval_spread"].items()))

    Xs, res = train.sample_and_score(model, diff, cfg, device, log)
    lab = labels.label(Xs)
    record["labels"] = labels.summary(lab)
    record["n_hall"] = int(lab["hall"].sum())
    record["scores"] = {k: pm.report(res[k], lab["hall"]) for k in ("hal", "spread", "hal_traj", "spread_traj") if k in res}
    record["sample_s"] = time.time() - t0 - record["train_s"]
    np.savez_compressed(os.path.join(out_dir, f"{cfg['name']}_samples.npz"), X=Xs,
                        **{k: val.astype(np.float16 if val.ndim > 1 else np.float32) for k, val in res.items()},
                        **{f"lab_{k}": val for k, val in lab.items()})
    with open(os.path.join(out_dir, f"{cfg['name']}.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    log(f"[{cfg['name']}] hallucinations {100 * lab['hall'].mean():.2f}% blank {100 * lab['blank'].mean():.2f}% | " +
        " ".join(f"{k}: AUROC {val['auroc']:.3f}" for k, val in record["scores"].items()))
    return record


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])
