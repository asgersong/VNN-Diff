"""Driver for SIMPLE SHAPES arms. Usage:
python run_shapes.py <pt> <cfg json overrides> <seed> <N> <out json> [arms comma list or 'main'] [batch]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import ug_shapes as G

pt, over, seed, N, out = sys.argv[1], (json.load(open(sys.argv[2])) if sys.argv[2].endswith(".json") else json.loads(sys.argv[2])), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
arms_sel = sys.argv[6] if len(sys.argv) > 6 else "main"
B = int(sys.argv[7]) if len(sys.argv) > 7 else 100
dev = "cuda:0"
model, cfg = G.load(pt, over, dev)
vnn = cfg["model"] == "vnn"
S = G.Sampler(model, dev)
QS = (0.05, 0.1)
RR = int(os.environ.get("UG_R", "3"))  # restart rounds (re-scored between rounds)
TRS = tuple(int(v) for v in os.environ.get("UG_TRS", "800,900").split(","))  # t=500 restarts reproduce the same image
NB = int(np.ceil(N / (1 - max(QS))))
_, train_lab = G.train_stats()
sigs = ["hal"] + (["spread"] if vnn else (["jspread"] if os.environ.get("UG_JSPREAD") else []))
t0 = time.time()
res = {"pt": pt, "cfg": over, "seed": seed, "N": N, "arms": {}}
torch.manual_seed(seed)
g = torch.Generator(device=dev).manual_seed(seed)


def batched(fn, X, *a):
    outs = [fn(X[i:i + B], *a) for i in range(0, len(X), B)]
    return outs


# 1. plain images
xs = []
PLAIN = os.environ.get("UG_PLAIN")  # reuse the saved plain images (uint8) of an earlier run; no filter arms
if PLAIN:
    X = torch.as_tensor(np.load(PLAIN)["X"][:N], dtype=torch.float32)[:, None] / 127.5 - 1
    NB = len(X)
for i in range(0, 0 if PLAIN else NB, B):
    xT = torch.randn(min(B, NB - i), 1, 64, 64, generator=g, device=dev)
    xs.append(S.run(xT, S.steps - 1, g)[0].cpu())
    print(f"  sampled {i + len(xT)}/{NB} [{time.time()-t0:.0f}s]", flush=True)
X = X if PLAIN else torch.cat(xs)
print(f"plain {NB} images {time.time()-t0:.0f}s", flush=True)

# 2. post-hoc maps
sc, maps, nfe_sc = {}, {}, {}
for k in sigs:
    o = [S.score(X[i:i + B].to(dev), g, k) for i in range(0, NB, B)]
    sc[k] = torch.cat([a[0].cpu() for a in o]).numpy()
    maps[k] = torch.cat([a[1].half().cpu() for a in o])
    nfe_sc[k] = o[0][2]
sc["random"] = np.random.default_rng(seed).random(NB)
maps["random"] = maps["hal"]
nfe_sc["random"] = 0.0
print(f"scored {time.time()-t0:.0f}s", flush=True)


def record(arm, Xf, nfe, extra=None):
    u8 = G.to_u8(Xf)
    lab = G.L.label(u8)
    met = G.shape_metrics(u8, lab, train_lab)
    met["nfe"] = float(nfe)
    met.update(extra or {})
    res["arms"][arm] = met
    print(f"{arm:30s} hall {met['hall']:.2f}% blank {met['blank']:.2f} unk {met['unknown']:.2f} countTV {met['count_tv']:.3f} "
          f"comboTV {met['combo_tv']:.3f} H {met['combo_entropy']:.3f} L2 {met['pair_l2']:.4f} nfe {met['nfe']:.0f} "
          f"{extra or ''} [{time.time()-t0:.0f}s]", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    return lab


lab0 = record("plain", X[:N], 250.0)
from scipy.stats import rankdata  # noqa: E402


def auroc(s, y):
    r = rankdata(s)
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


res["auroc"] = {k: auroc(sc[k][:N], lab0["hall"]) for k in sigs}
print("AUROC", res["auroc"], flush=True)
thr = {k: {q: float(np.quantile(sc[k][:N], 1 - q)) for q in QS} for k in sigs}
pix_thr = {k: float(np.quantile(maps[k][:N].float().numpy().ravel()[::7], 0.99)) for k in sigs}
pix_thr["random"] = pix_thr["hal"]
res["thr"], res["pix_thr"] = {k: {str(q): v for q, v in d.items()} for k, d in thr.items()}, pix_thr

for k in ([] if PLAIN else sigs):
    for q in QS:
        ng = int(np.ceil(N / (1 - q)))
        keep = np.argsort(sc[k][:ng], kind="stable")[:N]
        record(f"filter_{k}_q{q}", X[:ng][keep], (250.0 + nfe_sc[k]) * ng / N)


def arms():
    A = []
    for k in sigs + ["random"]:
        for q in QS:
            for tr in TRS:
                A.append((f"restart_{k}_q{q}_tr{tr}", k, q, tr, "restart"))
                A.append((f"mask_{k}_q{q}_tr{tr}", k, q, tr, "mask"))
    return A


sel = None if arms_sel == "main" else set(arms_sel.split(","))
arm_imgs = {}
for arm, k, q, tr, kind in arms():
    if sel is not None and arm not in sel:
        continue
    if k == "random":
        flag = np.random.default_rng(seed + 1).random(N) < q
    else:
        flag = sc[k][:N] > thr[k][q]
    idx = np.nonzero(flag)[0]
    Xn = X[:N].clone()
    i_r = S.idx_of_t(tr)
    gg = torch.Generator(device=dev).manual_seed(seed + 99)
    mask_frac, cur, cur_maps, extra_nfe, rounds = [], idx, None, 0.0, []
    for r in range(RR if k != "random" else 1):
        rounds.append(int(len(cur)))
        if len(cur) == 0:
            break
        for j in range(0, len(cur), B):
            ib = cur[j:j + B]
            x0 = Xn[ib].to(dev)
            if kind == "restart":
                xn, _ = S.run(S.q_at(x0, i_r, gg), i_r, gg)
            else:
                mp = maps[k][ib] if cur_maps is None else cur_maps[j:j + B]
                m = mp.to(dev).float() > pix_thr[k]
                m = F.max_pool2d(m.float(), 5, stride=1, padding=2) > 0  # dilate
                mask_frac.append(m.float().mean((1, 2, 3)).cpu())
                xn, _ = S.run(S.q_at(x0, i_r, gg), i_r, gg, known=x0, keep=~m)
            Xn[ib] = xn.cpu()
        extra_nfe += len(cur) * (i_r + 1)
        if r < RR - 1 and k != "random":  # re-score the resampled images, retry those still above thr
            o = [S.score(Xn[cur[j:j + B]].to(dev), gg, k) for j in range(0, len(cur), B)]
            s_new = torch.cat([a[0].cpu() for a in o]).numpy()
            m_new = torch.cat([a[1].half().cpu() for a in o])
            extra_nfe += len(cur) * nfe_sc[k]
            keep_i = s_new > thr[k][q]
            cur, cur_maps = cur[keep_i], m_new[torch.as_tensor(keep_i)]
    base_sc = nfe_sc[k] if k != "random" else 0.0
    nfe = 250.0 + base_sc + extra_nfe / N
    ex = {"n_flag": int(len(idx)), "n_flag_hall": int(lab0["hall"][idx].sum()), "rounds": rounds}
    if mask_frac:
        ex["mask_frac"] = float(torch.cat(mask_frac).mean())
    labn = record(arm, Xn, nfe, ex)
    arm_imgs[arm] = (idx, G.to_u8(Xn[idx]))
    # how did the flagged images change
    res["arms"][arm]["flag_hall_after"] = int(labn["hall"][idx].sum())
    json.dump(res, open(out, "w"), indent=1)
np.savez_compressed(out.replace(".json", "_plain.npz"), X=G.to_u8(X[:N]), hal=sc["hal"][:N],
                    **{k: sc[k][:N] for k in sigs if k != "hal"})
np.savez_compressed(out.replace(".json", "_arms.npz"), **{f"{a}__idx": v[0] for a, v in arm_imgs.items()},
                    **{f"{a}__img": v[1] for a, v in arm_imgs.items()})
print("done", time.time() - t0, flush=True)
