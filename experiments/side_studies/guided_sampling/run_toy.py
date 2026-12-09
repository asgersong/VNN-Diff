"""Driver: all arms for one toy model and one sampling seed.

Usage: python run_toy.py <model name> <seed> <N> <arm-set> <out json> [K]
arm-set: 'tune' (guidance / step sweeps), 'main' (the full table), or a comma list of arm names.
Thresholds are label-free: thr = (1-q) quantile of the score in this model's own plain run,
thr_c[t] = per-step qc quantile of the per-coordinate signal in a plain calibration tail on the
first 20k samples (different tail noise seed).
"""
import json
import sys
import time

import numpy as np
import torch

import ug_toy as U
from vnndiff import metrics as pm

name, seed, N, arms_sel, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
K = int(sys.argv[6]) if len(sys.argv) > 6 else 8
dev = "cuda:0"
toy = U.Toy(name, dev)
W = 15 if toy.dim == 1 else 8
TC = 100
QS = (0.01, 0.02, 0.05)
NB = int(np.ceil(N / (1 - max(QS)))) + 1
t0 = time.time()
xh, nfe_h = U.head(toy, NB, seed, TC)
print(f"head {time.time()-t0:.0f}s", flush=True)
base = dict(W=W, K=K, jspread=not toy.vnn)
sigs = ["spread", "hal"]  # det 'spread' is the jittered-input spread
res = {"model": name, "seed": seed, "N": N, "K": K, "W": W, "TC": TC, "arms": {}}


def record(arm, x, sc, nfe, info, n_gen=None):
    hall = U.is_hall(toy, x)
    met = U.metrics(toy, x, N)
    met["nfe"] = float(nfe.sum() / len(x)) if n_gen is None else float(nfe)
    met.update(info)
    if arm == "plain":
        met["auroc"] = {k: pm.auroc(v, hall) for k, v in sc.items()}
    res["arms"][arm] = met
    print(f"{arm:34s} hall {met['hall']:.3f}% modes {met['modes']} kld {met['kld']:.4f} cv {met['occ_cv']:.3f} "
          f"w {met['width']:.3f} P {met['prec']:.4f} R {met['rec']:.4f} nfe {met['nfe']:.0f} "
          f"{info.get('restarted', '')} [{time.time()-t0:.0f}s]", flush=True)
    json.dump(res, open(out, "w"), indent=1)


# plain run on all NB (filters need the extra samples), arms use the first N
xp, scp, nfep, _ = U.run_arm(toy, xh, nfe_h, TC, seed + 500, base)  # for the filters (own tail noise)
SNAP = {50: None, 20: None}
PRE = U.run_arm(toy, xh[:N], nfe_h, TC, seed, dict(base, torch_out=True, snap=SNAP))  # the paired plain run
pre_np = PRE[0].cpu().numpy(), {k: v.cpu().numpy() for k, v in PRE[1].items()}, PRE[2].cpu().numpy()
record("plain", pre_np[0], pre_np[1], pre_np[2], {})
thr = {s: {q: float(np.quantile(pre_np[1][s], 1 - q)) for q in QS} for s in sigs}
res["thr"] = {s: {str(q): v for q, v in d.items()} for s, d in thr.items()}

# post-hoc filters: generate N/(1-q), keep the N lowest scores
for s in sigs:
    for q in QS:
        ng = int(np.ceil(N / (1 - q)))
        keep = np.argsort(scp[s][:ng], kind="stable")[:N]
        record(f"filter_{s}_q{q}", xp[:ng][keep], None, nfep[:ng].sum() / N, {}, n_gen=True)

# per-step per-coordinate thresholds (calibration tails on 20k)
thr_c = {}
for ss in ("spread", "hal"):
    for TU in (8, 20):
        rec = {}
        o = dict(base, TU=TU, rec=rec, qc=0.95, step_signal=ss)
        U.run_arm(toy, xh[:N], nfe_h, TC, seed + 1000, dict(o, from_snap=(20, SNAP[20])))
        thr_c[(ss, TU)] = {t: torch.tensor(v, device=dev) for t, v in rec.items()}


def arms():
    A = []
    for s in sigs + ["random"]:
        for q in QS:
            for tr in (20, 50, 100):
                for R in ((1, 3) if s != "random" else (1,)):
                    A.append((f"restart_{s}_q{q}_tr{tr}_R{R}", dict(base, signal=s, q=q, t_r=tr, R=R), s, q, None))
    for ss in ("spread", "hal"):
        for TU in (8, 20):
            A.append((f"damp_{ss}_TU{TU}", dict(base, step="damp", TU=TU, step_signal=ss), None, None, (ss, TU)))
            for gm in (1.0, 4.0):
                A.append((f"churn{gm:g}_{ss}_TU{TU}", dict(base, step="churn", TU=TU, gamma=gm, step_signal=ss), None, None, (ss, TU)))
    if toy.vnn:
        for TU in (8, 20):
            A.append((f"medoid_TU{TU}", dict(base, step="medoid", TU=TU), None, None, None))
    for lam in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        for TG in (8, 20):
            A.append((f"udesc_l{lam:g}_TG{TG}", dict(base, guide="udesc", lam=lam, TG=TG, clip=3.0), None, None, None))
    for al in (0.0025, 0.01):
        A.append((f"lss_a{al:g}_TG50", dict(base, guide="lss", alpha=al, delta=0.05, TG=50), None, None, None))
    # combination: guidance plus restart
    return A


sel = None if arms_sel in ("main", "all") else set(arms_sel.split(","))
for arm, o, s, q, tk in arms():
    if sel is not None and arm not in sel and not any(arm.startswith(p.rstrip("*")) for p in sel if p.endswith("*")):
        continue
    if not arm.startswith("restart"):
        ts = 50 if arm.startswith("lss") else 20
        o = dict(o, from_snap=(ts, SNAP[ts]))
    x, sc, nfe, info = U.run_arm(toy, xh[:N], nfe_h, TC, seed, o, thr=thr[s][q] if s in thr else None,
                                 thr_c=thr_c.get(tk), pre=PRE if arm.startswith("restart") else None)
    record(arm, x, sc, nfe, info)
print("done", time.time() - t0)
