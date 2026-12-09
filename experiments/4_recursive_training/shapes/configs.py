"""Recursive SIMPLE SHAPES arms for the bottleneck VNN "mid" (learned variance, sigma_p 0.3, prior weight 0.01), the
VNN the all-layer arms in shapes_study/runs/recursive should have used. Generation 0 is the stage-1 model
shapes_study/runs/mid/vnn_mid_s<n>, trained with this same config. Protocol as experiments/4_recursive_training/shapes/run_recursive.py:
5 generations, 5500 samples, keep 5000 by the filter (random, hal or spread).
det_<filter>_s<n>: the deterministic arm, config as experiments/4_recursive_training/shapes/run_recursive.py's det arms.
det_spread_s<n>: the det control for the spread arm, filtered by jspread (x0 std over K = 8 fresh forward-noise
draws per t, vnndiff/shapes/posthoc.py jitter=True). Its generation 0 is the det run with jspread added by
vnndiff/shapes/add_jspread.py, in shapes_study/runs/jspread_g0.
Seeds 3 and 4 take generation 0 from overnight/seeds5/runs (same configs, only seed and name changed).
<name>_smoke: 2 generations, 1 epoch, 300 samples, keep 250 (plumbing check only).
Usage: python configs.py {mid,det}_<filter>_s<n> | mid_<filter>_s<n>_smoke   prints the json config for recursive.py."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys
RES = os.path.abspath(os.path.join(layout.workdir("overnight/recmid"), "..", ".."))  # .../VNN-Diff/research on any host
R = f"{RES}/shapes_study"
MID = dict(data=f"{R}/data/train.npz", epochs=100, batch_size=128, micro_batch=32, lr=1e-4, ema=0.9995, n_samples=5500,
           sample_batch=200, steps=250, window=[700, 850], posthoc=[700, 850, 15], K=8, traj_K=0, model="vnn",
           noise="middle", learned_var=True, vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=0, generations=5)
DET = dict(MID, micro_batch=32, K=0, model="unet", learned_var=False, prior_kl=0.0, prior_std=0.3)
for k in ("traj_K", "noise"):
    DET.pop(k)
SEEDS5 = f"{RES}/overnight/seeds5/runs"
SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100)
if __name__ == "__main__":
    name = sys.argv[1]
    smoke = name.endswith("_smoke")
    fam, filt, s = name.removesuffix("_smoke").split("_")
    seed = int(s[1:])
    g0 = (f"{R}/runs/mid/vnn_mid_s{seed}", f"{R}/runs/p3/det_s{seed}")[fam == "det"] if seed < 3 else \
        f"{SEEDS5}/{dict(mid='vnn_mid', det='det')[fam]}_s{seed}"
    if fam == "det" and filt == "spread":
        g0 = f"{R}/runs/jspread_g0/det_s{seed}"
    cfg = dict(dict(mid=MID, det=DET)[fam], name=name, seed=seed, filter=filt, g0=g0,
               **(dict(K=8, traj_K=0, jitter=True) if fam == "det" and filt == "spread" else {}), **(SMOKE if smoke else {}))
    print(json.dumps(cfg))
