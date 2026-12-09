"""Configs for SIMPLE SHAPES seeds 3 and 4, copied from the seed 0-2 runs (det: shapes_study/runs/p3,
mid: shapes_study/runs/mid, fix_mid: overnight/fixcheck) with only seed and name changed.
dec_fix and dec_mid: one-pass controls for ktrain's k8dec runs, fix_mid / vnn_mid with the noise in the decoder blocks
at 16x16-32x32 (noise="dec") and micro_batch 16. dec16_* / dec16b_*: noise at 16x16 only, sigma_p 0.01, prior weight
0.01 / 0.1.
*_ap: the same with attn_prior (the prior KL also reaches the noise scales inside attention, see vnndiff/shapes/train.py).
Usage: python configs.py <name>  prints the json config."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys
RES = os.path.abspath(os.path.join(layout.workdir("overnight/seeds5"), "..", ".."))  # .../VNN-Diff/research on any host
BASE = dict(data=f"{RES}/shapes_study/data/train.npz", epochs=100, batch_size=128, lr=1e-4,
            ema=0.9995, n_samples=5500, steps=250, window=[700, 850], posthoc=[700, 850, 15], vlb_weight=1.0, save_every=25)
FAM = {"det": dict(micro_batch=32, sample_batch=200, K=0, model="unet", learned_var=False, prior_kl=0.0, prior_std=0.3),
       "vnn_mid": dict(micro_batch=32, sample_batch=200, K=8, traj_K=0, model="vnn", noise="middle", learned_var=True,
                       prior_kl=0.01, prior_std=0.3),
       "fix_mid": dict(micro_batch=16, sample_batch=100, K=8, traj_K=0, model="vnn", noise="middle", learned_var=False,
                       prior_kl=0.01, prior_std=0.05)}
FAM["dec_fix"] = dict(FAM["fix_mid"], noise="dec")
FAM["dec_mid"] = dict(FAM["vnn_mid"], noise="dec", micro_batch=16, sample_batch=100)
# 16x16 decoder noise only, with a tight prior (sigma_p 0.01) at the usual weight 0.01 and at 0.1
for v, src in (("fix", "dec_fix"), ("mid", "dec_mid")):
    FAM[f"dec16_{v}"] = dict(FAM[src], noise="dec16", prior_std=0.01)
    FAM[f"dec16b_{v}"] = dict(FAM[src], noise="dec16", prior_std=0.01, prior_kl=0.1)
for f in ("vnn_mid", "fix_mid", "dec16_fix", "dec16_mid"):
    FAM[f"{f}_ap"] = dict(FAM[f], attn_prior=True)
if __name__ == "__main__":
    fam, s = sys.argv[1].rsplit("_s", 1)
    print(json.dumps(dict(BASE, **FAM[fam], seed=int(s), name=sys.argv[1])))
