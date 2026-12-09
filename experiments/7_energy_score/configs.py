"""Energy-score arms: <family>_s<n> (100 epochs from scratch) or <family>_smoke (2 epochs, 300 samples, seed 0).
Same recipe as the bottleneck VNN (learned variance, prior KL 0.01 to std 0.3, batch 128) except the loss.
es_dec: noise in the 16x16-32x32 decoder blocks, K=4.  es_mid: bottleneck noise (as our VNN), K=4.
es_dec_mse: es_dec plus the plain MSE on the K-mean (hedge in case ES alone trains the mean slowly).
Sampling: post-hoc VNN spread over 8 passes, Hal(x), 5,500 samples.  Usage: python configs.py <name>"""
import json, sys
BASE = dict(epochs=100, batch_size=128, micro_batch=32, learned_var=True, prior_kl=0.01, prior_std=0.3,
            train_K=4, n_samples=5500, sample_batch=200, K=8, traj_K=0, save_every=25)
FAM = {"es_dec": dict(noise="dec"), "es_mid": dict(noise="middle"), "es_dec_mse": dict(noise="dec", mse_weight=1.0)}
SMOKE = dict(epochs=2, n_samples=300, sample_batch=100, seed=0)
if __name__ == "__main__":
    name = sys.argv[1]
    if name.endswith("_smoke"):
        print(json.dumps({**BASE, **FAM[name[:-6]], **SMOKE, "name": name}))
    else:
        fam, s = name.rsplit("_s", 1)
        print(json.dumps({**BASE, **FAM[fam], "seed": int(s), "name": name}))
