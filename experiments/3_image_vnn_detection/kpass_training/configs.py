"""K=8 configs: <family>_s<n>, 100 epochs from scratch, or <family>_smoke (25 epochs, 1000 samples, seed 0).
Same recipe as the one-pass fix_mid / mid runs except train_K=8, micro_batch 4 and the spread term (train_k defaults).
Placement families: k8dec_* noise in decoder blocks at 16x16-32x32, k8all_* noise everywhere (micro_batch 2),
k8va_* bottleneck noise with the spread term's gradient reaching every weight (var_params="all").
Usage: python configs.py <name>  prints the json config."""
import json, sys
BASE = dict(epochs=100, micro_batch=4, n_samples=5500, sample_batch=100, K=8, traj_K=0, save_every=25)
FAM = {"k8_fix_mid": dict(learned_var=False, prior_kl=0.01, prior_std=0.05),
       "k8_mid": dict(learned_var=True, prior_kl=0.01, prior_std=0.3)}
for place, extra in {"k8dec": dict(noise="dec"), "k8all": dict(noise="all", micro_batch=2),
                     "k8va": dict(var_params="all")}.items():
    for v in ("fix", "mid"):
        FAM[f"{place}_{v}"] = dict(FAM[f"k8_{v}_mid" if v == "fix" else "k8_mid"], **extra)
SMOKE = dict(epochs=25, n_samples=1000, seed=0)
if __name__ == "__main__":
    name = sys.argv[1]
    if name.endswith("_smoke"):
        print(json.dumps(dict(BASE, **FAM[name[:-6]], **SMOKE, name=name)))
    else:
        fam, s = name.rsplit("_s", 1)
        print(json.dumps(dict(BASE, **FAM[fam], seed=int(s), name=name)))
