"""Config for the mid_ap_spread arm: recmid's mid_spread_s<n> with g0 swapped to the attention-prior VNN
(overnight/seeds5 vnn_mid_ap_s<n>, copied into ap_recursion/g0/), attn_prior=True and the name changed.
Usage: python make_cfg.py <seed> [smoke]   prints the json config (smoke: 2 generations, 1 epoch, 300 samples)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/4_recursive_training/shapes")
import json, os, subprocess, sys
HERE = layout.workdir("overnight/blank_mitigation/ap_recursion")
s = int(sys.argv[1])
cfg = json.loads(subprocess.check_output([sys.executable, layout.script("configs.py"),
                                          f"mid_spread_s{s}"]))
cfg.update(g0=os.path.join(HERE, "g0", f"vnn_mid_ap_s{s}"), attn_prior=True, name=f"mid_ap_spread_s{s}")
if len(sys.argv) > 2 and sys.argv[2] == "smoke":
    cfg.update(generations=2, epochs=1, n_samples=300, keep=250)
print(json.dumps(cfg))
