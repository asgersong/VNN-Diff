"""D — can mu-prediction be rescued? Attacks the claim that mu fails because of
conditioning, by testing architecture (out_norm, share_layers, width, exact skip),
loss weighting (vlb_weighted), training length and learning rate.

Usage: python exp_d_rescue.py <gpus comma-sep> [slots] [group ...]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch

S3, S2 = [0, 1, 2], [0, 1]
EV = [300, 1000, 3000]
GROUPS = {
    "1_mu_vlb":            [dict(param="mu", loss="vlb_weighted")],
    "2_mu_eps_nonorm":     [dict(param="mu", loss="eps_space", out_norm=False)],
    "3_mu_vlb_nonorm":     [dict(param="mu", loss="vlb_weighted", out_norm=False)],
    "4_mu_eps_noshare":    [dict(param="mu", loss="eps_space", share_layers=False)],
    "5_mu_eps_mid512":     [dict(param="mu", loss="eps_space", mid=512)],
    "6_skipA_eps":         [dict(param="mu_skipA", loss="eps_space")],
    "8_eps_native_nonorm": [dict(param="eps", loss="native", out_norm=False)],
}


def name(c, seed):
    parts = [c["param"], c["loss"]]
    for k, short in [("out_norm", "nonorm"), ("share_layers", "noshare")]:
        if c.get(k) is False:
            parts.append(short)
    if "mid" in c:
        parts.append(f"mid{c['mid']}")
    if "lr" in c:
        parts.append(f"lr{c['lr']:g}")
    if c.get("tag"):
        parts.append(c["tag"])
    return "_".join(parts) + f"_s{seed}"


configs = {}
for g, cs in GROUPS.items():
    configs[g] = [dict(c, name=name(c, s), seed=s, evals=EV) for c in cs for s in S3]
configs["7_mu_eps_long"] = [dict(param="mu", loss="eps_space", name=f"mu_eps_space_long_s{s}", seed=s,
                                 evals=[3000, 10000]) for s in S2]
configs["9_mu_eps_lr"] = [dict(param="mu", loss="eps_space", lr=lr, name=name(dict(param="mu", loss="eps_space", lr=lr), s),
                               seed=s, evals=EV) for lr in (3e-4, 3e-3) for s in S2]

# follow-ups (added after first results)
EXTRA = {
    "10_mu_vlb_nonorm_noshare": [dict(param="mu", loss="vlb_weighted", out_norm=False, share_layers=False)],
    "11_mu_eps_nonorm_noshare": [dict(param="mu", loss="eps_space", out_norm=False, share_layers=False)],
    "13_skipA_eps_nonorm": [dict(param="mu_skipA", loss="eps_space", out_norm=False)],
}
for g, cs in EXTRA.items():
    pass
EXTRA["12_mu_eps_nonorm_long"] = None
configs["12_mu_eps_nonorm_long"] = [dict(param="mu", loss="eps_space", out_norm=False, name=f"mu_eps_space_nonorm_long_s{s}",
                                         seed=s, evals=[3000, 10000]) for s in S2]
EXTRA["14_skipA_eps_long"] = None
configs["14_skipA_eps_long"] = [dict(param="mu_skipA", loss="eps_space", name=f"mu_skipA_eps_space_long_s{s}",
                                     seed=s, evals=[3000, 10000]) for s in S2]
for g, cs in EXTRA.items():
    if cs is None:
        continue
    configs[g] = [dict(c, name=name(c, s), seed=s, evals=EV) for c in cs for s in S3]

if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")]
    slots = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    groups = sys.argv[3:] or [g for g in configs if g not in EXTRA]
    todo = [c for g in groups for c in configs[g]]
    launch(todo, "results/d_rescue_mu", gpus, slots=slots)
