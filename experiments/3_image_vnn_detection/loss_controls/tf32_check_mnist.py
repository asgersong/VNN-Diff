"""TF32 on/off check of the VNN spread on MNIST (companion of tf32_check.py, ledger H3).
Recomputes the post hoc scores of mnist_study (ddpm.posthoc, README window, same seed as train.py) on the first n stored
samples of a VNN run with TF32 on and off.
Usage: python tf32_check_mnist.py <run prefix without extension> <n> <out json>"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/mnist")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("loss_audit")
import train  # noqa: E402
from ddpm import DDPM  # noqa: E402

DEV = "cuda:0"
pre, n, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
name = os.path.basename(pre)
cfg = {**train.DEFAULTS, **json.load(open(pre + ".json"))["config"]}
S = np.load(pre + "_samples.npz")
X, Y, st_spread, st_hal = S["X"][:n], S["Y"][:n], S["spread"][:n], S["hal"][:n]
model = train.make_model(cfg).to(DEV)
model.load_state_dict(torch.load(pre + ".pt", map_location=DEV))
model.eval()
ddpm = DDPM(device=DEV)
rec = {"gpu": torch.cuda.get_device_name(0), "n": int(len(X)), "noise": cfg.get("noise", "all"),
       "stored": dict(spread_mean=float(st_spread.mean()), hal_mean=float(st_hal.mean()))}
print(name, rec["gpu"], "n", len(X), "noise", rec["noise"], "stored spread mean %.3e hal mean %.3e" % (st_spread.mean(), st_hal.mean()), flush=True)
for tf32 in (True, False):
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    r = ddpm.posthoc(model, X, Y, *cfg["posthoc"], K=cfg["K"], seed=cfg["seed"] + 20_000, maps=False, jitter=False)
    key = "tf32_on" if tf32 else "tf32_off"
    rec[key] = dict(spread_mean=float(r["spread"].mean()), hal_mean=float(r["hal"].mean()),
                    corr_spread_stored=float(np.corrcoef(r["spread"], st_spread)[0, 1]),
                    corr_hal_stored=float(np.corrcoef(r["hal"], st_hal)[0, 1]))
    rec[key + "_spread"] = r["spread"].tolist()
    print("  %-8s spread mean %.3e corr with stored %.4f | hal mean %.3e corr %.4f" % (
        key, rec[key]["spread_mean"], rec[key]["corr_spread_stored"], rec[key]["hal_mean"], rec[key]["corr_hal_stored"]), flush=True)
a, b = np.array(rec.pop("tf32_on_spread")), np.array(rec.pop("tf32_off_spread"))
rec["corr_spread_on_off"] = float(np.corrcoef(a, b)[0, 1])
from scipy.stats import spearmanr  # noqa: E402
rec["spearman_spread_on_off"] = float(spearmanr(a, b)[0])
print("  spread TF32 on against off: Pearson %.4f Spearman %.4f, mean ratio on/off %.3f" % (
    rec["corr_spread_on_off"], rec["spearman_spread_on_off"], a.mean() / b.mean()), flush=True)
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
res[name] = rec
json.dump(res, open(out_path, "w"), indent=1)
