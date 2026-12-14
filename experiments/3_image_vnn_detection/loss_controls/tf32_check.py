"""Does TF32 on Ampere GPUs (A40) change the VNN spread score?

PyTorch runs cuDNN convolutions in TF32 by default on Ampere and newer GPUs (10-bit mantissa inside the products).
The spread of a one-pass bottleneck VNN is about 1e-6 of the signal, so rounding at 1e-3 relative precision could
swamp it. The 1080 Tis on the 1080 Ti server have no TF32. This script recomputes the post hoc scores (vnndiff/shapes/posthoc.py,
same seeds as train.py) on the stored samples of a run with TF32 on and off.

Usage: python tf32_check.py <run prefix without extension> <n samples or 0 for all> <out json> [on|off|both]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("loss_audit")
import train  # noqa: E402
import posthoc  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

DEV = "cuda:0"
pre, n, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
modes = dict(on=[True], off=[False], both=[True, False])[sys.argv[4] if len(sys.argv) > 4 else "both"]
name = os.path.basename(pre)
cfg = {**train.DEFAULTS, **json.load(open(pre + ".json"))["config"]}
S = np.load(pre + "_samples.npz")
X, lab = S["X"], S["lab_hall"].astype(bool)
st_spread, st_hal = S["spread"], S["hal"]
if n:
    X, lab, st_spread, st_hal = X[:n], lab[:n], st_spread[:n], st_hal[:n]
model = train.make_model(cfg).to(DEV)
model.load_state_dict(torch.load(pre + ".pt", map_location=DEV))
model.eval()
diff = GaussianDiffusion(1000, DEV)
lo, hi, n_t = cfg["posthoc"]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
rec = res.setdefault(name, {"gpu": torch.cuda.get_device_name(0), "n": int(len(X)), "n_hall": int(lab.sum()),
                            "stored": dict(spread=pm.report(st_spread, lab), hal=pm.report(st_hal, lab))})
print(name, rec["gpu"], "n", len(X), "n_hall", int(lab.sum()), "default cudnn.allow_tf32 =", torch.backends.cudnn.allow_tf32,
      "matmul.allow_tf32 =", torch.backends.cuda.matmul.allow_tf32, flush=True)
print("  stored    spread AUROC %.3f mean in %.3e hall %.3e | hal AUROC %.3f" % (
    rec["stored"]["spread"]["auroc"], st_spread[~lab].mean(), st_spread[lab].mean(), rec["stored"]["hal"]["auroc"]), flush=True)
for tf32 in modes:
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    r = posthoc.score(model, diff, X, lo, hi, n_t, K=cfg["K"], seed=cfg["seed"] + 20_000, device=DEV)
    sp, hal = r["spread"], r["hal"]
    key = "tf32_on" if tf32 else "tf32_off"
    rec[key] = dict(spread=pm.report(sp, lab), hal=pm.report(hal, lab),
                    corr_spread_stored=float(np.corrcoef(sp, st_spread)[0, 1]), corr_hal_stored=float(np.corrcoef(hal, st_hal)[0, 1]))
    np.savez_compressed(out_path.replace(".json", f"_{name}_{key}.npz"), spread=sp, hal=hal)
    json.dump(res, open(out_path, "w"), indent=1)
    print("  %-9s spread AUROC %.3f keep95 %.1f mean in %.3e hall %.3e corr with stored %.3f | hal AUROC %.3f corr %.3f" % (
        key, rec[key]["spread"]["auroc"], rec[key]["spread"]["keep95"]["removed"], sp[~lab].mean(), sp[lab].mean(),
        rec[key]["corr_spread_stored"], rec[key]["hal"]["auroc"], rec[key]["corr_hal_stored"]), flush=True)
