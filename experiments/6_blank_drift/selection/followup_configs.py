"""Follow-up arms (8 December) for the blank-image mitigation, run with selection/rec_select.py unchanged.
  spread_s3        : control, plain lowest-spread selection (rule "base") on the same setup as selection/ reject_blank_s3
  reject_blank_s0/2: VNN spread with empty images dropped first (label-free component count), more seeds
  det_rb_s0        : det UNet, Hal(x) with empty images dropped first, so the gate is applied to the baseline too
VNN config = selection/configs.py MID; det config = overnight/recmid det_hal. Batches: micro_batch 64 (as selection/),
sample_batch 200, posthoc_batch 100 (as recmid) because other users now share the A40 GPUs; speed and memory only.
Usage: python configs.py <arm>[_smoke]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

HERE = layout.workdir("overnight/blank_mitigation/followup")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
from configs import MID  # noqa: E402

R = f"{RES}/shapes_study"
SEL_G0 = os.path.join(HERE, "..", "selection", "g0")
DET = dict(MID, K=0, model="unet", learned_var=False, prior_kl=0.0)
for k in ("noise",):
    DET.pop(k)
SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100, posthoc_batch=100)
ARMS = {"spread_s3": (MID, "base", "spread", 3, f"{SEL_G0}/vnn_mid_s3"),
        "reject_blank_s0": (MID, "reject_blank", "spread", 0, f"{SEL_G0}/vnn_mid_s0"),
        "reject_blank_s2": (MID, "reject_blank", "spread", 2, f"{SEL_G0}/vnn_mid_s2"),
        "det_rb_s0": (DET, "reject_blank", "hal", 0, f"{HERE}/g0/det_s0")}
if __name__ == "__main__":
    name = sys.argv[1]
    smoke = name.endswith("_smoke")
    base_cfg, rule, base, seed, g0 = ARMS[name.removesuffix("_smoke")]
    cfg = {**base_cfg, "sample_batch": 200, "posthoc_batch": 100, "name": name, "seed": seed, "filter": rule,
           "base": base, "g0": g0, **(SMOKE if smoke else {})}
    print(json.dumps(cfg))
