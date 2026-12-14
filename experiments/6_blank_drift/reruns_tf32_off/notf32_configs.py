"""Reruns with TF32 off (10 December) of recursion arms whose VNN spread score was invalid on the A40 GPUs
(ledger H3). Same code and settings as followup/configs.py and selection/configs.py, new names, TF32 disabled by
launch.sh (NVIDIA_TF32_OVERRIDE=0).
  spread_s3_nt        control rerun of the VNN spread arm, seed 3 (ledger E3): plain lowest-spread selection
  reject_blank_s3_nt  empty images dropped first, then lowest spread, seed 3 (ledger E4)
  reject_blank_s0_nt, reject_blank_s2_nt   the same rule on seeds 0 and 2 (added 10 December 11:00 UTC)
All start from the generation-1 runs selection/g0/vnn_mid_s<seed>, whose samples were scored without TF32 (1080 Ti
and 2080 Ti).
Usage: python configs.py <arm>[_smoke]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/6_blank_drift/selection")
import json
import os
import sys

HERE = layout.workdir("overnight/blank_mitigation/notf32")
from configs import MID  # noqa: E402

SEL_G0 = os.path.join(HERE, "..", "selection", "g0")
SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100, posthoc_batch=100)
ARMS = {"spread_s3_nt": (MID, "base", "spread", 3, f"{SEL_G0}/vnn_mid_s3"),
        "reject_blank_s3_nt": (MID, "reject_blank", "spread", 3, f"{SEL_G0}/vnn_mid_s3"),
        "reject_blank_s0_nt": (MID, "reject_blank", "spread", 0, f"{SEL_G0}/vnn_mid_s0"),
        "reject_blank_s2_nt": (MID, "reject_blank", "spread", 2, f"{SEL_G0}/vnn_mid_s2")}
if __name__ == "__main__":
    name = sys.argv[1]
    smoke = name.endswith("_smoke")
    base_cfg, rule, base, seed, g0 = ARMS[name.removesuffix("_smoke")]
    # micro_batch 32, sample_batch 200, posthoc_batch 100 as in the original arms (overnight/recmid)
    cfg = {**base_cfg, "micro_batch": 32, "sample_batch": 200, "posthoc_batch": 100, "name": name, "seed": seed, "filter": rule,
           "base": base, "g0": g0, **(SMOKE if smoke else {})}
    print(json.dumps(cfg))
