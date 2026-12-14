"""Compare two outputs of run_one.py. Usage: python compare.py <out a> <out b>"""
import json, sys
import numpy as np
import torch
a, b = sys.argv[1], sys.argv[2]
ja, jb = json.load(open(f"{a}/equiv.json")), json.load(open(f"{b}/equiv.json"))
print("loss curve a:", {k: v for k, v in ja["loss_curve"][0].items() if k != "elapsed_s"})
print("loss curve b:", {k: v for k, v in jb["loss_curve"][0].items() if k != "elapsed_s"})
same = all(ja["loss_curve"][0][k] == jb["loss_curve"][0][k] for k in ja["loss_curve"][0] if k != "elapsed_s")
print("loss curve identical:", same)
wa, wb = torch.load(f"{a}/equiv.pt", map_location="cpu"), torch.load(f"{b}/equiv.pt", map_location="cpu")
assert wa.keys() == wb.keys(), set(wa) ^ set(wb)
dmax = max(float((wa[k].double() - wb[k].double()).abs().max()) for k in wa)
print("weights: %d tensors, max abs difference %.3e" % (len(wa), dmax))
ea, eb = torch.load(f"{a}/equiv_ema.pt", map_location="cpu"), torch.load(f"{b}/equiv_ema.pt", map_location="cpu")
print("EMA weights: max abs difference %.3e" % max(float((ea[k].double() - eb[k].double()).abs().max()) for k in ea))
sa, sb = np.load(f"{a}/equiv_samples.npz"), np.load(f"{b}/equiv_samples.npz")
for k in sa.files:
    if k in sb.files:
        x, y = sa[k].astype(np.float64), sb[k].astype(np.float64)
        print(f"samples[{k}] shape {x.shape}: max abs difference {np.abs(x - y).max():.3e}" + (f" | values a {x.ravel()[:4]}" if x.ndim == 1 else ""))
print("keys only in one:", set(sa.files) ^ set(sb.files))
