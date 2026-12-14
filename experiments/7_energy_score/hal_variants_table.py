"""Markdown table for ledger G4 from hal_variants_*.json. Usage: python hal_variants_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os

HERE = layout.workdir("overnight/energy")
R = {}
for f in sorted(glob.glob(f"{HERE}/hal_variants_*.json")):
    R.update(json.load(open(f)))
print("| run | stored | new VNN noise | noise off | mean of 8 passes | r stored / new noise | mean Hal(x) in-support: stored, mean of 8 | mean Hal(x) hallucinated: stored, mean of 8 |")
print("|---|---|---|---|---|---|---|---|")
c = lambda v: "%.3f (%.1f)" % (v["auroc"], v["keep95"]["removed"])
for n in ("es_mid_s0", "es_mid_s1", "es_dec_s0", "es_dec_s1", "es_dec_mse_s0"):
    if n in R:
        r = R[n]
        print("| `%s` | %s | %s | %s | %s | %.2f | %.4f, %.4f | %.4f, %.4f |" % (
            n, c(r["stored"]), c(r["noisy"]), c(r["off"]), c(r["mean8"]), r["noisy"]["corr_with_stored"],
            r["stored"]["mean_in"], r["mean8"]["mean_in"], r["stored"]["mean_hall"], r["mean8"]["mean_hall"]))
print()
for k in ("noisy", "off", "mean8"):
    d = [R[n][k]["auroc"] - R[n]["stored"]["auroc"] for n in R]
    print(k, "minus stored:", ["%+.3f" % x for x in d], "mean %+.3f" % (sum(d) / len(d)))
d = [R[n]["mean8"]["auroc"] - R[n]["noisy"]["auroc"] for n in R]; print("mean8 minus noisy:", ["%+.3f" % x for x in d])
d = [R[n]["off"]["auroc"] - R[n]["noisy"]["auroc"] for n in R]; print("off minus noisy:", ["%+.3f" % x for x in d])
