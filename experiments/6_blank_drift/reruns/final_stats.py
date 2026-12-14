"""Generation-5 comparison of the reruns of the VNN spread recursion arm with the originals (ledger D2): the three
1080 Ti replicates (seeds 0 to 2, rep_cerb_summary.json) and the A40 rerun with TF32 off on seed 3
(../notf32/runs/spread_s3_nt, E3), against the original arm and the other VNN arms in recursion_tables.json.
Writes rep_cerb_final_stats.json. Usage: python final_stats.py (after summarise_rc.py)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np
from scipy import stats

HERE = layout.workdir("overnight/blank_mitigation/rep_cerb")
T = json.load(open(os.path.join(layout.workdir("tables"), "recursion_tables.json")))["shapes"]
S = json.load(open(f"{HERE}/rep_cerb_summary.json"))
K = ("hall", "blank", "ratio", "tv")
rep = {s: S[f"spread_s{s}_rc"]["5"] for s in (0, 1, 2)}
d3 = json.load(open(f"{HERE}/../notf32/runs/spread_s3_nt/spread_s3_nt_g4.json"))
n3 = np.load(f"{HERE}/../notf32/runs/spread_s3_nt/spread_s3_nt_g4_samples.npz")["lab_px"].sum(1)
c3 = np.bincount(np.clip(n3, 0, 4), minlength=5) / len(n3) * 100
rerun = {s: {k: rep[s][k] for k in K} for s in rep}
rerun[3] = dict(hall=100 * d3["labels"]["hall"], blank=100 * d3["labels"]["blank"], ratio=100 * d3["labels"]["paper_code_hall"],
                tv=float(0.5 * np.abs(c3 - np.array([0, 42, 44, 14, 0.0])).sum()))
orig = {s: {k: T["mid_spread"][str(s)]["4"][k] for k in K} for s in (0, 1, 2, 3)}
ms = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
out = {"gen5": {"rerun": rerun, "original": orig}, "three_replicates": {}, "four_reruns": {}, "other_arms_seeds_0_2": {}, "rank_hall_blank_six_runs": {}}
for k in K:
    a = [rerun[s][k] for s in (0, 1, 2)]; b = [orig[s][k] for s in (0, 1, 2)]
    out["three_replicates"][k] = dict(rerun=ms(a), original=ms(b), paired_t_p=float(stats.ttest_rel(a, b).pvalue))
    a = [rerun[s][k] for s in (0, 1, 2, 3)]; b = [orig[s][k] for s in (0, 1, 2, 3)]
    out["four_reruns"][k] = dict(rerun=ms(a), original=ms(b), paired_t_p=float(stats.ttest_rel(a, b).pvalue),
                                 rerun_higher=int(sum(x > y for x, y in zip(a, b))))
for arm in ("mid_random", "mid_hal"):
    out["other_arms_seeds_0_2"][arm] = {k: [T[arm][str(s)]["4"][k] for s in (0, 1, 2)] for k in K}
for g in ("2", "3", "4", "5"):
    h = [S[f"spread_s{s}_rc"][g]["hall"] for s in (0, 1, 2)] + [S[f"spread_s{s}_rc"][g]["orig"]["hall"] for s in (0, 1, 2)]
    b = [S[f"spread_s{s}_rc"][g]["blank"] for s in (0, 1, 2)] + [S[f"spread_s{s}_rc"][g]["orig"]["blank"] for s in (0, 1, 2)]
    r = stats.spearmanr(h, b); out["rank_hall_blank_six_runs"][g] = [float(r[0]), float(r[1])]
# all nine runs of the arm: five originals (seeds 0 to 4) and four reruns (seeds 0 to 3). Seeds 0 to 3 occur twice.
out["nine_runs"] = {}
for k in K:
    v = [T["mid_spread"][str(s)]["4"][k] for s in (0, 1, 2, 3, 4)] + [rerun[s][k] for s in (0, 1, 2, 3)]
    out["nine_runs"][k] = dict(values=[round(float(x), 2) for x in v], mean_sd=ms(v))
r9 = stats.spearmanr(out["nine_runs"]["hall"]["values"], out["nine_runs"]["blank"]["values"])
out["nine_runs"]["rank_hall_blank"] = [float(r9[0]), float(r9[1])]
json.dump(out, open(f"{HERE}/rep_cerb_final_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
