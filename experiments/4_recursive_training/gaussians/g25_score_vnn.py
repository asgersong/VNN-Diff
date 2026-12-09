"""Rescore the VNN g0 recursive models (T = 500) with shorter spread windows.
Calls param_study/spread_halluc.run exactly as exp_recursive.score_generation does (same seed, K = 16, k_below 9),
with spread_halluc.WINDOWS replaced by t<3, t<5, t<8, t<=8 (this changes no random draw).
Usage: python g25_score_vnn.py <seed>   -> rescore/vnn_s<seed>_g0.npz(.json)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json, os, sys
import numpy as np
import torch
HERE = layout.workdir("overnight/compare")
PS = os.path.abspath(os.path.join(HERE, "..", "..", "param_study"))
os.chdir(PS)
import core, spread_halluc as sh
from vnndiff import metrics as pm
from vnn_model import make_vnn
s = int(sys.argv[1])
G0 = os.path.join(PS, "results", "recursive", "g0")
cfg = json.load(open(os.path.join(G0, f"vnn_s{s}_g0.json")))["config"]
sh.WINDOWS = {"t<3": (0, 3), "t<5": (0, 5), "t<8": (0, 8), "t<=8": (0, 9)}
model = make_vnn(cfg).to("cuda:0"); model.load_state_dict(torch.load(os.path.join(G0, f"vnn_s{s}_g0.pt"), map_location="cuda:0")); model.eval()
real, modes, _ = core.get_data(cfg); sigma = core.empirical_sigma(real, modes); S = core.Schedule(T=cfg["T"])
torch.manual_seed(cfg["seed"] + 500)
x, sc = sh.run(model, cfg["param"], S, 102_500, 16, "cuda:0", seed=cfg["seed"] + 500, stochastic=True, learned_var=True, k_below=9)
d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1); hall = ~(d < 6 * sigma)
keep = {k: v for k, v in sc.items() if k.startswith("x0_spread") or k.startswith("aithal")}
out = os.path.join(HERE, "rescore", f"vnn_s{s}_g0.npz")
np.savez_compressed(out, x=x.astype(np.float32), hall=hall, **keep)
ref = np.load(os.path.join(G0, f"vnn_s{s}_g0_scored.npz"))
res = dict(n_hall=int(hall.sum()), ref_n_hall=int(ref["hall"].sum()), max_dx=float(np.abs(ref["x"] - x).max()),
           scores={k: pm.report(v, hall) for k, v in keep.items()})
for k, v in keep.items():
    idx = np.argsort(v, kind="stable")[:100_000]; res["scores"][k]["left_in_kept"] = int(hall[idx].sum())
json.dump(res, open(out + ".json", "w"), indent=1)
print(res["n_hall"], res["ref_n_hall"], res["max_dx"], {k: (round(v["auroc"], 4), round(v["keep95"]["removed"], 1), v["left_in_kept"]) for k, v in res["scores"].items()})
