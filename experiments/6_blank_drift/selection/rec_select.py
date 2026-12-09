"""Recursive Shapes arm with a label-free selection rule from rules.py (copy of vnndiff/shapes/recursive.py with the
selection step replaced; training, sampling and scoring are shapes_study/train.run, imported unchanged).

cfg = recursive.py's cfg, with filter = a rules.RULES name and base = "spread" (default) or "hal": the score the
rule ranks. g0 = path prefix of the generation-1 run (json + samples) whose samples are selected from first.
Every generation logs the kept set's labelled rates (labels only for logging) and the rule's proxy strata.
Resumable per generation, as recursive.py.

Usage: python rec_select.py '<json cfg>' <out_dir>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import shutil
import sys

import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/selection")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import labels  # noqa: E402
import posthoc  # noqa: E402
import train  # noqa: E402
import rules  # noqa: E402


def run(cfg, out_dir, device="cuda:0"):
    G, rule, keep, base_key = cfg.get("generations", 5), cfg["filter"], cfg.get("keep", 5000), cfg.get("base", "spread")
    base, data = cfg["name"], cfg.get("data", train.DEFAULTS["data"])
    tcfg = {k: v for k, v in cfg.items() if k not in ("filter", "base", "generations", "keep", "g0", "posthoc_batch")}
    orig_score, cur = posthoc.score, {}

    def score(model, diff, X, *a, **k):
        """Save the raw samples and their composition before the (long) post-hoc scoring, for an early read."""
        np.savez_compressed(os.path.join(out_dir, f"{cur['name']}_presamples.npz"), X=X)
        lab = labels.label(X)
        c = np.minimum(lab["px"].sum(1), 3)
        print(f"[{cur['name']}] pre-scoring: blank {100 * lab['blank'].mean():.2f}% hall {100 * lab['hall'].mean():.2f}% "
              f"paper {100 * lab['paper_code_hall'].mean():.2f}% counts 0/1/2/3+ "
              f"{np.round(100 * np.bincount(c, minlength=4) / len(c), 1)}", flush=True)
        if cfg.get("posthoc_batch"):  # batch of the post-hoc passes (speed only; train.py leaves it at 100)
            k["batch"] = cfg["posthoc_batch"]
        return orig_score(model, diff, X, *a, **k)
    posthoc.score = score
    for g in range(G):
        name = f"{base}_g{g}"
        js = os.path.join(out_dir, f"{name}.json")
        cur["name"] = name
        if g == 0 and cfg.get("g0") and not os.path.exists(js):
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy(cfg["g0"] + ".json", js)
        if not os.path.exists(js):
            train.run({"traj_K": 0, **tcfg, "name": name, "data": data, "seed": cfg["seed"] + 1000 * g}, out_dir, device)
        rec = json.load(open(js))
        S = dict(np.load((cfg["g0"] if g == 0 and cfg.get("g0") else os.path.join(out_dir, name)) + "_samples.npz"))
        X, hall = S["X"], S["lab_hall"]
        st = rules.image_stats(X)
        D = dict(score=S[base_key], hal=S["hal"])
        D["fgm"] = rules.masked_mean(S[base_key + "_map"].astype(np.float32)[:, 0], X)
        idx = rules.select(rule, D, st, keep, cfg.get("data_train", train.DEFAULTS["data"]),
                           np.random.default_rng(cfg["seed"] + 1000 * g))
        data = os.path.join(out_dir, f"{name}_kept.npz")
        np.savez_compressed(data, X=X[idx])
        cnt = np.minimum(S["lab_px"].sum(1), 4)
        rec["kept"] = dict(filter=rule, base=base_key, n=int(keep), hall_rate=float(hall[idx].mean()),
                           removed=float(1 - hall[idx].sum() / max(hall.sum(), 1)),
                           blank=float(S["lab_blank"][idx].mean()), paper=float(S["lab_paper_code_hall"][idx].mean()),
                           count_hist_gen=(np.bincount(cnt, minlength=5) / len(cnt)).tolist(),
                           count_hist_kept=(np.bincount(cnt[idx], minlength=5) / keep).tolist(),
                           proxy_strata_gen=(np.bincount(st["ncc_s"], minlength=4) / len(X)).tolist(),
                           proxy_strata_kept=(np.bincount(st["ncc_s"][idx], minlength=4) / keep).tolist())
        with open(js, "w") as fh:
            json.dump(rec, fh, indent=1)
        print(f"[{name}] generated hall {100 * hall.mean():.2f}% blank {100 * S['lab_blank'].mean():.2f}% -> kept hall "
              f"{100 * hall[idx].mean():.2f}% blank {100 * S['lab_blank'][idx].mean():.2f}% ({rule}/{base_key})",
              flush=True)


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])
