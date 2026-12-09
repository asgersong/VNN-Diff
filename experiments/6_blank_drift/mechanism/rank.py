"""Where does the filter score rank images? Inside the in-support set (not hall, not blank), Spearman of score with
shape count, foreground area, per-shape size, and per-type presence; and kept-minus-generated size per step."""
import json, numpy as np
from scipy.stats import spearmanr
from collect import kept_idx
d = json.load(open("stats.json"))
out = {}
for k, gens in d["arms"].items():
    filt = k.split("_")[1]
    if filt == "random" or len(gens) < 2: continue
    s = int(k.rsplit("_s", 1)[1]); rec = []
    for g, r in enumerate(gens):
        S = np.load(r["path"]); X = S["X"]; sc = S[filt].astype(float)
        px = np.where(S["lab_blank"][:, None], 0, S["lab_px"]); n = px.sum(1)
        hi = (X > 180).reshape(len(X), -1).sum(1)
        ins = (~S["lab_hall"]) & (~S["lab_blank"]) & (n > 0)
        size = hi / np.maximum(n, 1)
        idx = kept_idx(S, filt, s, g); m = np.zeros(len(X), bool); m[idx] = True
        q = dict(rho_n=spearmanr(sc[ins], n[ins])[0], rho_fg=spearmanr(sc[ins], hi[ins])[0],
                 rho_size=np.mean([spearmanr(sc[ins & (n == c)], size[ins & (n == c)])[0] for c in (1, 2) if (ins & (n == c)).sum() > 30]),
                 rho_sq=spearmanr(sc[ins], px[ins, 1] > 0)[0],
                 size_gen=float(size[n > 0].mean()), size_kept=float(size[m & (n > 0)].mean()),
                 blank_pct=float(100 * np.mean(sc[S["lab_blank"]][:, None] > sc[~S["lab_blank"]][None, :1000])) if S["lab_blank"].sum() > 5 else None)
        # per-type keep ratio
        q["type_keep"] = ((px[m] > 0).mean(0) / np.maximum((px > 0).mean(0), 1e-9)).round(3).tolist()
        rec.append({a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in q.items()})
    out[k] = rec
    print(k)
    for g, q in enumerate(rec):
        print(f"  g{g} rho(score,n) {q['rho_n']:+.2f} rho(score,fg) {q['rho_fg']:+.2f} rho(score,size|n) {q['rho_size']:+.2f} rho(score,sq) {q['rho_sq']:+.2f} "
              f"size gen {q['size_gen']:.1f} kept {q['size_kept']:.1f} | type keep {q['type_keep']} | blank score pct {q['blank_pct'] if q['blank_pct'] is None else round(q['blank_pct'],2)}")
json.dump(out, open("rank.json", "w"), indent=1)
