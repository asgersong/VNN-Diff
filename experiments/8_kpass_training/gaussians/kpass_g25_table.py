"""Table of the Gaussian25 K-pass runs (kpass_g25.py) against the one-pass runs of exp_g25_prior.py on
the same seeds (report Table 6).
Per run, each number is the mean over the two sampling seeds (100, 101) of spread_halluc.py (16 passes, 30,000 samples).
Window t < 8, the key present in both the one-pass files and the K-pass files.
Usage: python kpass_g25_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np

HERE = layout.workdir("param_study")
ARMS = [("one-pass", "e_g25_prior/spread/g25_vnn_eps_hybrid_kl0.01_sp0.3_s{s}{e}.json"),
        ("K = 1", "e_g25_kpass/spread/g25_kpass1_s{s}{e}.json"),
        ("K = 3", "e_g25_kpass/spread/g25_kpass3_s{s}{e}.json"),
        ("K = 8", "e_g25_kpass/spread/g25_kpass8_s{s}{e}.json"),
        ("K = 1, fresh seeds (A40)", layout.RESULTS + "/overnight/g25k_fresh/spread/g25_kpass1_s{s}{e}.json"),
        ("K = 8, fresh seeds (A40)", layout.RESULTS + "/overnight/g25k_fresh/spread/g25_kpass8_s{s}{e}.json")]
W = "t<8"


def run(p):
    d = json.load(open(p))
    rs = list(d["runs"].values())
    f = lambda g: float(np.mean([g(r) for r in rs]))
    return dict(hall=f(lambda r: 100 * r["metrics"]["hall"]), kld=f(lambda r: r["metrics"]["kld"]),
                modes=f(lambda r: r["metrics"]["modes_covered"]),
                spread=f(lambda r: r["scores"][f"x0_spread|{W}"]["auroc"]),
                hal=f(lambda r: r["scores"][f"aithal_x0|{W}"]["auroc"]),
                size=f(lambda r: r["scores"][f"x0_spread|{W}"]["median_in"]))


def ms(v, fmt):
    return "" if not v else (fmt.format(v[0]) if len(v) == 1 else f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v, ddof=1))}")


out, lines = {}, []
for ep, e in (("10,000", ""), ("3,000", "_e3000")):
    lines += [f"  Epoch {ep}:", "",
              "  | training | seeds | halluc., % | histogram KL | modes | spread in support (median) | Hal AUROC | spread AUROC by seed | spread AUROC |",
              "  |---|---|---|---|---|---|---|---|---|"]
    for lab, pat in ARMS:
        rs = {s: run(os.path.join(HERE, "results", pat.format(s=s, e=e))) for s in ((3, 4) if "fresh" in lab else range(3))
              if os.path.exists(os.path.join(HERE, "results", pat.format(s=s, e=e)))}
        out[f"{lab} e{ep}"] = rs
        g = lambda k: [r[k] for r in rs.values()]
        lines.append(f"  | {lab} | {','.join(map(str, rs)) or 'none yet'} | {ms(g('hall'), '{:.3f}')} | {ms(g('kld'), '{:.3f}')} | "
                     f"{ms(g('modes'), '{:.0f}')} | {ms(g('size'), '{:.4f}')} | {ms(g('hal'), '{:.3f}')} | "
                     f"{', '.join(f'{v:.3f}' for v in g('spread'))} | {ms(g('spread'), '{:.3f}')} |")
    lines.append("")
json.dump(out, open(os.path.join(HERE, "results", "e_g25_kpass", "kpass_g25_table.json"), "w"), indent=1)
tab = "\n".join(lines)
print(tab)

