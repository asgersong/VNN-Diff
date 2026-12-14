"""Table of the Gaussian25 K-pass runs (kpass_g25.py) against the B2 one-pass runs on the same seeds, and the ledger
block B5 of the results ledger (inserted before "## C." or replaced in place).
Per run, each number is the mean over the two sampling seeds (100, 101) of spread_halluc.py (16 passes, 30,000 samples).
Window t < 8, the key present in both the B2 files and the K-pass files.
Usage: python kpass_g25_table.py ["<reading>"] ["<still running>"]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys, time
import numpy as np

HERE = layout.workdir("param_study")
R = os.environ.get("VNNDIFF_LEDGER")  # a copy of the results ledger to update in place; unset: print the block only
ARMS = [("one-pass (B2)", "e_g25_prior/spread/g25_vnn_eps_hybrid_kl0.01_sp0.3_s{s}{e}.json"),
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

reading = sys.argv[1].strip() if len(sys.argv) > 1 else ""
running = sys.argv[2].strip() if len(sys.argv) > 2 else ""
now = time.strftime("%H:%M UTC on %d December", time.gmtime())
head = "### B5. K-pass training on the Gaussian grid (added on 12 December"
blk = f"""{head}, updated {now}{', provisional' if running else ''})

- Recipe of B2 (`exp_g25_prior.py`, setting `_kl0.01_sp0.3`: epsilon prediction, learned variance with the hybrid
  loss, prior KL 0.01 with prior std 0.3 on the trunk activations, T = 1000, 100k points, batch 10k, 10,000 epochs),
  trained with the loss on the mean of K passes as on SIMPLE SHAPES (report Eq. eq:loss_k, C10): every noisy point
  goes through the network K times with independent trunk noise, the error and L_vb are taken on the mean of the K
  outputs, the prior term over the activations of all passes, no term on the spread. K = 1, 3 and 8 on seeds 0 to 2
  (1080 Ti, `experiments/8_kpass_training/gaussians/kpass_g25.py`, results `param_study/results/e_g25_kpass/`). K = 1 repeats the B2
  training (identical to all printed digits over three epochs). Sampling and scoring use one pass per step and do not
  depend on K (`spread_halluc.py`, 16 passes, 30,000 samples, sampling seeds 100 and 101, window t < 8, each number
  the mean over the two sampling seeds). The one-pass rows are the B2 runs of the same seeds. The rows "fresh seeds"
  are seeds 3 and 4 for K = 1 and 8, trained on A40s with TF32 off (same code, `overnight/g25k_fresh/`), and are
  not pooled with the 1080 Ti rows.
- Unlike the Shapes UNet the network has no path around the noise, so the spread reaches the output. Expectation
  written down before the runs: averaging K passes before the loss divides the penalty on the spread by K (report
  Eq. eq:decomp), so the spread should grow with K. Whether detection gains was left open.
- Table from `experiments/8_kpass_training/gaussians/kpass_g25_table.py` (json `results/e_g25_kpass/kpass_g25_table.json`).

{tab}
{('- Reading: ' + reading + chr(10)) if reading else ''}{('- Still running: ' + running + chr(10)) if running else ''}
"""
print(blk)
if not R:
    sys.exit(0)
s = open(R).read()
if head in s:
    i = s.index(head); j = s.index("\n## C.", i)
    s = s[:i] + blk + s[j + 1:]
else:
    j = s.index("## C. VNN on images")
    s = s[:j] + blk + "\n" + s[j:]
open(R, "w").write(s)
