"""Redraw the figures from the result files and copy them to one folder (default results/figures).
Figures are drawn by analysis/figures/paper_style.py and make_figures.py (png + vector pdf). Others are copied as they are.
Writes figures/README.md listing every figure, what it shows and where it comes from.  Usage: python export_figures.py [dest]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("analysis/figures")
import os
import shutil
import subprocess
import sys
import time

RES = os.path.dirname(layout.workdir("report_handover"))
DEST = sys.argv[1] if len(sys.argv) > 1 else layout.workdir("figures")
SU, MECH, OV = f"{RES}/supervisor_update", f"{RES}/overnight/blank_mitigation/mechanism", f"{RES}/overnight"
DRAFT = "draft from an earlier write-up, png only, not restyled. Ask for a redraw if it goes into the report"
os.makedirs(DEST, exist_ok=True)
for script in ("paper_style.py", "make_figures.py"):
    subprocess.run([sys.executable, layout.script(script)], cwd=SU, check=True, stdout=subprocess.DEVNULL)
for script in ("fig_training_curves.py", "fig_energy_spread.py"):
    subprocess.run([sys.executable, script], cwd=f"{RES}/report_handover", check=True, stdout=subprocess.DEVNULL)

# name in the report, source file (without extension), extensions, what it shows, status
FIGS = [
    ("fig9_all", f"{SU}/figs/paper_fig9_vnn", ("pdf", "png"),
     "Aithal et al. Fig. 9 redrawn with our runs: recursive training on (a) the 2D Gaussian grid, (b) SIMPLE SHAPES, (c) MNIST. "
     "% hallucinated (a, b) or LeNet FID (c) per generation. Solid filled = det, dashed hollow = VNN, blue = VNN spread, "
     "light blue = det spread control, thin grey = the paper's own curves (digitised). Green dotted in (a) only = det "
     "Hal(x) with a 5-step window. Mean over seeds, band ± 1 sd. An arm is drawn to the last generation that at least 3 "
     "seeds reached.",
     "main result figure, current"),
    ("fig9a_gauss", f"{SU}/figs/paper_fig9a_vnn", ("pdf", "png"), "panel (a) alone", "current"),
    ("fig9b_shapes", f"{SU}/figs/paper_fig9b_vnn", ("pdf", "png"),
     "panel (b) alone. Shows our hallucination label only: read with the blank and shape-count tables.", "current"),
    ("fig9b_shapes_hal8", f"{SU}/figs/paper_fig9b_vnn_hal8", ("pdf", "png"),
     "panel (b) with one more arm: det filtered with Hal(x) averaged over 8 noise draws (dotted green, plus markers, "
     "5 seeds). This filter costs 120 network evaluations per sample, as the two spread filters do. Numbers in "
     "ledger D2 and E8. Shows our hallucination label only, and this arm has 61% and 13% empty images on two seeds.",
     "new 10 December, optional replacement for fig9b_shapes"),
    ("fig9c_mnist", f"{SU}/figs/paper_fig9c_vnn", ("pdf", "png"), "panel (c) alone", "current"),
    ("shapes_training_curves", f"{RES}/report_handover/figs/shapes_training_curves", ("pdf", "png"),
     "SIMPLE SHAPES generation-1 training curves, 5.5 x 2.0 in. (a) Noise-prediction error per epoch on the TRAINING "
     "batches (no held-out error was logged per epoch), log axis: epoch mean over 40 batches, one VNN noise draw per "
     "example, not smoothed across epochs. (b) Mean noise scale |s| of the noisy layers per epoch, grey lines at the "
     "prior scales 0.3 (mid, all-layer) and 0.05 (fix_mid). Mean over seeds, band +- 1 sample sd. det solid, VNNs "
     "broken lines. Seeds: det 5, all-layer VNN 3, mid 5, fix_mid 4 in (a) and 5 in (b) (seed 0 has only a rounded "
     "log, too coarse for the error). Numbers in ledger C9 and shapes_training_curves.json.",
     "appendix figure (Q7), current. Replaces image_vnn_loss_curves"),
    ("energy_spread_vs_error", f"{RES}/report_handover/figs/energy_spread_vs_error", ("pdf", "png"),
     "Energy-score training on SIMPLE SHAPES, 5.5 x 2.45 in: does the spread follow the error? At the saved checkpoints "
     "(epochs 25, 50, 75, 100), on 256 validation images in eps space, (a) at t = 200 and (b) at t = 800: solid lines with "
     "filled markers = squared error of the mean of 8 passes, dashed lines with hollow markers = variance across the 8 "
     "passes. Blue = one-pass bottleneck VNN (mid), green = energy score with bottleneck noise, orange = energy score "
     "with decoder noise. Mean of seeds 0 and 1, band from the lower to the higher seed. The log y axis is broken: the "
     "lower strip holds the variance of the one-pass VNN, seven to eight orders of magnitude below its error. Markers are "
     "shifted slightly sideways so that they do not hide each other. The run with the added MSE term is not drawn. "
     "Numbers in ledger G and energy_spread_vs_error.json. The one-pass variance is measured on the 1080 Ti server. A version "
     "exported before 10 December 09:25 UTC showed it near 1e-9, which was TF32 rounding on the A40 GPUs (ledger H3).",
     "figure for Section 7.4 (Q8), current (replaced 10 December 09:25 UTC)"),
    ("kpass_training_curves", f"{RES}/report_handover/figs/kpass_training_curves", ("pdf", "png"),
     "SIMPLE SHAPES bottleneck VNN trained on the mean of K passes (Eq. eq:loss_k), K = 1, 2, 3, 8, 5.5 x 3.45 in. "
     "Six panels per epoch: (a) total loss, (b) squared error of the K-pass mean, (c) L_vb on the mean output, (d) prior "
     "term R, (e) mean noise scale with the prior scale 0.3, (f) variance of the noise prediction over the K passes. "
     "Mean over seeds (K = 1 two seeds, K = 2, 3, 8 five seeds, all with the K-pass code), band from the lowest to the "
     "highest seed. Panels (a) and (c) have a symmetric log axis, linear between -0.01 and 0.01, since L_vb and the total "
     "loss go below zero. Numbers in the results ledger C10 (bullet 'Training curves for K = 1, 2, 3 and 8') and "
     "kpass_training_curves.json.",
     "new 12 December, in the draft as fig:kpass_training (appendix)"),
    ("nodrop_dropout", f"{RES}/report_handover/figs/nodrop_dropout", ("pdf", "png"),
     "SIMPLE SHAPES bottleneck VNN trained on the mean of K passes, K = 1, 3, 8, with the authors' dropout of 0.1 (blue circles, 7/5/5 runs, K = 1 includes the one-pass `vnn_midap`) and without dropout (orange triangles, 3 runs each), 5.5 x 2.1 in. One marker per run, bar = mean. Panels: (a) spread AUROC over 8 passes, (b) Hal(x) AUROC averaged over 8 noise draws (same cost), (c) Hal(x) AUROC with one draw, (d) hallucination rate. (a) to (c) share the y axis 0.79 to 1.0. Numbers in the results ledger C10 (bullet 'Without dropout' and its 8-draw sub-bullet) and nodrop_dropout.json.",
     'new 14 December, in the draft as fig:nodrop (Section sec:kpass)'),
    ("noise_inert", f"{SU}/figs/noise_inert", ("png",),
     "How much the predicted x0 changes (rms) under each perturbation, 48 SIMPLE SHAPES images: a new VNN noise draw, VNN noise "
     "switched off, bottleneck zeroed, and a new forward-noise draw, against the x0 error. Numbers in noise_inert.json.",
     "current, png only (drawn by experiments/5_noise_reach/noise_inert.py, needs the models)"),
    ("shapes_detect_gen1", f"{SU}/figs/shapes_detect_g0", ("pdf", "png"),
     "SIMPLE SHAPES generation 1. Left: hallucination rate per seed. Right: detection AUROC per seed in six columns, "
     "det Hal 1 draw, det Hal mean of 8 draws, det spread control, VNN Hal 1 draw, VNN Hal mean of 8 draws, VNN spread. "
     "The Hal values are the fresh draws of the compute-matched tables in ledger C2 (not the stored single draws), "
     "the spreads are the stored ones. Hollow markers = 15 network evaluations per image, filled = 120.",
     "current (right panel redrawn 9 December, Q9)"),
    ("shapes_spread_maps", f"{SU}/figs/shapes_maps", ("pdf", "png"),
     "Per-pixel spread maps for hallucinated and in-support samples, VNN spread against the det spread control.", "current"),
    ("shapes_recursive_per_seed", f"{SU}/figs/shapes_recursive", ("pdf", "png"),
     "SIMPLE SHAPES recursion per seed and mean (supervisor-update style, det spread control not included).",
     "superseded by fig9b for the report, kept for the per-seed view"),
    ("g25_recursive", f"{SU}/figs/g25_recursive", ("pdf", "png"),
     "Gaussian grid recursion in supervisor-update style.", "superseded by fig9a"),
    ("mnist_recursive", f"{SU}/figs/mnist_recursive", ("pdf", "png"),
     "MNIST recursion in supervisor-update style.", "superseded by fig9c"),
    ("repro_1d_samples", f"{OV}/repro_gauss/fig_1d_samples_traj", ("png",),
     "1D Gaussian, det: sample histogram with hallucinations between the modes, and predicted-x0 trajectories.", DRAFT),
    ("repro_1d_stepfn", f"{OV}/repro_gauss/fig_1d_stepfn", ("png",),
     "1D Gaussian: learned against oracle x0 prediction and score at several t, the smoothed step at the mode midpoints.", DRAFT),
    ("repro_2d_samples", f"{OV}/repro_gauss/fig_2d_samples_traj", ("png",),
     "2D grid, det: samples with hallucinations on the lines between adjacent modes, x0 paths over the last 30 steps.", DRAFT),
    ("repro_shapes_draws", f"{OV}/repro_shapes/fig_draws", ("png",),
     "Shapes, det: Hal(x) detection (keep95, AUROC) against the number of noise draws averaged, with the paper's 95% line.", DRAFT),
    ("repro_shapes_hal_hist", f"{OV}/repro_shapes/fig_hal_hist_avg4", ("png",),
     "Shapes, det: post-hoc Hal(x) histograms, one draw against the mean of 4 draws.", DRAFT),
    ("shapes_examples_hallucinated", f"{OV}/repro_shapes/fig_hallucinated_s0", ("png",), "Shapes, det seed 0: hallucinated samples.", DRAFT),
    ("shapes_examples_normal", f"{OV}/repro_shapes/fig_normal_s0", ("png",), "Shapes, det seed 0: in-support samples.", DRAFT),
    ("gauss_prior_fresh_seeds", f"{RES}/param_study/figures/vb_prior/8_prior_fresh_seeds_10k", ("png",),
     "Gaussian8: spread AUROC on fresh seeds over the prior grid, and per-seed spread against Hal(x) at 3k and 10k epochs.", DRAFT),
    ("gauss25_spread_vs_hal", f"{RES}/param_study/figures/vb_prior/11_g25_spread_vs_aithal", ("png",),
     "Gaussian25: VNN spread AUROC against Hal(x) AUROC per seed at 3k and 10k epochs.", DRAFT),
    ("image_vnn_loss_curves", f"{OV}/vnn_backbones/figs/shapes_loss_curves", ("png",),
     "Shapes: epsilon error, prior term and mean noise scale per epoch for det, all-layer VNN and the two bottleneck VNNs.", DRAFT),
    ("all_layer_vnn_samples", f"{OV}/diag_vnn/out/grid_vnn_s0_hall", ("png",),
     "Shapes: hallucinated samples of the all-layer VNN (grey textured backgrounds, malformed shapes).", DRAFT),
    ("layer_attribution_maps", f"{OV}/layer_unc/figs/sattr_mid_s0_maps", ("png",),
     "Shapes: per-layer attribution maps of the output spread, lighting up the duplicated shape.", DRAFT),
    ("guided_sampling_tradeoff", f"{OV}/unc_guided/figs/g25_tradeoff", ("png",),
     "Gaussian25: hallucination rate against histogram KL and recall for every uncertainty-guided intervention.", DRAFT),
    ("blank_count_dist", f"{MECH}/fig1_count_dist", ("png",),
     "Shape-count distribution per generation for the SIMPLE SHAPES arms (blank-drift analysis).",
     "draft, png only. Describes the original runs (ledger E2). The pattern that VNN models add "
     "blanks when retrained did not hold in 15 one-step retraining runs (E6), and the det spread control drifts too (E7)"),
    ("blank_selection_vs_model", f"{MECH}/fig3_selection_vs_model_step", ("png",),
     "Change in the shape-count mix from the selection step against the retraining step.",
     "draft, png only. Same caveat as blank_count_dist"),
]
rows = []
for name, src, exts, what, status in FIGS:
    found = [e for e in exts if os.path.exists(f"{src}.{e}")]
    if not found:
        print("MISSING", src)
        continue
    for e in found:
        shutil.copy2(f"{src}.{e}", f"{DEST}/{name}.{e}")
    rows.append(f"| `{name}` | {', '.join(exts)} | {what} | {status} | `{os.path.relpath(src, os.path.dirname(RES))}` |")
for extra in ("shapes_training_curves.json", "energy_spread_vs_error.json", "kpass_training_curves.json",
              "nodrop_dropout.json"):
    shutil.copy2(f"{RES}/report_handover/figs/{extra}", f"{DEST}/{extra}")
shutil.copy2(f"{SU}/figs/noise_inert.json", f"{DEST}/noise_inert.json")  # noise_reach_mnist.json is written here directly by noise_reach_mnist.py
open(f"{DEST}/README.md", "w").write(
    "# Figures (generated, do not edit)\n\n"
    f"Exported {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `analysis/export_figures.py`. "
    "These files are redrawn from the result files when results change, so do not edit them here. "
    "Titles and legends are still in supervisor-update style.\n\n"
    "| file | formats | what it shows | status | source (under VNN-Diff/) |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
print("\n".join(sorted(os.listdir(DEST))))
