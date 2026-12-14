# VNN-Diff

Code and results of the R&D report *Uncertainty Estimation in Diffusion Models using Variational Neural
Networks* (Aarhus University, December 2026).

Diffusion models sometimes generate samples outside the support of their training data. Aithal et al.,
"Understanding Hallucinations in Diffusion Models through Mode Interpolation" (arXiv 2406.09358), trace these
hallucinations to mode interpolation and detect them with Hal(x), the variance of the predicted clean sample along the
reverse trajectory. This project asks whether a Variational Neural Network (VNN), whose layers sample their outputs
from a Gaussian with a predicted mean and standard deviation, gives a diffusion model a more useful uncertainty signal.
It reproduces the baseline on 1D and 2D Gaussian mixtures, SIMPLE SHAPES and MNIST, builds VNN versions of the three
denoisers, and compares the spread of the VNN's predictions across repeated passes with Hal(x) and with a
deterministic control that re-noises the input at the same cost. Both are used to detect hallucinated samples and as
filters in recursive training.

## Findings

- The qualitative claims of Aithal et al. reproduce on all four datasets. The 2D window, the SIMPLE SHAPES detection
  recipe and the MNIST FID need caveats (report Section 6.1).
- On the Gaussian data the VNN samples as well as the deterministic model, and its spread detects and filters
  hallucinations as well as Hal(x).
- On images a VNN with noise in the U-Net bottleneck trains as well as the deterministic model, but its spread ranks
  SIMPLE SHAPES hallucinations less well than the deterministic control. At the same cost, Hal(x) averaged over eight
  noise draws is the strongest detector.
- In recursive training the VNN spread filter is ahead of the control only on MNIST, on two seeds. On SIMPLE SHAPES
  nine runs of the VNN spread arm end at the hallucination level of one-draw Hal(x) filtering, with more empty images.
- The analysis points to two conditions for an informative spread. The layer noise must reach the output, and the
  loss must tie the spread to the error. Training with an energy score meets both, and the spread then detects
  hallucinations no better than under standard training. Training on the mean of K passes leaves detection on SIMPLE
  SHAPES unchanged.

Code comments cite sections of our results ledger (for example "ledger C10"), the working record of every number in
the report. The ledger itself is not part of this repository.

## Report tables and figures

| in the report | content | script | result files (under `results/`) |
|---|---|---|---|
| Table 1 | settings per dataset | `vnndiff/` (configs in the training scripts) | |
| Table 2 | reproduction at generation 1 | `experiments/1_reproduction/` | `overnight/repro_gauss/`, `shapes_study/runs/p3/`, `mnist_study/runs/g0/` |
| Table 3 | detection at generation 1 | grid: `experiments/4_recursive_training/gaussians/g25_score.py`, `g25_score_vnn.py`, `g25_tables.py`. SIMPLE SHAPES: `experiments/3_image_vnn_detection/shapes_detect.py`, `score_hal8.py` | `overnight/compare/out/`, `overnight/hal8/out/`, `shapes_study/runs/` |
| Table 4, Figure 1 | recursive training, generation 5 and per generation | `analysis/build_tables.py`, `analysis/export_figures.py` (`fig9_all`) | `tables/recursion_tables.md` (built), the `*_g?.json` files it lists |
| Table 5 | SIMPLE SHAPES VNN trained on the mean of K passes | `experiments/8_kpass_training/shapes/kseries_table.py`, `nodrop_table.py` | `overnight/ktrain/` |
| Figure 2 | with and without dropout | `analysis/fig_nodrop.py` | `overnight/ktrain/nodrop/`, `overnight/ktrain/hal8k/out/` |
| Table 6 | Gaussian grid VNN trained on the mean of K passes | `experiments/8_kpass_training/gaussians/kpass_g25_table.py` | `param_study/results/e_g25_kpass/`, `overnight/g25k_fresh/` |
| Table 7 | outcome against the objectives | summary of the tables above | |
| Figure 3 | training curves of the generation-1 models | `analysis/fig_training_curves.py` | `report_handover/figs/shapes_training_curves.json` |
| Figure 4 | training curves with K passes | `analysis/fig_kpass_curves.py` | `report_handover/figs/kpass_training_curves.json` |

The noise-reach numbers of Section 7.1 come from `experiments/5_noise_reach/`, the energy-score runs of Section 7.5
from `experiments/7_energy_score/`, the restart study of Section 6.5 from `experiments/side_studies/guided_sampling/`
and the empty-image drift of Appendix C from `experiments/6_blank_drift/`.

## Layout

| folder | content |
|---|---|
| `vnndiff/` | Library code. `metrics.py` (the hallucination metric and detection scores), `layout.py` (where files are), and one folder per dataset: `gaussians/`, `shapes/`, `mnist/`. |
| `experiments/` | One folder per part of the report, `1_reproduction` to `8_kpass_training`, and `side_studies`. |
| `analysis/` | Tables and figures of the report, built from the result files. |
| `results/` | Small result files (JSON) of the runs. Checkpoints, samples and training data are not in the repository. |
| `tests/` | Checks of the library, three of which run without a GPU. |
| `external/` | The two code bases this work builds on: the authors' code (`diffusion-model-hallucination`) and the VNN layers (`variational-nn-pytorch`). |

The code of the first phase of the project (June to September 2026, under `src/`) and the earlier branches are kept
as git tags: `phase1-archive`, `archive/shapes`, `archive/vnn-ddpm`, `archive/vnn-ddpm-v2` and `archive/repo-layout`.

## Install

```
conda env create -f environment.yml
conda activate vnn-diff
pip install -e external/variational-nn-pytorch    # the package vnn, used by vnndiff/gaussians/vnn_model.py
pip install -e .                                  # makes vnndiff importable from every script
```

The library folders keep flat module names. A script names the folders it needs with `layout.use(...)` and finds its
inputs and outputs with `layout.workdir(...)`, which points into `results/`. Set the environment variable
`VNNDIFF_RESULTS` to use another folder, for example a disk that holds the checkpoints.

## Data

```
python vnndiff/shapes/data.py                                   # SIMPLE SHAPES, 5000 training and 1000 validation images
MNIST_ROOT=<folder that contains MNIST/raw> python vnndiff/mnist/data.py
```

The Gaussian data are generated on the fly.

The MNIST metrics use a LeNet-5 digit classifier, `vnndiff/mnist/assets/mnist_lenet5.pth` (182 kB). The authors released
no checkpoint, so we trained it with their `supplementary/MNIST/train_mnist_lenet.py`. This is one reason our MNIST FID is
not directly comparable to theirs (report Section 6.1).

## Tests

```
python tests/test_imports.py                                    # imports every library module, CPU
python tests/tests_audit.py                                     # Gaussian library against the authors' code in external/, CPU
python tests/test_improved_ddpm.py <guided-diffusion checkout>  # training loss and sampler against OpenAI's reference code, CPU
python tests/validate.py                                        # trains one Gaussian model, needs a GPU
python tests/smoke_rec.py <out dir> <gpu>                       # short Gaussian recursion, needs a GPU and the stored generation-1 models
```

`test_improved_ddpm.py` needs a checkout of https://github.com/openai/guided-diffusion, passed as its argument.

## Tables and figures

```
python analysis/build_tables.py       # recursive-training tables for the three datasets, written to results/tables/
python analysis/export_figures.py     # collects the report figures in results/figures/
```

`build_tables.py` runs from the JSON files in `results/`. The columns on the number of shapes per image are computed
from the stored samples and stay empty without them. `export_figures.py` needs the stored samples for the example
images. The table scripts of the experiment folders print their tables.

## What needs a GPU

Every script that trains, samples or scores a model uses `cuda:0`. One generation of SIMPLE SHAPES takes about 3 to 6
hours on a GTX 1080 Ti, one generation of MNIST about 3.5 to 5 hours. Set `NVIDIA_TF32_OVERRIDE=0` on Ampere
GPUs such as the A40, since TF32 convolutions swamp the small spread of a one-pass bottleneck VNN. Reading
result files, the tables and the three CPU tests need no GPU. `wandb` is optional and only used when a Gaussian run
asks for it.
