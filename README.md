# VNN-Diff

Do the activation-noise spreads of a variational neural network (VNN) give a useful uncertainty signal for
hallucinations in diffusion models? The study follows Aithal et al., "Understanding Hallucinations in Diffusion Models
through Mode Interpolation" (arXiv 2406.09358). It reproduces their experiments on Gaussian mixtures, SIMPLE SHAPES and
MNIST, replaces the denoiser by a VNN, and compares the spread of the VNN's predictions with their trajectory-variance
score Hal(x), both for detecting hallucinated samples and as a filter in recursive training.

**Status, 9 December 2026.** The report is due on 12 December 2026 and some runs are still going. The numbers in
`results/` are not final, and the scripts marked *undecided* in the experiment READMEs stay only if the final
report cites their results. This branch is a first version of the repository layout.

## Layout

| folder | content |
|---|---|
| `vnndiff/` | Library code. `metrics.py` (the hallucination metric and detection scores), `layout.py` (where files are), and one folder per dataset: `gaussians/`, `shapes/`, `mnist/`. |
| `experiments/` | One folder per part of the report, `1_reproduction` to `7_energy_score`, and `side_studies`. Each has a README with one line per script. |
| `analysis/` | Tables and figures of the report, built from the result files. |
| `results/` | Small result files (JSON) of the runs. Checkpoints, samples and training data are not in the repository. |
| `docs/` | The project contract. The results ledger, which lists every claim of the report with its numbers and sources, is added with the final numbers. |
| `tests/` | Checks of the library, three of which run without a GPU. |
| `external/` | The two code bases this work builds on: the authors' code (`diffusion-model-hallucination`) and the VNN layers (`variational-nn-pytorch`). |

The code of the first phase of the project (June to September 2026, under `src/`) is in the git history.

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
python analysis/export_figures.py     # redraws the report figures and collects them in results/figures/
```

`build_tables.py` runs from the JSON files in `results/`. The columns on the number of shapes per image are computed
from the stored samples and stay empty without them. `export_figures.py` needs the stored samples for the example
images.

## What needs a GPU

Every script that trains, samples or scores a model uses `cuda:0`. One generation of SIMPLE SHAPES takes about 3 to 6
hours on a GTX 1080 Ti, one generation of MNIST about 3.5 to 5 hours. Reading result files, the tables and the three
CPU tests need no GPU. `wandb` is optional and only used when a Gaussian run asks for it.
