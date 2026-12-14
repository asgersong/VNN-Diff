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

## Layout

| folder | content |
|---|---|
| `vnndiff/` | Library code. `metrics.py` (the hallucination metric and detection scores), `layout.py` (where files are), and one folder per dataset: `gaussians/`, `shapes/`, `mnist/`. |
| `experiments/` | One folder per part of the report, `1_reproduction` to `8_kpass_training`, and `side_studies`. |
| `analysis/` | Tables and figures of the report, built from the result files. |
| `results/` | Small result files (JSON) of the runs. Checkpoints, samples and training data are not in the repository. |
| `tests/` | Checks of the library, three of which run without a GPU. |
| `external/` | The two code bases this work builds on: the authors' code (`diffusion-model-hallucination`) and the VNN layers (`variational-nn-pytorch`). |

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
