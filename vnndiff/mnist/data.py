"""Write the 60k MNIST training images to data/train.npz (X uint8 n x 28 x 28, Y int64), read from
the local torchvision copy (root: the environment variable MNIST_ROOT, default the home directory, i.e. <root>/MNIST/raw)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os

import numpy as np
from torchvision.datasets import MNIST

HERE = layout.workdir("mnist_study")

if __name__ == "__main__":
    ds = MNIST(os.environ.get("MNIST_ROOT", os.path.expanduser("~")), train=True, download=False)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, "data", "train.npz"), X=ds.data.numpy(), Y=ds.targets.numpy().astype(np.int64))
    print(ds.data.shape, np.bincount(ds.targets.numpy()))
