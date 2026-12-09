"""VNN version of the authors' MNIST ContextUnet, built exactly as vnndiff/shapes/vnn_unet.py builds
the SIMPLE SHAPES one: every Conv2d, ConvTranspose2d and Linear in the trunk (time and context
embeddings included) becomes an activation-noise layer a = m(h) + s(h) * xi, and the final output
conv stays deterministic. No variance head: the authors' sampler uses the fixed sigma_t = sqrt(beta_t).
noise="mid" wraps only up0, the ConvTranspose that expands the 1x1 bottleneck vector to 7x7. On the trained det_s0,
10% noise there moves the output by 1.6e-3 to 4e-3 rms (sensitivity.py), so unlike the SIMPLE SHAPES U-Net the
decoder does read its bottleneck.
prior_kl, record, set_live and noisy are inherited from the SIMPLE SHAPES VNN.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import importlib.util
import os
import sys

import torch.nn as nn

from unet import ContextUnet

# vnndiff/shapes/vnn_unet.py shares this module's name, so load it under its own; it imports
# vnndiff/shapes/unets.py, hence the path entry
_SHAPES = os.path.join(layout.ROOT, "vnndiff", "shapes")
layout.use("vnndiff/shapes", last=True)
_spec = importlib.util.spec_from_file_location("shapes_vnn_unet", os.path.join(_SHAPES, "vnn_unet.py"))
shapes_vnn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shapes_vnn)


class VNNContextUnet(shapes_vnn.VNNUNet):
    def __init__(self, n_feat=256, n_classes=10, noise="all"):
        nn.Module.__init__(self)
        self.learned_var = False
        self.net = ContextUnet(in_channels=1, n_feat=n_feat, n_classes=n_classes)
        if noise not in ("all", "mid"):
            raise ValueError(noise)
        self._wrap(self.net if noise == "all" else self.net.up0, skip=self.net.out[-1])

    def forward(self, x, c, t, context_mask):
        return self.net(x, c, t, context_mask)
