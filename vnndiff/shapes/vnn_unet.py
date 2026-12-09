"""VNN version of the authors' SIMPLE SHAPES UNet.

Built from unets.UNet by wrapping every Conv1d (attention), Conv2d, ConvTranspose2d and Linear in the trunk as an activation-noise
layer, a = m(h) + s(h) * xi with xi ~ N(0, I) drawn on every forward pass. This is the same
construction as vnn.variational.VariationalConvolution / VariationalLinear and as
vnndiff/gaussians/vnn_model.py: `means` is the original layer with the UNet's own init (including
its zero-initialised output convs), `stds` is a second layer of the same shape with PyTorch's
default init. The final output conv stays deterministic, as the toy VNN's output layer does.
noise="middle" wraps only the bottleneck (middle_block, two ResBlocks and an attention block),
where the paper (Sec. 4.4) places the interpolation; noise="all" wraps the whole trunk; noise="dec" wraps the
decoder blocks at 16x16 and 32x32 (output_blocks 3-10). The decoder reads the bottleneck very weakly (10% noise there moves
the output by 1e-6 rms on det_s0), while these blocks pass it on at 1e-4 to 1e-3. noise="dec16" wraps only the 16x16
decoder blocks (output_blocks 3-6).

learned_var=True gives the output conv a second channel v, the variance head. It uses
Improved DDPM's interpolation, log var = frac log beta_t + (1 - frac) log beta~_t with
frac = (v + 1) / 2, which carries over to the 250-step respaced sampler. (The toy VNN uses
a log-ratio to beta~_t instead, which is tied to the training T.)

prior_kl: mean per-unit KL(N(m, s^2) || N(0, sp^2)) over the trunk activations, keeping only
the scale part, as param_study's prior_mode="std".
"""
import copy

import torch
import torch.nn as nn

import unets


class Noisy(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.means = layer
        self.stds = copy.deepcopy(layer)
        self.stds.reset_parameters()
        self.live = True
        self.acts = None  # list to record (m, s) for the prior KL

    def forward(self, x, *a, **k):
        m = self.means(x, *a, **k)
        if not self.live:
            return m
        s = self.stds(x, *a, **k)
        if self.acts is not None:
            self.acts.append((m, s))
        return m + s * torch.randn_like(m)


class VNNUNet(nn.Module):
    def __init__(self, learned_var=True, noise="all"):
        super().__init__()
        self.learned_var = learned_var
        self.net = unets.UNet(image_size=64, in_channels=1, out_channels=2 if learned_var else 1)
        out_conv = self.net.out[-1]
        parts = {"all": [self.net], "middle": [self.net.middle_block], "dec": list(self.net.output_blocks[3:11]),
                 "dec16": list(self.net.output_blocks[3:7])}
        if noise not in parts:
            raise ValueError(noise)
        for part in parts[noise]:
            self._wrap(part, skip=out_conv)

    def _wrap(self, module, skip):
        for name, child in module.named_children():
            if child is skip:
                continue
            if isinstance(child, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                setattr(module, name, Noisy(child))
            else:
                self._wrap(child, skip)

    def noisy(self):
        return [m for m in self.modules() if isinstance(m, Noisy)]

    def set_live(self, live):
        for m in self.noisy():
            m.live = live

    def record(self, on):
        acts = [] if on else None
        for m in self.noisy():
            m.acts = acts
        return acts

    def prior_kl(self, acts, prior_std, eps=1e-8):
        sp2 = prior_std ** 2
        tot, n, sabs = 0.0, 0, 0.0
        for _, s in acts:
            s2 = s ** 2 + eps
            kl = 0.5 * (s2 / sp2 - 1.0 - torch.log(s2 / sp2))
            tot, n = tot + kl.sum(), n + kl.numel()
            sabs += float(s.detach().abs().sum())
        return tot / n, sabs / n

    def forward(self, x, t, y=None):
        return self.net(x, t, y=y)
