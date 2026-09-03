import torch
import torch.nn as nn
from contextlib import contextmanager

from vnn.variational import VariationalLinear

try:
    from ..functions import get_timestep_embedding
    from ..modules import Sequential
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from ddpm_torch.functions import get_timestep_embedding
    from ddpm_torch.modules import Sequential

DEFAULT_NORMALIZER = nn.LayerNorm
DEFAULT_NONLINEARITY = nn.LeakyReLU(negative_slope=0.02, inplace=True)


@contextmanager
def sigma_off(module):
    # noise-free pass: make every VariationalLinear add zero noise by switching it
    # to global_std_mode="replace" (forward() then uses VariationalBase.GLOBAL_STD,
    # which must be 0); restores the per-layer mode on exit
    from vnn.variational import VariationalBase
    assert VariationalBase.GLOBAL_STD == 0
    layers = [m for m in module.modules() if isinstance(m, VariationalLinear)]
    saved = [m.global_std_mode for m in layers]
    for m in layers:
        m.global_std_mode = "replace"
    try:
        yield module
    finally:
        for m, mode in zip(layers, saved):
            m.global_std_mode = mode


class TemporalLayer(nn.Module):
    normalize = DEFAULT_NORMALIZER
    nonlinearity = DEFAULT_NONLINEARITY

    def __init__(self, in_features, out_features, temporal_features):
        super(TemporalLayer, self).__init__()
        self.norm1 = self.normalize(in_features)
        self.fc1 = VariationalLinear(in_features, out_features, bias=False)
        self.norm2 = self.normalize(out_features)
        self.fc2 = VariationalLinear(out_features, out_features, bias=False)
        self.enc = VariationalLinear(temporal_features, out_features)

        self.skip = nn.Identity() if in_features == out_features else VariationalLinear(in_features, out_features, bias=False)

    def forward(self, x, t_emb):
        out = self.fc1(self.nonlinearity(self.norm1(x)))
        out += self.enc(t_emb)
        out = self.fc2(self.nonlinearity(self.norm2(out)))
        skip = self.skip(x)
        return out + skip


class Decoder(nn.Module):
    normalize = DEFAULT_NORMALIZER
    nonlinearity = DEFAULT_NONLINEARITY

    def __init__(self, in_features, mid_features, num_temporal_layers):
        super(Decoder, self).__init__()

        self.in_fc = VariationalLinear(in_features, mid_features, bias=False)
        self.temp_fc = Sequential(*([TemporalLayer(
            mid_features, mid_features, mid_features), ] * num_temporal_layers))
        self.out_norm = self.normalize(mid_features)
        self.out_fc = VariationalLinear(mid_features, in_features)
        self.t_proj = nn.Sequential(
            VariationalLinear(mid_features, mid_features),
            self.nonlinearity)
        self.mid_features = mid_features

    def forward(self, x, t):
        t_emb = get_timestep_embedding(t, self.mid_features)
        t_emb = self.t_proj(t_emb)
        out = self.in_fc(x)
        out = self.temp_fc(out, t_emb=t_emb)
        out = self.out_fc(self.out_norm(out))
        return out
    
    def get_features(self, x, t):
        t_emb = get_timestep_embedding(t, self.mid_features)
        t_emb = self.t_proj(t_emb)
        out = self.in_fc(x)
        out = self.temp_fc(out, t_emb=t_emb)
        return out



if __name__ == "__main__":
    model = Decoder(2, 128, 2)
    print(model, flush=True)
    out = model(torch.randn(16, 2), t=torch.randint(1000, size=(16, )))
    print(out.shape)
