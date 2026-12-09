"""Extension of param_study core without editing it: cfg["means"] selects the 1D mixture means
(paper Sec. 4.1 mode-distance check, means 1, 2, 4). Import after core."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import core

_orig_get_data = core.get_data


def get_data(cfg):
    if cfg.get("dataset") == "gaussian1d" and cfg.get("means"):
        return core.gaussian1d(cfg.get("n_data", 50000), seed=cfg.get("data_seed", cfg["seed"]),
                               means=tuple(cfg["means"]))
    return _orig_get_data(cfg)


core.get_data = get_data
