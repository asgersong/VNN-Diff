"""Per-layer attribution of the output uncertainty of a SIMPLE SHAPES VNN, post hoc.

Each final image is forward-noised to t in TS (fresh noise per t, D draws). At each (x_t, t), for each noise group g
(each Noisy layer when the model has at most 16, else each block: input_blocks.i, middle_block, output_blocks.i,
time_embed), K passes are run with only group g live (every other Noisy layer returns its mean), and the per-pixel
std of the clamped x0 across the passes is recorded. Plus the same with every layer live ("all"). Maps are averaged
over t and draws, so each image gets one 64x64 map per group: the output uncertainty that the noise in that group
produces on its own, in image space.

Usage: python shapes_attr.py <model.pt> <samples.npz> <out.npz> [max_hall] [n_normal] [K] [D] [batch]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/layer_unc")
import labels  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion, u3  # noqa: E402
from shapes_layers import load_model  # noqa: E402

TS = (700, 740, 780, 820)


def groups(model):
    noisy = [(n.replace("net.", ""), m) for n, m in model.named_modules() if type(m).__name__ == "Noisy"]
    if len(noisy) <= 16:
        return [n for n, _ in noisy], [[m] for _, m in noisy]
    key = lambda n: ".".join(n.split(".")[:2]) if n.split(".")[0] in ("input_blocks", "output_blocks") else n.split(".")[0]
    names = list(dict.fromkeys(key(n) for n, _ in noisy))
    return names, [[m for n, m in noisy if key(n) == g] for g in names]


@torch.no_grad()
def batch_maps(model, gnames, gmods, diff, X, K, D, gen):
    x0 = torch.as_tensor(X, dtype=torch.float32, device=diff.device)[:, None] / 255.0 * 2 - 1
    n = len(x0)
    allm = [m for g in gmods for m in g]
    acc = torch.zeros(len(gmods) + 1, n, 64, 64, device=diff.device)
    for _ in range(D):
        for t in TS:
            tt = torch.full((n,), t, device=x0.device, dtype=torch.long)
            ab = diff.s["alpha_bar"][tt]
            xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=gen, device=x0.device)
            f = lambda: ((xt - u3((1 - ab).sqrt()) * model(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)[:, 0]
            for gi in range(len(gmods) + 1):
                for m in allm:
                    m.live = gi == len(gmods)
                if gi < len(gmods):
                    for m in gmods[gi]:
                        m.live = True
                acc[gi] += torch.stack([f() for _ in range(K)]).std(0)
    for m in allm:
        m.live = True
    return (acc / (D * len(TS))).half().cpu().numpy()


def main():
    pt, smp, out_path = sys.argv[1:4]
    max_hall = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    n_normal = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    K = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    D = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    batch = int(sys.argv[8]) if len(sys.argv) > 8 else 50
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.28")))
    diff = GaussianDiffusion(1000, device)
    model, lv, noise = load_model(pt, device)
    gnames, gmods = groups(model)
    X = np.load(smp)["X"]
    lab = labels.label(X)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([np.where(lab["hall"])[0][:max_hall], rng.permutation(np.where(~lab["hall"])[0])[:n_normal]]))
    X = X[idx]
    lab = labels.label(X)
    torch.manual_seed(1)
    gen = torch.Generator(device=device).manual_seed(30_000)
    M = []
    for i in range(0, len(X), batch):
        M.append(batch_maps(model, gnames, gmods, diff, X[i:i + batch], K, D, gen))
        print(f"attr {i + M[-1].shape[1]}/{len(X)}", flush=True)
    M = np.concatenate(M, 1)  # groups+1, N, 64, 64
    np.savez_compressed(out_path, X=X, idx=idx, maps=M, groups=np.array(gnames + ["all"]),
                        **{f"lab_{k}": v for k, v in lab.items()})
    h = lab["hall"]
    for g, nm in enumerate(gnames + ["all"]):
        print(f"  {nm:40s} AUROC {pm.auroc(M[g].reshape(len(X), -1).astype(np.float32).mean(1), h):.3f}")


if __name__ == "__main__":
    main()
