"""Sample-quality metrics for MNIST, as the authors' evaluate_mnist: features from their pretrained
LeNet-5 (84-d penultimate layer, inputs normalised to [-1, 1]), FID against the 60k training
images, precision (k = 4) and recall (k = 5) from the fld package, and the LeNet's accuracy on
the generated images against their conditioning labels.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os

import numpy as np
import torch
import torch.nn as nn
from fld.metrics.FID import FID
import fld.metrics.PrecisionRecall as fld_pr
from fld.metrics.PrecisionRecall import PrecisionRecall

fld_pr.BATCH_SIZE = 1000  # fld's 10k-row distance blocks (x2 for its comparison copy) need ~6 GB against 60-80k; same result

HERE = layout.workdir("mnist_study")


class LeNet5(nn.Module):  # train_mnist_lenet.py
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def get_outputs(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.fc1(x.view(-1, 16 * 4 * 4)))
        feat = torch.relu(self.fc2(x))
        return feat, self.fc3(feat)


_lenet, _train_feat = {}, {}


def lenet(device):
    if device not in _lenet:
        m = LeNet5().to(device)
        m.load_state_dict(torch.load(os.path.join(layout.ROOT, "vnndiff", "mnist", "assets", "mnist_lenet5.pth"), map_location=device))
        _lenet[device] = m.eval()
    return _lenet[device]


@torch.no_grad()
def features(X, device, batch=2000):
    m, feats, preds = lenet(device), [], []
    for i in range(0, len(X), batch):
        x = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)[:, None] / 255.0 * 2 - 1
        f, logits = m.get_outputs(x)
        feats.append(f.cpu())
        preds.append(logits.argmax(1).cpu())
    return torch.cat(feats), torch.cat(preds).numpy()


def evaluate(X, Y, real_X, device="cuda:0"):
    if "train" not in _train_feat:
        _train_feat["train"] = features(real_X, device)[0]
    tr = _train_feat["train"]
    gf, pred = features(X, device)
    torch.cuda.empty_cache()
    return dict(n=int(len(X)), fid=float(FID().compute_metric(tr, None, gf)),
                precision=float(PrecisionRecall(mode="Precision").compute_metric(tr, None, gf)),
                recall=float(PrecisionRecall(mode="Recall", num_neighbors=5).compute_metric(tr, None, gf)),
                lenet_acc=float((pred == np.asarray(Y)).mean()))
