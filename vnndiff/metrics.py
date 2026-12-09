"""Aithal et al. (arXiv 2406.09358) hallucination detection, as the paper reports it.

Hal(x) (Eq. 4) is the variance over time of the predicted x0 within a timestep window,
population variance (ddof=0), averaged over coordinates or pixels. The paper reports
detection as a pair, % of hallucinations removed / % of in-support samples kept, at a
threshold it does not state. We give that pair at 95% kept and at the Youden-optimal
threshold, with AUROC alongside.

Windows are inclusive timestep ranges in the model's own T (1000 unless noted):
  gaussian1d  last 15 steps, t = 0..14              (Sec. 5.2, App. A.1)
  gaussian2d  t = 0..8                              (App. A.1; Sec. 5.2 says "last 20")
  shapes      t = 700..850 of T = 1000, reverse run (Sec. 5.2)
  mnist       10 steps in t = 100..150, post hoc    (App. A.3; released code uses 200..250)
"""
import numpy as np
from scipy.stats import rankdata

WINDOWS = {"gaussian1d": (0, 14), "gaussian8": (0, 8), "gaussian25": (0, 8), "shapes": (700, 850), "mnist": (100, 150)}


def hal_score(x0_traj):
    """x0_traj: (steps, n, ...) predicted x0 over the window. Returns (n,) Hal(x)."""
    v = np.var(np.asarray(x0_traj, dtype=np.float64), axis=0)
    return v.reshape(v.shape[0], -1).mean(1)


def auroc(score, label):
    r = rankdata(score)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def removed_kept(score, label, thr):
    """Flag score > thr. Returns (% hallucinations removed, % in-support kept)."""
    flag = score > thr
    return 100 * float(flag[label].mean()), 100 * float((~flag[~label]).mean())


def at_keep(score, label, keep=0.95):
    """Threshold that keeps the fraction `keep` of in-support samples."""
    thr = float(np.quantile(score[~label], keep))
    return (thr, *removed_kept(score, label, thr))


def youden(score, label):
    """Threshold maximising removed + kept (Youden's J)."""
    s = np.sort(np.unique(score))
    cand = np.concatenate([[s[0] - 1], (s[:-1] + s[1:]) / 2]) if len(s) > 1 else s
    if len(cand) > 2000:
        cand = np.quantile(score, np.linspace(0, 1, 2001))
    best = max(cand, key=lambda t: sum(removed_kept(score, label, t)))
    return (float(best), *removed_kept(score, label, best))


def report(score, label):
    """Every detection number for one score, as stored in the spread JSONs."""
    score = np.where(np.isfinite(score), score, np.inf)
    r = dict(auroc=auroc(score, label),
             mean_hall=float(score[label].mean()) if label.any() else None, mean_in=float(score[~label].mean()),
             median_hall=float(np.median(score[label])) if label.any() else None,
             median_in=float(np.median(score[~label])))
    if label.any() and (~label).any():
        for name, (thr, rem, kept) in (("keep95", at_keep(score, label)), ("youden", youden(score, label))):
            r[name] = dict(thr=thr, removed=rem, kept=kept)
    return r
