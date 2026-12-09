"""Label-free selection rules for the Shapes recursion (keep `keep` of n generated samples).

Every rule sees only the images X, the post-hoc scores (spread or hal, and their per-pixel maps) and simple image
statistics computed here. None calls labels.py.

Image statistics (threshold 128 on uint8, deliberately not the labeller's 180):
  fg     foreground pixel count
  ncc    connected components (8-connectivity) with area >= MIN_AREA; the shape-count proxy
  ncc_s  ncc capped at 3 (strata 0, 1, 2, 3+)
A shape in the training data covers about 65-130 px, so a component below MIN_AREA = 15 px is speckle.
"""
import cv2
import numpy as np

THR, MIN_AREA = 128, 15
TRAIN_STRATA = None  # filled lazily: proxy-stratum shares of the training set


def image_stats(X):
    fg = (X > THR).reshape(len(X), -1).sum(1)
    ncc = np.zeros(len(X), int)
    for i, im in enumerate(X):
        n, _, st, _ = cv2.connectedComponentsWithStats((im > THR).astype(np.uint8), connectivity=8)
        ncc[i] = int((st[1:, cv2.CC_STAT_AREA] >= MIN_AREA).sum())
    return dict(fg=fg, ncc=ncc, ncc_s=np.minimum(ncc, 3))


def train_strata(path):
    global TRAIN_STRATA
    if TRAIN_STRATA is None:
        st = image_stats(np.load(path)["X"])
        TRAIN_STRATA = np.bincount(st["ncc_s"], minlength=4) / len(st["ncc_s"])
    return TRAIN_STRATA


def lowest(score, keep, mask=None):
    """Indices of the `keep` lowest scores, taking masked-in items first."""
    if mask is None:
        return np.argsort(score, kind="stable")[:keep]
    order = np.lexsort((score, ~mask))  # masked-in (False for ~mask) first, then by score
    return order[:keep]


def stratified(score, strata, keep, target, fill_mask=None):
    """Keep round(keep * target[s]) of the lowest scores in each stratum s; shortfalls are filled by the lowest
    remaining scores overall (from fill_mask first, if given). target: shares per stratum (sum 1)."""
    quota = np.floor(keep * np.asarray(target, float)).astype(int)
    quota[np.argmax(target)] += keep - quota.sum()
    idx = []
    for s, q in enumerate(quota):
        members = np.where(strata == s)[0]
        idx.extend(members[np.argsort(score[members], kind="stable")[:q]])
    idx = np.array(idx, int)
    if len(idx) < keep:
        rest = np.setdiff1d(np.arange(len(score)), idx)
        first = np.zeros(len(rest), bool) if fill_mask is None else ~fill_mask[rest]
        idx = np.concatenate([idx, rest[np.lexsort((score[rest], first))][:keep - len(idx)]])
    return idx


def rank(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r / len(a)


def residual(score, fg):
    """score minus its least-squares fit on log(1 + fg) (quadratic); removes the area trend of the score."""
    x = np.log1p(fg)
    c = np.polyfit(x, score, 2)
    return score - np.polyval(c, x)


def masked_mean(m, X):
    """Mean of a per-pixel map over the foreground (dilated by 2 px); background mean for blank images."""
    fgm = (X > THR).astype(np.uint8)
    out = np.empty(len(X))
    k = np.ones((5, 5), np.uint8)
    for i in range(len(X)):
        msk = cv2.dilate(fgm[i], k) > 0
        out[i] = m[i][msk].mean() if msk.any() else m[i].mean()
    return out


def select(rule, S, st, keep, train_path, rng=None):
    """rule: name; S: dict-like with the base score under 'score' (spread or hal), its map under 'map', X, and
    'hal' for rank averaging. st: image_stats(X)."""
    sc, n = S["score"], len(S["score"])
    gen_share = np.bincount(st["ncc_s"], minlength=4) / n
    tr = train_strata(train_path)
    nonblank = st["ncc"] > 0
    if rule == "random":
        return (rng or np.random.default_rng(0)).choice(n, keep, replace=False)
    if rule == "base":
        return lowest(sc, keep)
    if rule == "per_fg":            # score per foreground pixel
        return lowest(sc / np.maximum(st["fg"], 20), keep)
    if rule == "per_cc":            # score per shape proxy
        return lowest(sc / np.maximum(st["ncc"], 1), keep)
    if rule == "fg_masked":         # mean of the per-pixel map over the dilated foreground
        return lowest(S["fgm"], keep)
    if rule == "resid_fg":          # score with its area trend removed
        return lowest(residual(sc, st["fg"]), keep)
    if rule == "reject_blank":      # drop images with no component first, then base
        return lowest(sc, keep, nonblank)
    if rule == "strat_gen":         # stratum shares as generated
        return stratified(sc, st["ncc_s"], keep, gen_share)
    if rule == "strat_gen_nb":      # as generated, but with the empty stratum given zero quota
        t = gen_share.copy(); t[0] = 0; t /= t.sum()
        return stratified(sc, st["ncc_s"], keep, t)
    if rule == "strat_train":       # stratum shares of the training set (no empty images there)
        return stratified(sc, st["ncc_s"], keep, tr)
    if rule == "strat_train_nb":    # training shares, and the shortfall filled from non-empty images first
        return stratified(sc, st["ncc_s"], keep, tr, nonblank)
    if rule == "strat_mix":         # halfway between generated (blanks dropped) and training shares
        t = gen_share.copy(); t[0] = 0; t /= t.sum(); t = 0.5 * t + 0.5 * tr
        return stratified(sc, st["ncc_s"], keep, t / t.sum())
    if rule == "rankavg_hal":       # mean rank of base score and Hal(x)
        return lowest(rank(sc) + rank(S["hal"]), keep)
    if rule == "rankavg_hal_strat":
        return stratified(rank(sc) + rank(S["hal"]), st["ncc_s"], keep, np.r_[0, gen_share[1:]] / gen_share[1:].sum())
    if rule == "resid_strat_nb":    # area-detrended score inside blank-free generated strata
        t = gen_share.copy(); t[0] = 0; t /= t.sum()
        return stratified(residual(sc, st["fg"]), st["ncc_s"], keep, t)
    raise ValueError(rule)


RULES = ["random", "base", "per_fg", "per_cc", "fg_masked", "resid_fg", "reject_blank", "strat_gen", "strat_gen_nb",
         "strat_train", "strat_train_nb", "strat_mix", "rankavg_hal", "rankavg_hal_strat", "resid_strat_nb"]
