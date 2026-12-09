"""Where do hallucinations lie? Classifies every final sample that is >= 6 sigma from every mode.
1D (modes 1, 2, 3): between two adjacent modes, or outside [1, 3].
2D (5x5 grid, normalised coordinates): work in grid units u = x * std / 2 (modes at integers -2..2).
  edge      one coordinate within 6 sigma of a grid integer and inside [-2, 2], the other strictly
            between two adjacent integers, both inside [-2, 2]: on the segment joining two
            horizontally or vertically adjacent modes
  cell      both coordinates off-grid but inside the square [-2, 2]^2: inside a cell of 4 modes
            (diagonal or two-axis interpolation)
  outside   beyond the outer modes (any coordinate outside [-2 - 6 sigma, 2 + 6 sigma])
  near_mode both coordinates within 6 sigma of the same mode per axis, but >= 6 sigma in Euclidean
            distance (the corners of the 6 sigma box, 6 to 8.5 sigma): tails of a mode, not interpolation
"""
import numpy as np


def where_1d(x, modes, sigma):
    x = np.asarray(x).reshape(-1)
    m = np.sort(np.asarray(modes).reshape(-1))
    d = np.abs(x[:, None] - m[None]).min(1)
    h = ~(d < 6 * sigma)
    xh = x[h]
    between = ((xh > m[0]) & (xh < m[-1])).sum()
    pairs = {f"{m[i]:g}-{m[i + 1]:g}": int(((xh > m[i]) & (xh < m[i + 1])).sum()) for i in range(len(m) - 1)}
    return dict(n=len(x), n_hall=int(h.sum()), between=int(between), outside=int(h.sum() - between), pairs=pairs), h


def where_2d(x, modes, sigma):
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(modes, dtype=np.float64)
    d = np.sqrt(((x[:, None] - m[None]) ** 2).sum(-1)).min(1)
    h = ~(d < 6 * sigma)
    unit = np.abs(m).max() / 2  # normalised distance between adjacent modes / 1
    u = x[h] / unit
    tol = 6 * sigma / unit
    on = np.abs(u - np.round(u)) < tol  # coordinate locked to a grid line
    inside = np.all(np.abs(u) <= 2 + tol, axis=1)
    edge = inside & (on.sum(1) == 1)
    cell = inside & (on.sum(1) == 0)
    return dict(n=len(x), n_hall=int(h.sum()), edge=int(edge.sum()), cell=int(cell.sum()),
                outside=int((~inside).sum()), near_mode=int((inside & (on.sum(1) == 2)).sum())), h
