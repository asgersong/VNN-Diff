"""Digitise Fig 9a/b/c and Fig 16 line plots from the vector PDF of
Aithal et al. (arXiv 2406.09358).

Method: export the page with `pdftocairo -svg`, then within each axes use the
matplotlib data-space path coordinates (gridlines and series polylines share
one transform per axes). The y-axis is calibrated by a least-squares linear fit
of the white horizontal gridline positions against their tick labels (labels
read from the rendered page). Series points are the polyline vertices.

Usage: python3 -I digitise_paper.py PAPER.pdf OUT.json
"""
import json
import re
import subprocess
import sys
import tempfile
import os

GREEN = "rgb(0.784302%, 61.959839%, 45.097351%)"   # Trajectory Variance Filtering
ORANGE = "rgb(83.528137%, 36.862183%, 0%)"         # Random Filtering
WHITE = "rgb(100%, 100%, 100%)"

# page -> list of (key, y tick labels, bottom-to-top), in SVG drawing order
AXES = {
    10: [("fig9b", [5, 10, 15, 20]),
         ("fig9c", [10, 20, 30]),
         ("fig9a", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])],
    18: [("fig16_fid", [10, 20, 30]),
         ("fig16_precision", [0.650, 0.675, 0.700, 0.725, 0.750, 0.775, 0.800]),
         ("fig16_recall", [0.89, 0.90, 0.91, 0.92, 0.93, 0.94])],
}

PATH_RE = re.compile(r'<path [^>]*>')


def attr(tag, name):
    m = re.search(r'\s%s="([^"]*)"' % name, tag)
    return m.group(1) if m else None


def coords(d):
    nums = [float(v) for v in re.findall(r'-?\d+\.?\d*', d)]
    return list(zip(nums[0::2], nums[1::2]))


def parse_page(pdf, page):
    with tempfile.TemporaryDirectory() as td:
        svg = os.path.join(td, "p.svg")
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), pdf, svg], check=True)
        text = open(svg).read()
    axes, cur = [], None
    for tag in PATH_RE.findall(text):
        stroke, sw, d = attr(tag, "stroke"), attr(tag, "stroke-width"), attr(tag, "d")
        if d is None or "C" in d:
            continue
        tr = attr(tag, "transform")
        if stroke == WHITE and sw == "1":
            if cur is None or cur["series"]:
                cur = {"tr": tr, "h": [], "v": [], "series": {}}
                axes.append(cur)
            (x0, y0), (x1, y1) = coords(d)[:2]
            if abs(y0 - y1) < 1e-6:
                cur["h"].append(y0)
            elif abs(x0 - x1) < 1e-6:
                cur["v"].append(x0)
        elif stroke in (GREEN, ORANGE) and sw == "1.5" and cur is not None:
            pts = coords(d)
            if len(pts) >= 4 and tr == cur["tr"]:   # skip 2-point legend lines
                cur["series"]["variance" if stroke == GREEN else "random"] = pts
    # keep only axes carrying both filtering curves (drops Figs 13-15 on p18)
    return [ax for ax in axes if set(ax["series"]) == {"variance", "random"}]


def fit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    b = my - a * mx
    resid = max(abs(a * x + b - y) for x, y in zip(xs, ys))
    return a, b, resid


def main(pdf, out):
    result = {}
    for page, specs in AXES.items():
        axes = parse_page(pdf, page)
        assert len(axes) == len(specs), (page, len(axes))
        for ax, (key, labels) in zip(axes, specs):
            hs = sorted(ax["h"])
            assert len(hs) == len(labels), (key, hs, labels)
            a, b, resid = fit(hs, labels)
            vs = sorted(ax["v"])
            entry = {}
            for name in ("variance", "random"):
                pts = ax["series"][name]
                assert all(min(abs(x - v) for v in vs) < 0.05 for x, _ in pts), key
                entry[name] = [round(a * y + b, 4) for _, y in pts]
            entry["note"] = ("vector polyline vertices; y calibrated by linear fit of %d horizontal "
                             "gridlines to tick labels %s (max gridline residual %.2e); "
                             "x vertices coincide with generation gridlines 1..%d"
                             % (len(hs), labels, resid, len(vs)))
            result[key] = entry
            print(key, json.dumps({k: entry[k] for k in ("variance", "random")}))
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
