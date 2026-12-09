"""Where things are in this repository.

Code lives in vnndiff/ (library), experiments/, analysis/ and tests/. Everything a script reads or writes (training
data, checkpoints, samples, result JSON, figures) lives under RESULTS. RESULTS is <repository>/results unless the
environment variable VNNDIFF_RESULTS points somewhere else, for example at a disk that holds the checkpoints.

The library folders keep flat module names (`import core`, `import train`), as the code was written. A script names
the folders it needs with use(). Nothing else changes sys.path.

    from vnndiff import layout
    layout.use("vnndiff/shapes")             # then: import train, from diffusion import GaussianDiffusion
    HERE = layout.workdir("shapes_study")    # <RESULTS>/shapes_study, created if missing

The names under results/ are the working directories the runs were made in. results/README.md maps them to the
experiment folders.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.abspath(os.environ.get("VNNDIFF_RESULTS", os.path.join(ROOT, "results")))


def use(*folders, last=False):
    """Put folders of this repository (relative to its root) on sys.path, the first one with the highest priority.
    last=True appends them instead, so that modules already importable keep priority."""
    for f in (folders if last else reversed(folders)):
        p = os.path.join(ROOT, *f.split("/"))
        if not os.path.isdir(p):
            raise FileNotFoundError(f"layout.use: no folder {f} in {ROOT}")
        if last:
            if p not in sys.path:
                sys.path.append(p)
        else:
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)


def workdir(name):
    """<RESULTS>/<name>: the folder a script reads its inputs from and writes its outputs to. Created if missing."""
    p = os.path.join(RESULTS, *name.split("/"))
    os.makedirs(p, exist_ok=True)
    return p


def script(name):
    """Absolute path of a script of this repository, looked up in the folders on sys.path (the folder of the running
    script and the ones named with use()). For starting it with subprocess."""
    for d in sys.path:
        p = os.path.abspath(os.path.join(d or ".", name))
        if p.startswith(ROOT + os.sep) and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"layout.script: {name} is in none of the repository folders on sys.path")
