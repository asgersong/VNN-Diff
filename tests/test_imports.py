"""Import every library module under vnndiff/ in a fresh interpreter (CPU only, no checkpoint or data needed).
The three dataset folders use the same module names (train, data, vnn_unet), so each module gets its own process.
Usage: python tests/test_imports.py
"""
import glob
import os
import subprocess
import sys

from vnndiff import layout

failed = []
for folder in ("gaussians", "shapes", "mnist"):
    for f in sorted(glob.glob(os.path.join(layout.ROOT, "vnndiff", folder, "*.py"))):
        mod = os.path.basename(f)[:-3]
        code = f"from vnndiff import layout; layout.use('vnndiff/{folder}'); import {mod}"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        print(("ok   " if r.returncode == 0 else "FAIL ") + f"vnndiff/{folder}/{mod}")
        if r.returncode:
            failed.append((folder, mod, r.stderr.strip().split("\n")[-1]))
r = subprocess.run([sys.executable, "-c", "from vnndiff import metrics, layout"], capture_output=True, text=True)
print(("ok   " if r.returncode == 0 else "FAIL ") + "vnndiff/metrics, vnndiff/layout")
for x in failed:
    print(x)
sys.exit(1 if failed or r.returncode else 0)
