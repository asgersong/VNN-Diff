"""Run a single config: python run_one.py '<config json>' <out_dir>. GPU chosen by CUDA_VISIBLE_DEVICES."""
import json
import sys

from core import run

if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2], device="cuda:0")
