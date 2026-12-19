"""Run a script with deterministic PyTorch settings (tests only).

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python DNO/robustness_tests/deterministic_run.py DNO/DNO_main.py [args...]

Sets torch.use_deterministic_algorithms(True), one intra-op and one inter-op thread, cuDNN deterministic,
then runs the script unchanged (DNO_main.py also calls torch.set_num_threads(1) itself).
"""
import os
import runpy
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
script, sys.argv = sys.argv[1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
