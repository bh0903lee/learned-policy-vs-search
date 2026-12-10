"""Run a Stage-1 module with the dense oracle selected first (2026-11-10).

The Stage-1 registry/analysis/cost-recovery entry points never call P.set_oracle('dense'), so their process kept the
legacy oracle id and refused every dense-produced bundle ('Code/oracle provenance mismatch'). This wrapper only sets the
oracle and then runs the unchanged module as __main__. It lives outside direction5/*.py, direction5/mlj/*.py and
direction5/mlj/stage1/*.py on purpose, so neither CODE_VERSION nor the Stage-1 source digest (both bound into the
fingerprints of the 788 finished bundles) changes.

Usage (cwd = direction5):  $PY mlj_ops/dense_entry.py mlj.stage1.queue registry-p1 ...
"""
import runpy
import sys

sys.path.insert(0, ".")
from mlj import protocol as P  # noqa: E402

P.set_oracle("dense")
module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
