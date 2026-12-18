import runpy
import sys

sys.path.insert(0, ".")
from mlj import protocol as P

P.set_oracle("dense")
module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
