import argparse, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import networkx as nx
import scipy.sparse.linalg as ssl
import fast_metrics
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("largeN")
FAST_THRESHOLD = 1000

_orig_apl = nx.average_shortest_path_length
nx.average_shortest_path_length = fast_metrics.make_fast_apl(_orig_apl, n_samples=256, threshold=FAST_THRESHOLD)
_fast_eigsh = fast_metrics.make_fast_eigsh(ssl.eigsh, threshold=FAST_THRESHOLD)
ssl.eigsh = _fast_eigsh
import chdgn.metrics as _M; _M.eigsh = _fast_eigsh
import chdgn.stages.stage5_spectral as _S5; _S5.eigsh = _fast_eigsh

import exp30_ablation as base
import exp_d5_19_regime_bench as RB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=str, default="N1200_k6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--train-targets", type=int, default=10)
    ap.add_argument("--eval-targets", type=int, default=12); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="p0plus")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        df = RB.run_cell(0, "N2000_k6", ["random", "greedy"], train_targets=2, eval_targets=2,
                         episodes=4, greedy_k=4, T=8, tag="n2kfast")
        log.info(f"SMOKE OK: {len(df)} rows, methods={df['method'].unique().tolist()}, bands={df['band'].nunique()}")
        return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    RB.run_cell(a.seed, a.regime, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
