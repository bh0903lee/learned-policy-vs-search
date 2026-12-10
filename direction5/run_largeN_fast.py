"""
run_largeN_fast.py — 대형N regime 실행 wrapper: N≥1000에만 fast_metrics 적용(비교가능성=N<1000은 exact 유지).

compute_metrics(base)를 hybrid로 monkeypatch → env.residuals가 대형N서 fast(샘플APL+shift-invert λ2) 사용.
정확도: λ2/clustering/modularity/assortativity=exact 동일, APL 오차<0.07(<TOL 0.30). 속도 N2000 5.4×.
Usage:
    python run_largeN_fast.py --regime N2000_k6 --seed 0 --methods random,greedy,value_fiedler \
        --episodes 200 --eval-targets 12 --train-targets 10 --greedy-k 8 --T 60 --tag p0plus
    python run_largeN_fast.py --smoke   # N2000 trivial 검증(이전 timeout 케이스)
"""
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
FAST_THRESHOLD = 1000                                            # N≥1000만 fast (비교가능성: N<1000=exact 유지)

# ★primitive 레벨 패칭 — compute_metrics AND warm-start Stage(3 APL·5 eigsh)를 모두 커버.
#   forward_sweep=True 유지(비교가능성). λ2/Fiedler=shift-invert(exact 동일), APL=샘플(오차<0.07<TOL).
_orig_apl = nx.average_shortest_path_length
nx.average_shortest_path_length = fast_metrics.make_fast_apl(_orig_apl, n_samples=256, threshold=FAST_THRESHOLD)
_fast_eigsh = fast_metrics.make_fast_eigsh(ssl.eigsh, threshold=FAST_THRESHOLD)
ssl.eigsh = _fast_eigsh                                          # scipy 레벨
import chdgn.metrics as _M; _M.eigsh = _fast_eigsh               # metrics.py의 import된 eigsh
import chdgn.stages.stage5_spectral as _S5; _S5.eigsh = _fast_eigsh   # Stage5 warm-start eigsh
log.info(f"fast primitives ON for N≥{FAST_THRESHOLD}: nx.APL=샘플BFS, eigsh(SM)=shift-invert. forward_sweep 유지.")

import exp30_ablation as base                                   # imports chdgn.metrics.compute_metrics(패치된 primitive 사용)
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
        log.info("SMOKE: N2000_k6 trivial(이전 timeout 케이스) — fast로 완료되나 검증")
        df = RB.run_cell(0, "N2000_k6", ["random", "greedy"], train_targets=2, eval_targets=2,
                         episodes=4, greedy_k=4, T=8, tag="n2kfast")
        log.info(f"SMOKE OK: {len(df)} rows, methods={df['method'].unique().tolist()}, bands={df['band'].nunique()}")
        return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    RB.run_cell(a.seed, a.regime, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
