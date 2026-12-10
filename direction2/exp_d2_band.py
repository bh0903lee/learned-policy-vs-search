"""
exp-d2-band (direction2, part 1): does TIGHTENING the tolerance band change the story?

Thesis (260704 §A): the problem is *satisficing* with a WIDE band, so random suffices.
Prediction: as we tighten the band (require the graph to be much closer to target),
the task becomes optimization-like, and methods that get CLOSER (greedy/learned)
should pull ahead of random -- OR nobody can, if the region is fundamentally hard.

Method: for each random target, run fixed / random / greedy to MINIMIZE the worst
normalized residual over T swaps (tracking the best graph reached, no early stop),
record the achieved max_k |exact_k - target_k| / tol_k, then report satisfaction at
band factors f in {0.4,0.6,0.8,1.0,1.5,2.0} (satisfied at f <=> max-error <= f).
Band f=1.0 is the standard tolerance; f<1 is tighter.

Reuses direction0/d0_common (SwapEnv, candidates, apply_swap, sample_targets) + base.
Usage:
    python direction2/exp_d2_band.py --smoke
    python direction2/exp_d2_band.py --seeds 0 1 2 --targets 100 --greedy-k 16 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np, pandas as pd, networkx as nx
from scipy import stats
import exp30_ablation as base
import d0_common as d0

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d2-band")
R = Path(__file__).parent / "results"; R.mkdir(exist_ok=True)
KEYS = base.KEYS; TOL = base.TOL
BANDS = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0]


def max_err(G, tgt):
    m = base.compute_metrics(G, KEYS)
    return max(abs(m[k] - tgt[k]) / TOL[k] for k in KEYS)


def run_min(method, spec, tgt, seed, T, greedy_k):
    """Minimize the worst normalized residual over T swaps; return best max-error."""
    if method == "fixed":
        random.seed(seed); np.random.seed(seed)
        G = base.CHDGN(spec, n_passes=5, verbose=False, stage_configs=base.STAGE_CFG).generate()
        return max_err(G, tgt) if nx.is_connected(G) else 1e9
    abl = base.Ablation("d2", k_pe=6, frac_bridge=0.5)
    env = base.SwapEnv(spec); G, _ = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    best = max_err(G, tgt); random.seed(seed)
    for _ in range(T):
        cands, _ = base.candidates_for(G, n, abl)
        if not cands:
            break
        if method == "random":
            idx = random.randrange(len(cands))
        else:  # greedy on max-error
            pool = cands if (greedy_k is None or greedy_k >= len(cands)) else random.sample(cands, greedy_k)
            bi, bv = None, 1e18
            for sw in pool:
                base.apply_swap(G, sw); e = max_err(G, tgt)
                base.apply_swap(G, (sw[0], sw[3], sw[2], sw[1]))
                if e < bv: bv, bi = e, sw
            idx = cands.index(bi)
        base.apply_swap(G, cands[idx])
        if nx.is_connected(G):
            best = min(best, max_err(G, tgt))
    return best


def run_seed(seed, n_targets, T, greedy_k):
    out = R / f"exp_d2_band_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out)) >= n_targets:
        log.info(f"[seed {seed}] done"); return
    targets = d0.sample_targets(n_targets, seed=20_000 + seed)
    rows = []
    for ti, t in enumerate(targets):
        spec = base.make_spec(t)
        row = {"seed": seed, "target": ti}
        for meth in ("fixed", "random", "greedy"):
            e = run_min(meth, spec, t, 1_400_000 + seed * 1000 + ti, T, greedy_k)
            row[f"{meth}_maxerr"] = round(e, 3)
            for f in BANDS:
                row[f"{meth}_sat_{f}"] = int(e <= f)
        rows.append(row)
        if (ti + 1) % 20 == 0:
            pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] DONE")


def aggregate():
    fs = sorted(glob.glob(str(R / "exp_d2_band_seed*.csv")))
    if not fs: log.error("no results"); return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); df.to_csv(R / "exp_d2_band_raw.csv", index=False)
    log.info("\n" + "=" * 70)
    log.info(f"exp-d2-band: satisfaction (%) by tolerance band factor ({len(df)} targets)")
    log.info("=" * 70)
    log.info("  band  " + "".join(f"{m:>10}" for m in ("fixed", "random", "greedy")))
    rows = []
    for f in BANDS:
        vals = {m: 100 * df[f"{m}_sat_{f}"].mean() for m in ("fixed", "random", "greedy")}
        rows.append({"band": f, **{f"{m}_sat": round(vals[m], 1) for m in vals}})
        log.info(f"  {f:<5} " + "".join(f"{vals[m]:>9.1f} " for m in ("fixed", "random", "greedy")))
    pd.DataFrame(rows).to_csv(R / "exp_d2_band_summary.csv", index=False)
    log.info("  achieved max-error (mean): " + ", ".join(f"{m}={df[f'{m}_maxerr'].mean():.2f}" for m in ("fixed","random","greedy")))
    log.info("  → band 좁힐수록 greedy가 random 대비 우위 벌어지면 'satisficing 때문에 random 충분' 지지.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--targets", type=int, default=100)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--greedy-k", type=int, default=16)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run_seed(0, 3, 15, 6); aggregate(); return
    for s in a.seeds:
        run_seed(s, a.targets, a.T, a.greedy_k)
    if a.aggregate:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
