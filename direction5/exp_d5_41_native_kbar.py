import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
from exp_d5_39_unionfeas import _greedy_from
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-41")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
FAM_OFFSET = {"soft_rgg": 100, "sbm": 200, "holme_kim": 300}


def _sample_with_kbar(fam, n, seed, kmin=4.5, kmax=9.5):
    rng = np.random.default_rng(seed + 1); gens = d5t._GEN[fam]; out = []; tried = 0
    while len(out) < n and tried < n * 60:
        tried += 1
        try: G = gens[len(out) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (kmin <= kbar <= kmax): continue
        t = d5t._target_from(G)
        if t is not None: out.append((t, float(kbar)))
    return out


def _feasible_at(target, kbar, steps, k, n_starts):
    spec = base.make_spec(target, avg_degree=kbar)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()
    abl = base.Ablation("feas", k_pe=0, frac_bridge=0.0)
    return any(_greedy_from(G0, res0, env, n, abl, steps, k, rseed=s) for s in range(n_starts))


def run(n_per_fam, n_starts, steps, k, tag, seed=0):
    t0 = time.time(); rows = []
    for fam in FAMILIES:
        pairs = _sample_with_kbar(fam, n_per_fam, seed + FAM_OFFSET[fam])
        for i, (t, kbar) in enumerate(pairs):
            fx = _feasible_at(t, 6.0, steps, k, n_starts)
            nv = _feasible_at(t, kbar, steps, k, n_starts)
            rows.append(dict(family=fam, i=i, kbar=round(kbar, 3), feas_fixed6=int(fx), feas_native=int(nv)))
            log.info(f"  [{fam} {i+1}/{len(pairs)}] ⟨k⟩={kbar:.2f}  fixed6={int(fx)}  native={int(nv)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_41_{tag}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-fam", type=int, default=20); ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tag", type=str, default="probe"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: n_per_fam=2, n_starts=2, steps=10")
        run(2, 2, 10, 4, "smoke"); return
    log.info(f"native-⟨k⟩ probe: n_per_fam={a.n_per_fam} n_starts={a.n_starts} steps={a.steps}")
    run(a.n_per_fam, a.n_starts, a.steps, a.k, a.tag)


if __name__ == "__main__":
    main()
