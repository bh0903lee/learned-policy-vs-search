import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
for p in ("poc", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import networkx as nx
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import exp_d5_14_target_sampling as G14

KEYS = base.KEYS
_GEN = {"soft_rgg": [G14.g_soft_rgg], "sbm": [G14.g_sbm], "holme_kim": [G14.g_holme_kim],
        "mix3": [G14.g_soft_rgg, G14.g_sbm, G14.g_holme_kim],
        "mix6": [G14.g_soft_rgg, G14.g_sbm, G14.g_holme_kim,
                 G14.g_gaussian_partition, G14.g_relaxed_caveman, G14.g_random_regular]}


def _target_from(G):
    m = base.compute_metrics(G, KEYS)
    d = {k: m[k] for k in KEYS}
    if any(not np.isfinite(v) for v in d.values()):
        return None
    return d


def _greedy_feasible(target, feas_factor=1.0, steps=30, k=4, seed=0):
    import random as _r
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    abl = base.Ablation("feas", k_pe=0, frac_bridge=0.0)
    best = float(np.abs(res).max())
    if best <= feas_factor:
        return True
    if best > feas_factor + 0.28 * steps:
        return False
    for _ in range(steps):
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands:
            break
        pool = cands if len(cands) <= k else _r.sample(cands, k)
        bsw, bsc = None, 1e9
        for sw in pool:
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            sc = float(np.abs(env.residuals(G)).max())
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
            if sc < bsc:
                bsc, bsw = sc, sw
        base.apply_swap(G, bsw); res = env.residuals(G); best = min(best, float(np.abs(res).max()))
        if best <= feas_factor:
            return True
    return best <= feas_factor


def build_feasible_pool(source, n_pool, seed=0, feas_factor=1.0, steps=30, k=4):
    import time
    rng = np.random.default_rng(seed + 1)
    gens = _GEN[source]
    pool, tried, kept, t0 = [], 0, 0, time.time()
    while len(pool) < n_pool and tried < n_pool * 40:
        tried += 1
        gfn = gens[len(pool) % len(gens)]
        try:
            G = gfn(rng)
        except Exception:
            continue
        if G is None or not nx.is_connected(G):
            continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (5.0 <= kbar <= 7.5):
            continue
        t = _target_from(G)
        if t is None:
            continue
        if _greedy_feasible(t, feas_factor, steps, k, seed=len(pool)):
            pool.append(t)
    return pool, tried


if __name__ == "__main__":
    import argparse, time, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="mix3", choices=["soft_rgg", "sbm", "holme_kim", "mix3", "mix6"])
    ap.add_argument("--n-pool", type=int, default=200)
    ap.add_argument("--feas-factor", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    t0 = time.time()
    pool, tried = build_feasible_pool(a.source, a.n_pool, a.seed, a.feas_factor, a.steps, a.k)
    df = pd.DataFrame(pool)
    p = Path(a.out) if a.out else Path(__file__).parent / "results" / f"exp_d5_14_feaspool_{a.source}.csv"
    df.to_csv(p, index=False)
    rate = 100 * len(pool) / max(tried, 1)
    print(f"[feaspool] {a.source}: kept {len(pool)}/{tried} feasible (rate {rate:.0f}%) in {time.time()-t0:.0f}s -> {p.name}")
    if len(df):
        print("metric means:", {c: round(df[c].mean(), 3) for c in KEYS})


def _feaspool_path(base_source):
    import d5_io
    return d5_io.RES / f"exp_d5_14_feaspool_{base_source}.csv"


def sample_targets(n, seed, source="ws", kmin=5.0, kmax=7.5, N=200, kbar=6):
    if source.endswith("feas"):
        import pandas as pd
        p = _feaspool_path(source[:-4])
        if not p.exists():
            raise FileNotFoundError(f"feasible pool {p} not built — run: PY d5_targets.py --source {source[:-4]} --n-pool 200")
        pool = pd.read_csv(p)[KEYS].to_dict("records")
        half = len(pool) // 2
        idx = list(range(half)) if seed < 7000 else list(range(half, len(pool)))
        rng = np.random.default_rng(seed)
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
        return [pool[i] for i in pick]
    """n feasible target dicts from a chosen generator source. source='ws' delegates to e37 (baseline)."""
    if source == "ws":
        return e37.sample_targets(n, seed=seed, kbar=kbar, N=N)
    if source not in _GEN:
        raise ValueError(f"unknown target source {source}")
    gens = _GEN[source]
    rng = np.random.default_rng(seed + 1)
    out = []
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        gfn = gens[len(out) % len(gens)]
        try:
            G = gfn(rng)
        except Exception:
            continue
        if G is None or G.number_of_nodes() < 30 or not nx.is_connected(G):
            continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (kmin <= kbar <= kmax):
            continue
        t = _target_from(G)
        if t is not None:
            out.append(t)
    if len(out) < n:
        while len(out) < n and tries < n * 120:
            tries += 1
            try:
                G = gens[len(out) % len(gens)](rng)
            except Exception:
                continue
            if G is None or not nx.is_connected(G):
                continue
            t = _target_from(G)
            if t is not None:
                out.append(t)
    return out[:n]
