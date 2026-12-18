import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-39")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)


def _greedy_from(G0, res0, env, n, abl, steps, k, rseed):
    import random as _r
    rng = _r.Random(rseed)
    G = G0.copy(); best = float(np.abs(res0).max())
    if best <= 1.0: return True
    for _ in range(steps):
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        pool = cands if len(cands) <= k else rng.sample(cands, k)
        bsw, bsc = None, 1e9
        for sw in pool:
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            sc = float(np.abs(env.residuals(G)).max())
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
            if sc < bsc: bsc, bsw = sc, sw
        base.apply_swap(G, bsw); best = min(best, float(np.abs(env.residuals(G)).max()))
        if best <= 1.0: return True
    return best <= 1.0


def _beam_from(G0, res0, env, n, abl, bw, ke, steps, rseed):
    import random as _r
    rng = _r.Random(rseed)
    beam = [(G0.copy(), float(np.abs(res0).max()))]
    best = beam[0][1]
    if best <= 1.0: return True
    for _ in range(steps):
        children = []
        for G, _sc in beam:
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: continue
            pool = cands if len(cands) <= ke else rng.sample(cands, ke)
            for sw in pool:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                sc = float(np.abs(env.residuals(G)).max()); Gc = G.copy()
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                children.append((Gc, sc))
        if not children: break
        children.sort(key=lambda x: x[1]); beam = children[:bw]; best = min(best, beam[0][1])
        if best <= 1.0: return True
    return best <= 1.0


def _sa_from(G0, res0, env, n, abl, steps, rseed, T0=0.5, T1=0.02):
    import random as _r, math
    rng = _r.Random(rseed)
    G = G0.copy(); cur = float(np.abs(res0).max()); best = cur
    if best <= 1.0: return True
    for i in range(steps):
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        a, b, c, d = cands[rng.randrange(len(cands))]
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        new = float(np.abs(env.residuals(G)).max())
        T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
        if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
            cur = new; best = min(best, cur)
        else:
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
        if best <= 1.0: return True
    return best <= 1.0


def solver_flags(target, n_starts=4, steps=25, k=4, full=False, beam_bw=4, beam_ke=4, sa_steps=100):
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()
    abl = base.Ablation("feas", k_pe=0, frac_bridge=0.0)
    reached = [_greedy_from(G0, res0, env, n, abl, steps, k, rseed=s) for s in range(n_starts)]
    f = {"greedy1": bool(reached[0]), "ms_greedy": bool(any(reached))}
    if full:
        f["beam"] = bool(_beam_from(G0, res0, env, n, abl, beam_bw, beam_ke, steps, rseed=100))
        f["sa"]   = bool(_sa_from(G0, res0, env, n, abl, sa_steps, rseed=200))
    f["union"]  = bool(f["ms_greedy"] or f.get("beam", False) or f.get("sa", False))
    f["gained"] = bool(f["union"] and not f["greedy1"])
    return f


def run(n_cand, tag, n_starts, steps, k, build_pool, smoke=False, full=False):
    t0 = time.time()
    rng = np.random.default_rng(20 + (0 if smoke else 1))
    gens = d5t._GEN["mix3"]; cands = []; tried = 0
    while len(cands) < n_cand and tried < n_cand * 40:
        tried += 1
        try: G = gens[len(cands) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (5.0 <= kbar <= 7.5): continue
        t = d5t._target_from(G)
        if t is not None: cands.append(t)
    rows = []
    for i, t in enumerate(cands):
        f = solver_flags(t, n_starts, steps, k, full=full)
        rows.append({**{key: round(t[key], 4) for key in base.KEYS}, **{key: int(f[key]) for key in f}})
        extra = (f" beam={sum(r.get('beam',0) for r in rows)} sa={sum(r.get('sa',0) for r in rows)}" if full else "")
        log.info(f"  [{i+1}/{len(cands)}] greedy1={sum(r['greedy1'] for r in rows)} "
                 f"union={sum(r['union'] for r in rows)} gained={sum(r['gained'] for r in rows)}{extra} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = R / f"{d5_io.run_id('exp_d5_39', tag)}_raw.csv"; df.to_csv(p, index=False)
    n = len(df)
    g1 = int(df["greedy1"].sum()); un = int(df["union"].sum()); gd = int(df["gained"].sum())
    log.info("="*70)
    log.info(f"[R5{'-full' if full else ''}] n={n}  greedy1={g1}({100*g1/max(n,1):.0f}%)  union={un}({100*un/max(n,1):.0f}%)  "
             f"gained(union∖greedy1)={gd}({100*gd/max(n,1):.0f}%)  unresolved={n-un}")
    if build_pool and n:
        pool = df[df["union"] == 1][base.KEYS]
        pp = d5t._feaspool_path("mix3union"); pool.to_csv(pp, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cand", type=int, default=30); ap.add_argument("--tag", type=str, default="r5")
    ap.add_argument("--n-starts", type=int, default=4); ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--full", action="store_true", help="add beam search and SA (same start graphs)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info(f"SMOKE: n_cand=4, n_starts=3, steps=12, full={a.full}")
        run(4, "smoke", 3, 12, 4, build_pool=True, smoke=True, full=a.full); return
    log.info(f"R5 union-feasible: n_cand={a.n_cand} n_starts={a.n_starts} steps={a.steps} k={a.k} full={a.full}")
    run(a.n_cand, a.tag, a.n_starts, a.steps, a.k, a.build_pool, full=a.full)


if __name__ == "__main__":
    main()
