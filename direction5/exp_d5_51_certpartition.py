import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-51")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
KEYS = base.KEYS
CERT_DEN = base.TOL["spectral_gap"] + 2*base.TOL["modularity"]
U_REPORT = [1.0, 0.6, 0.4]
W_STOP = 0.4


def cert_margin(t):
    return max(t["spectral_gap"] - 2*(1 - t["modularity"]), 0.0) / CERT_DEN


def _track(env, G, best):
    res = env.residuals(G); w = float(np.abs(res).max())
    return (w, np.abs(res).copy()) if w < best[0] else best


def _greedy_from(G0, res0, env, n, abl, steps, k, rseed, best):
    import random as _r
    rng = _r.Random(rseed); G = G0.copy()
    for _ in range(steps):
        if best[0] <= W_STOP: return best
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
        base.apply_swap(G, bsw); best = _track(env, G, best)
    return best


def _beam_from(G0, res0, env, n, abl, bw, ke, steps, rseed, best):
    import random as _r
    rng = _r.Random(rseed); beam = [(G0.copy(), float(np.abs(res0).max()))]
    for _ in range(steps):
        if best[0] <= W_STOP: return best
        children = []
        for G, _sc in beam:
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: continue
            pool = cands if len(cands) <= ke else rng.sample(cands, ke)
            for sw in pool:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                res = env.residuals(G); sc = float(np.abs(res).max()); Gc = G.copy()
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                if sc < best[0]: best = (sc, np.abs(res).copy())
                children.append((Gc, sc))
        if not children: break
        children.sort(key=lambda x: x[1]); beam = children[:bw]
    return best


def _sa_from(G0, res0, env, n, abl, steps, rseed, best, T0=0.5, T1=0.02):
    import random as _r, math
    rng = _r.Random(rseed); G = G0.copy(); cur = float(np.abs(res0).max())
    for i in range(steps):
        if best[0] <= W_STOP: return best
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        a, b, c, d = cands[rng.randrange(len(cands))]
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        res = env.residuals(G); new = float(np.abs(res).max())
        T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
        if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
            cur = new
            if new < best[0]: best = (new, np.abs(res).copy())
        else:
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return best


def ladder(target, steps, k, n_starts, beam_bw, beam_ke, sa_steps):
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()
    abl = base.Ablation("cert", k_pe=0, frac_bridge=0.0)
    best = (float(np.abs(res0).max()), np.abs(res0).copy())
    stage_w = {}
    best = _greedy_from(G0, res0, env, n, abl, steps, k, 0, best); stage_w["w_greedy1"] = best[0]
    for s in range(1, n_starts):
        best = _greedy_from(G0, res0, env, n, abl, steps, k, s, best)
    stage_w["w_ms"] = best[0]
    best = _beam_from(G0, res0, env, n, abl, beam_bw, beam_ke, steps, 100, best); stage_w["w_beam"] = best[0]
    best = _sa_from(G0, res0, env, n, abl, sa_steps, 200, best); stage_w["w_sa"] = best[0]
    return stage_w, best


def classify(margin, wbest, u):
    if margin > u: return "VIOLATING"
    return "REACHED" if wbest <= u else "OK_UNREACHED"


def _sample_gen_raw(sources, n, seed):
    rng = np.random.default_rng(seed)
    gens = [g for s in sources for g in d5t._GEN[s]]
    out, tried = [], 0
    while len(out) < n and tried < n * 60:
        tried += 1
        try: G = gens[len(out) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (5.0 <= kbar <= 7.5): continue
        t = d5t._target_from(G)
        if t is not None: out.append(t)
    return out


def _sample_uniform(n, seed):
    raw = pd.read_csv(R/"exp_d5_14_div_raw.csv").dropna(subset=["C", "L", "Q", "lam2", "r"])
    X = raw[["C", "L", "Q", "lam2", "r"]].values.astype(float)
    lo, hi = X.min(0), X.max(0)
    rng = np.random.default_rng(seed)
    U = lo + rng.random((n, 5)) * (hi - lo)
    return [dict(zip(KEYS, row)) for row in U]


def _sample_certfire(n, seed):
    raw = pd.read_csv(R/"exp_d5_14_div_raw.csv").dropna(subset=["C", "L", "Q", "lam2", "r"])
    X = raw[["C", "L", "Q", "lam2", "r"]].values.astype(float)
    lo, hi = X.min(0), X.max(0)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        row = lo + rng.random(5) * (hi - lo)
        t = dict(zip(KEYS, row))
        if cert_margin(t) > 1.0: out.append(t)
    return out


def _real_targets():
    d = pd.read_csv(Path(__file__).parent/"real_networks"/"network_stats.csv")
    out = []
    for _, r in d.iterrows():
        t = {k: float(r[k]) for k in KEYS}
        if all(np.isfinite(v) for v in t.values()): out.append((r["label"], t))
    return out


POOLS = {
    "A": [("mix3", 100), ("uniform", 100), ("ws", 50), ("real", None)],
    "B": [("mix3", 300), ("uniform", 300), ("certfire", 30), ("ws", 100), ("real", None)],
    "C": [("soft_rgg", 150), ("sbm", 150), ("holme_kim", 150), ("uniform", 300), ("certfire", 30), ("ws", 100), ("real", None)],
    "smoke": [("mix3", 4), ("uniform", 4), ("certfire", 2), ("ws", 4), ("real", 4)],
}


def build_pool(pool_opt, tag):
    p = R / f"exp_d5_51_pool_{pool_opt}_{tag}.csv"
    if p.exists():
        df = pd.read_csv(p)
        return [(r["source"], r["label"], {k: float(r[k]) for k in KEYS}) for _, r in df.iterrows()]
    rows = []
    for src, n in POOLS[pool_opt]:
        if src == "real":
            items = _real_targets()
            if n: items = items[:n]
            rows += [dict(source="real", label=lab, **t) for lab, t in items]
        elif src == "uniform":
            rows += [dict(source="uniform", label=f"uniform{i}", **t) for i, t in enumerate(_sample_uniform(n, seed=510))]
        elif src == "certfire":
            rows += [dict(source="certfire", label=f"certfire{i}", **t) for i, t in enumerate(_sample_certfire(n, seed=530))]
        elif src == "ws":
            ts = d5t.sample_targets(n, seed=9100, source="ws")
            rows += [dict(source="ws", label=f"ws{i}", **t) for i, t in enumerate(ts)]
        else:
            ts = _sample_gen_raw([src], n, seed=520 + sum(map(ord, src)) % 100)
            rows += [dict(source=src, label=f"{src}{i}", **t) for i, t in enumerate(ts)]
    df = pd.DataFrame(rows); df.to_csv(p, index=False)
    log.info(f"pool {pool_opt}/{tag}: {len(df)} targets fixed -> {p.name} ({df.source.value_counts().to_dict()})")
    return [(r["source"], r["label"], {k: float(r[k]) for k in KEYS}) for _, r in df.iterrows()]


def shard_path(tag, shard):
    return R / f"exp_d5_51_{tag}_raw_shard{shard}.csv"


def run(pool_opt, tag, shard, nshards, steps, k, n_starts, beam_bw, beam_ke, sa_steps):
    items = build_pool(pool_opt, tag)
    mine = [(i, it) for i, it in enumerate(items) if i % nshards == shard]
    sp = shard_path(tag, shard)
    done = set()
    if sp.exists():
        done = set(pd.read_csv(sp)["label"].astype(str))
        log.info(f"shard{shard}: resume, {len(done)} already done")
    t0 = time.time()
    for j, (i, (src, lab, t)) in enumerate(mine):
        if str(lab) in done: continue
        m = cert_margin(t); ts = time.time()
        stage_w, best = ladder(t, steps, k, n_starts, beam_bw, beam_ke, sa_steps)
        row = dict(idx=i, source=src, label=lab, **{k_: round(t[k_], 5) for k_ in KEYS},
                   cert_margin=round(m, 4), **{k_: round(v, 4) for k_, v in stage_w.items()},
                   w_best=round(best[0], 4),
                   **{f"res_{k_}": round(float(best[1][ki]), 4) for ki, k_ in enumerate(KEYS)},
                   binding=KEYS[int(np.argmax(best[1]))],
                   **{f"cls_u{str(u).replace('.', '')}": classify(m, best[0], u) for u in U_REPORT},
                   secs=round(time.time() - ts, 1))
        hdr = not sp.exists()
        pd.DataFrame([row]).to_csv(sp, mode="a", header=hdr, index=False)
        log.info(f"  [{shard}:{j+1}/{len(mine)}] {src}/{lab} margin={m:.2f} w_best={best[0]:.2f} "
                 f"-> {row['cls_u10']} ({time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


def wilson(kk, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    ph = kk / n; d = 1 + z*z/n
    c = (ph + z*z/(2*n)) / d; h = z*np.sqrt(ph*(1-ph)/n + z*z/(4*n*n)) / d
    return (max(0.0, c-h), min(1.0, c+h))


def aggregate(pool_opt, tag):
    shards = sorted(R.glob(f"exp_d5_51_{tag}_raw_shard*.csv"))
    if not shards: log.error("no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values("idx").reset_index(drop=True)
    df.to_csv(R / f"exp_d5_51_{tag}_raw.csv", index=False)
    viol = df[df["w_best"] < df["cert_margin"] - 1e-6]
    log.info(f"integrity: best_W<cert_margin violations = {len(viol)} (expect 0)")
    log.info(f"classes(u1.0)={df['cls_u10'].value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="B", choices=list(POOLS))
    ap.add_argument("--tag", default="a1")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--beam-bw", type=int, default=4); ap.add_argument("--beam-ke", type=int, default=4)
    ap.add_argument("--sa-steps", type=int, default=150)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run("smoke", "smoke", 0, 1, 10, 4, 2, 3, 3, 40)
        aggregate("smoke", "smoke"); return
    if a.aggregate:
        aggregate(a.pool, a.tag); return
    log.info(f"A1 certpartition: pool={a.pool} tag={a.tag} shard={a.shard}/{a.nshards} "
             f"ladder=(g{a.steps}k{a.k}×{a.n_starts}, beam{a.beam_bw}/{a.beam_ke}, sa{a.sa_steps})")
    run(a.pool, a.tag, a.shard, a.nshards, a.steps, a.k, a.n_starts, a.beam_bw, a.beam_ke, a.sa_steps)


if __name__ == "__main__":
    main()
