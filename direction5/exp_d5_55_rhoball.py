import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-55")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
PARTS = ["deg", "r1", "r2"]
CONF_DI = 0.01
D33_REF = dict(collision=0.967, confusable=0.707, varfrac=0.931, regret=0.2006)


def _orbit(sw):
    a, b, c, d = sw
    return [(a, b, c, d), (b, a, d, c), (c, d, a, b), (d, c, b, a)]


def _role_map(nodes, lab):
    rm = {v: "none" for v in nodes}
    acc = {}
    for name, v in zip("abcd", lab):
        acc.setdefault(v, []).append(name)
    for v, names in acc.items():
        if v in rm: rm[v] = "".join(sorted(names))
    return rm


class BallSig:

    def __init__(self, G, sw, rho):
        dist = {}
        for s in set(sw):
            for v, dd in nx.single_source_shortest_path_length(G, s, cutoff=rho).items():
                if dd < dist.get(v, 1e9): dist[v] = dd
        nodes = set(dist)
        self.ball = nx.Graph(G.subgraph(nodes))
        self.roles = [_role_map(nodes, lab) for lab in _orbit(sw)]
        hs = []
        for rm in self.roles:
            nx.set_node_attributes(self.ball, rm, "role")
            hs.append(nx.weisfeiler_lehman_graph_hash(self.ball, node_attr="role", iterations=3))
        nx.set_node_attributes(self.ball, self.roles[0], "role")
        self.hash = min(hs)


def _iso(x, y):
    nm = lambda p, q: p["role"] == q["role"]
    try:
        for rm in y.roles:
            nx.set_node_attributes(y.ball, rm, "role")
            if nx.is_isomorphic(x.ball, y.ball, node_match=nm): return True
        return False
    finally:
        nx.set_node_attributes(y.ball, y.roles[0], "role")


def iso_classes(sigs):
    from collections import defaultdict
    by_hash = defaultdict(list)
    for i, s in enumerate(sigs): by_hash[s.hash].append(i)
    cls = [-1] * len(sigs); nxt = 0
    for idxs in by_hash.values():
        reps = []
        for i in idxs:
            for cid, rep in reps:
                if _iso(rep, sigs[i]): cls[i] = cid; break
            else:
                reps.append((nxt, sigs[i])); cls[i] = nxt; nxt += 1
    return cls, len(by_hash)


def part_stats(I, classes):
    from collections import defaultdict
    g = defaultdict(list)
    for i, c in enumerate(classes): g[c].append(I[i])
    ncoll = sum(len(v) for v in g.values() if len(v) >= 2)
    conf = int(any(max(v) - min(v) > CONF_DI for v in g.values() if len(v) >= 2))
    withinSS = float(sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in g.values()))
    regret = float(max(I) - max(np.mean(v) for v in g.values()))
    return dict(ncoll=ncoll, nclass=len(g), conf=conf, withinSS=round(withinSS, 6), regret=round(regret, 6))


_REVERT_CHECKED = False


def eval_state(env, G, W0, cands):
    global _REVERT_CHECKED
    I, sig1, sig2, fps = [], [], [], []
    E0 = None
    if not _REVERT_CHECKED: E0 = {frozenset(e) for e in G.edges()}
    deg = dict(G.degree())
    for sw in cands:
        a, b, c, d = sw
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        W1 = float(np.abs(env.residuals(G)).max())
        G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
        if E0 is not None:
            assert {frozenset(e) for e in G.edges()} == E0, "swap revert broke the graph"
            _REVERT_CHECKED = True; E0 = None
        I.append(W0 - W1)
        sig1.append(BallSig(G, sw, 1)); sig2.append(BallSig(G, sw, 2))
        fps.append(((deg[a], deg[b]) if deg[a] <= deg[b] else (deg[b], deg[a]),
                    (deg[c], deg[d]) if deg[c] <= deg[d] else (deg[d], deg[c])))
    fpid = {f: i for i, f in enumerate(dict.fromkeys(fps))}
    cls_deg = [fpid[f] for f in fps]
    cls1, nh1 = iso_classes(sig1); cls2, nh2 = iso_classes(sig2)
    row = dict(n_cand=len(I), sum_I=round(float(np.sum(I)), 6), sum_sq_I=round(float(np.sum(np.square(I))), 6),
               best_I=round(float(np.max(I)), 6))
    for p, cl in [("deg", cls_deg), ("r1", cls1), ("r2", cls2)]:
        row.update({f"{p}_{k}": v for k, v in part_stats(I, cl).items()})
    row["r1_nsplit"] = row["r1_nclass"] - nh1
    row["r2_nsplit"] = row["r2_nclass"] - nh2
    return row, int(np.argmax(I))


def rollout(target, seed, T, K):
    base.K_CANDIDATES = K
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    abl = base.Ablation("rho", k_pe=0, frac_bridge=0.0)
    rows = []
    for t in range(T):
        W0 = float(np.abs(env.residuals(G)).max())
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        ts = time.time()
        row, ibest = eval_state(env, G, W0, cands)
        row.update(step=t, W=round(W0, 4), secs=round(time.time() - ts, 2))
        rows.append(row)
        base.apply_swap(G, cands[ibest])
    return rows


def shard_path(tag, shard):
    return R / f"exp_d5_55_{tag}_raw_shard{shard}.csv"


def run(tag, n_targets, n_seeds, T, K, shard, nshards, target_seed=9200):
    targets = d5t.sample_targets(n_targets, seed=target_seed, source="ws")
    jobs = [(ti, s) for ti in range(len(targets)) for s in range(n_seeds)]
    mine = [(j, jb) for j, jb in enumerate(jobs) if j % nshards == shard]
    sp = shard_path(tag, shard)
    done = set()
    if sp.exists():
        d = pd.read_csv(sp); done = set(zip(d["tidx"], d["seed"]))
        log.info(f"shard{shard}: resume, {len(done)} jobs done")
    t0 = time.time()
    for j, (ti, s) in mine:
        if (ti, s) in done: continue
        ts = time.time()
        rows = rollout(targets[ti], s, T, K)
        for r in rows: r.update(tidx=ti, seed=s)
        hdr = not sp.exists()
        pd.DataFrame(rows).to_csv(sp, mode="a", header=hdr, index=False)
        log.info(f"  [{shard}] t{ti}/s{s}: {len(rows)} states, "
                 f"coll deg={sum(r['deg_ncoll'] for r in rows)}/r1={sum(r['r1_ncoll'] for r in rows)}"
                 f"/r2={sum(r['r2_ncoll'] for r in rows)} of {sum(r['n_cand'] for r in rows)} "
                 f"({time.time()-ts:.0f}s, total {time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


def aggregate(tag):
    shards = sorted(R.glob(f"exp_d5_55_{tag}_raw_shard*.csv"))
    if not shards: log.error("no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values(["tidx", "seed", "step"]).reset_index(drop=True)
    df.to_csv(R / f"exp_d5_55_{tag}_raw.csv", index=False)
    N = int(df["n_cand"].sum())
    totSS = float(df["sum_sq_I"].sum() - df["sum_I"].sum() ** 2 / N)
    m2 = df["n_cand"] >= 2
    out = []
    for p in PARTS:
        out.append(dict(part=p,
                        collision_rate=df[f"{p}_ncoll"].sum() / N,
                        confusable_state_rate=df[f"{p}_conf"].mean(),
                        within_class_var_frac=df[f"{p}_withinSS"].sum() / max(totSS, 1e-12),
                        local_bayes_top1_regret=df.loc[m2, f"{p}_regret"].mean(),
                        n_states=len(df), n_cand=N))
    sm = pd.DataFrame(out).round(4); sm.to_csv(R / f"exp_d5_55_{tag}_summary.csv", index=False)
    log.info(f"summary:\n{sm[['part','collision_rate','confusable_state_rate','within_class_var_frac','local_bayes_top1_regret']]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--targets", type=int, default=10); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=int, default=15); ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--target-seed", type=int, default=9200)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: targets2 seed1 T4 K8")
        run("smoke", 2, 1, 4, 8, 0, 1); aggregate("smoke"); return
    if a.aggregate:
        aggregate(a.tag); return
    log.info(f"rhoball: tag={a.tag} targets={a.targets} seeds={a.seeds} T={a.T} K={a.K} shard={a.shard}/{a.nshards}")
    run(a.tag, a.targets, a.seeds, a.T, a.K, a.shard, a.nshards, a.target_seed)


if __name__ == "__main__":
    main()
