import argparse, logging, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-64")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
EXP = "exp_d5_64"; KEYS = base.KEYS
SRC_RAW = R / "exp_d5_51_b_raw.csv"
U_REPORT = [1.0, 0.6, 0.4]
W_STOP = 0.4


def _rand_swap(G, rng, tries=60):
    edges = list(G.edges())
    for _ in range(tries):
        a, b = edges[rng.integers(len(edges))]
        c, d = edges[rng.integers(len(edges))]
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        return a, b, c, d
    return None


def big_sa(env, G0, res0, budget, restarts, seed, T0=0.5, T1=0.01):
    best = (float(np.abs(res0).max()), np.abs(res0).copy())
    first10 = 0 if best[0] <= 1.0 else -1
    steps = max(budget // max(restarts, 1), 1)
    n_eval = 0; g_step = 0
    for r in range(restarts):
        rng = np.random.default_rng(seed * 1000 + r)
        G = G0.copy(); cur = float(np.abs(res0).max())
        for i in range(steps):
            g_step += 1
            if best[0] <= W_STOP:
                return best[0], best[1], first10, n_eval
            sw = _rand_swap(G, rng)
            if sw is None:
                break
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            if not nx.is_connected(G):
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                continue
            res = env.residuals(G); new = float(np.abs(res).max()); n_eval += 1
            T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
            if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
                cur = new
                if new < best[0]:
                    best = (new, np.abs(res).copy())
                    if best[0] <= 1.0 and first10 < 0:
                        first10 = g_step
            else:
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return best[0], best[1], first10, n_eval


def build_targets(tag, n_uniform=60, n_mix3=40):
    p = R / f"{d5_io.run_id(EXP, tag)}_targets.csv"
    if p.exists():
        return pd.read_csv(p)
    df = pd.read_csv(SRC_RAW)
    un = df[df["cls_u10"] == "OK_UNREACHED"]
    rng = np.random.default_rng(640)
    parts = []
    for src, n in (("uniform", n_uniform), ("mix3", n_mix3)):
        g = un[un["source"] == src].sort_values("idx")
        take = g.iloc[sorted(rng.choice(len(g), size=min(n, len(g)), replace=False))]
        parts.append(take)
    out = pd.concat(parts, ignore_index=True)[["idx", "source", "label"] + KEYS + ["cert_margin", "w_best"]]
    out = out.rename(columns={"w_best": "w_prior"})
    out.to_csv(p, index=False)
    log.info(f"targets fixed: {len(out)} ({out.source.value_counts().to_dict()}) -> {p.name}")
    return out


def run_shard(tag, shard, nshards, budget, restarts):
    items = build_targets(tag)
    mine = [(i, r) for i, (_, r) in enumerate(items.iterrows()) if i % nshards == shard]
    sp = R / f"{d5_io.run_id(EXP, tag)}_raw_shard{shard}.csv"
    done = set(pd.read_csv(sp)["label"].astype(str)) if sp.exists() else set()
    if done: log.info(f"shard{shard}: resume, {len(done)} done")
    t0 = time.time()
    for j, (i, r) in enumerate(mine):
        if str(r["label"]) in done: continue
        t = {k: float(r[k]) for k in KEYS}
        spec = base.make_spec(t); env = base.SwapEnv(spec, forward_sweep=True)
        G0, res0 = env.reset(0); G0 = G0.copy()
        ts = time.time()
        w, resv, first10, n_eval = big_sa(env, G0, res0, budget, restarts, seed=int(r["idx"]))
        row = dict(idx=int(r["idx"]), source=r["source"], label=r["label"],
                   **{k: round(t[k], 5) for k in KEYS},
                   w_prior=round(float(r["w_prior"]), 4), w_sa=round(w, 4),
                   improved=round(float(r["w_prior"]) - w, 4),
                   **{f"rec_u{str(u).replace('.', '')}": int(w <= u) for u in U_REPORT},
                   first_step_u10=first10, n_eval=n_eval, budget=budget, restarts=restarts,
                   binding=KEYS[int(np.argmax(resv))], secs=round(time.time() - ts, 1))
        pd.DataFrame([row]).to_csv(sp, mode="a", header=not sp.exists(), index=False)
        log.info(f"  [{shard}:{j+1}/{len(mine)}] {r['source']}/{r['label']} w {row['w_prior']:.2f}->{w:.2f} "
                 f"rec_u10={row['rec_u10']} ({time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


def run_stepdist(tag, n_targets=40, steps=30, k=4):
    p = R / f"{d5_io.run_id(EXP, tag)}_stepdist.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    pool = pd.read_csv(R / "exp_d5_51_pool_B_b.csv") if (R / "exp_d5_51_pool_B_b.csv").exists() else pd.read_csv(SRC_RAW)
    pool = pool[pool["source"].isin(["uniform", "mix3", "ws"])]
    rng = np.random.default_rng(641)
    pick = pool.iloc[sorted(rng.choice(len(pool), size=min(n_targets, len(pool)), replace=False))]
    import random as _r
    abl = base.Ablation("stepdist", k_pe=0, frac_bridge=0.0)
    rows = []; t0 = time.time()
    for n_i, (_, r) in enumerate(pick.iterrows()):
        t = {kk: float(r[kk]) for kk in KEYS}
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(0); G = G.copy(); n = G.number_of_nodes()
        w = float(np.abs(res).max()); rr = _r.Random(0)
        for st in range(steps):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool_c = cands if len(cands) <= k else rr.sample(cands, k)
            bsw, bsc = None, 1e9
            for sw in pool_c:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                sc = float(np.abs(env.residuals(G)).max())
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                if sc < bsc: bsc, bsw = sc, sw
            base.apply_swap(G, bsw)
            w_new = float(np.abs(env.residuals(G)).max())
            rows.append(dict(target=str(r.get("label", n_i)), source=r.get("source", "?"), step=st,
                             w_before=round(w, 4), dW=round(w - w_new, 4)))
            w = w_new
        log.info(f"  [stepdist {n_i+1}/{len(pick)}] w_end={w:.2f} ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"wrote {p.name} ({len(rows)} steps)")


def wilson(kk, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    ph = kk / n; dn = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / dn; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / dn
    return (max(0.0, c - h), min(1.0, c + h))


def aggregate(tag):
    shards = sorted(R.glob(f"{d5_io.run_id(EXP, tag)}_raw_shard*.csv"))
    if not shards:
        print("[aggregate] no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values("idx").reset_index(drop=True)
    df.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    n = len(df); r10 = int(df["rec_u10"].sum()); lo, hi = wilson(r10, n)
    rate = 100 * r10 / max(n, 1)
    print(f"[aggregate] {tag}: n={n} rec_u10={r10} ({rate:.0f}%), 95% CI [{100*lo:.0f}, {100*hi:.0f}]%")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="b2")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=10)
    ap.add_argument("--budget", type=int, default=100_000); ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--stepdist", action="store_true"); ap.add_argument("--stepdist-targets", type=int, default=40)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        for sfx in ("targets.csv", "raw_shard0.csv", "stepdist.csv"):
            (R / f"{d5_io.run_id(EXP, 'smoke')}_{sfx}").unlink(missing_ok=True)
        build_targets("smoke", n_uniform=2, n_mix3=1)
        run_shard("smoke", 0, 1, 400, 2)
        run_stepdist("smoke", n_targets=2, steps=6, k=4)
        df = aggregate("smoke")
        assert df is not None and len(df) == 3 and df["rec_u10"].isin([0, 1]).all() and (df["n_eval"] > 0).all()
        log.info("SMOKE OK"); return
    if a.stepdist:
        d5_io.save_manifest(EXP, a.tag + "_stepdist", dict(n_targets=a.stepdist_targets))
        run_stepdist(a.tag, n_targets=a.stepdist_targets); return
    d5_io.save_manifest(EXP, a.tag, dict(shard=a.shard, nshards=a.nshards, budget=a.budget, restarts=a.restarts))
    run_shard(a.tag, a.shard, a.nshards, a.budget, a.restarts)


if __name__ == "__main__":
    main()
