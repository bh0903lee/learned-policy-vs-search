import argparse, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d5_26_scaling as base26
import exp_d5_1_beam as B
import chdgn.metrics as CM
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-62")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
EXP = "exp_d5_62"; KEYS = base.KEYS; TOL = base.TOL
_CNM = CM.METRIC_FUNCTIONS["modularity"]


def _louvain_modularity(G):
    try:
        comms = nx.community.louvain_communities(G, seed=0)
        return nx.algorithms.community.quality.modularity(G, comms)
    except Exception:
        return 0.0


def set_q(impl):
    CM.METRIC_FUNCTIONS["modularity"] = _CNM if impl == "cnm" else _louvain_modularity


def _shuffled(G, rng):
    n = G.number_of_nodes()
    perm = rng.permutation(n)
    return nx.relabel_nodes(G, {i: int(perm[i]) for i in range(n)}, copy=True)


def _worst_scaled_of(G, target, band):
    m = CM.compute_metrics(G, KEYS)
    res = np.array([(m[k] - target[k]) / TOL[k] for k in KEYS], np.float32)
    return B.worst_scaled(res, band)


def collect_states(n_graphs, n_targets, seed):
    targets = e37.sample_targets(n_targets, seed=1000 + seed)
    per = max(1, n_graphs // len(targets))
    abl = d0.D0Config(encoder="gcn", pe="none").cand_cfg()
    rr = random.Random(1234 + seed)
    out = []
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(2000 + seed * 100 + ti); G = G.copy(); n = G.number_of_nodes()
        for _ in range(per):
            if len(out) >= n_graphs: break
            out.append((G.copy(), t))
            cands, _ = base.candidates_for(G, n, abl)
            if not cands: break
            base.apply_swap(G, rr.choice(cands))
        if len(out) >= n_graphs: break
    return out


def run_qnoise(states, reps, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_qnoise.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    rows = []
    for gi, (G, _t) in enumerate(states):
        rng = np.random.default_rng(100 + gi)
        q_cnm = [float(_CNM(_shuffled(G, rng))) for _ in range(reps)]
        q_lou = []
        for rep in range(reps):
            Gs = _shuffled(G, rng)
            try:
                comms = nx.community.louvain_communities(Gs, seed=rep)
                q_lou.append(float(nx.algorithms.community.quality.modularity(Gs, comms)))
            except Exception:
                q_lou.append(0.0)
        rows.append(dict(graph=gi, q_cnm_mean=np.mean(q_cnm), q_cnm_sd=np.std(q_cnm, ddof=1),
                         q_cnm_range=np.max(q_cnm) - np.min(q_cnm),
                         q_lou_mean=np.mean(q_lou), q_lou_sd=np.std(q_lou, ddof=1),
                         q_lou_range=np.max(q_lou) - np.min(q_lou)))
        if (gi + 1) % 10 == 0: log.info(f"  [qnoise] {gi+1}/{len(states)}")
    pd.DataFrame(rows).round(6).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


def run_labelnoise(states, k_cand, reps, band_name, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_labelnoise.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    band = base26.get_band(band_name)
    rows = []
    for gi, (G, t) in enumerate(states):
        rng = np.random.default_rng(200 + gi)
        random.seed(300 + gi)
        cands = base.sample_candidates(G, k_cand)
        for si, sw in enumerate(cands):
            a, b, c, d = sw
            G2 = G.copy(); G2.remove_edge(a, b); G2.remove_edge(c, d); G2.add_edge(a, d); G2.add_edge(c, b)
            if not nx.is_connected(G2): continue
            for impl in ("cnm", "louvain"):
                set_q(impl)
                labs = []
                for rep in range(reps):
                    w0 = _worst_scaled_of(_shuffled(G, rng), t, band)
                    w1 = _worst_scaled_of(_shuffled(G2, rng), t, band)
                    labs.append(w0 - w1)
                rows.append(dict(graph=gi, swap=si, impl=impl, lab_mean=np.mean(labs),
                                 lab_sd=np.std(labs, ddof=1), lab_range=np.max(labs) - np.min(labs)))
            set_q("cnm")
        log.info(f"  [labelnoise] graph {gi+1}/{len(states)}")
    pd.DataFrame(rows).round(6).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


def run_r2cell(n_targets, n_states, k_cand, band_name, size, n_data, epochs, seed, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_r2cell.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    band = base26.get_band(band_name)
    targets = e37.sample_targets(n_targets, seed=1000 + seed)
    rows = []
    for impl in ("cnm", "louvain"):
        set_q(impl); t0 = time.time()
        log.info(f"[r2cell {impl}] collecting {n_states} states (k_cand={k_cand})…")
        states, pairs = base26.collect_pairs(targets, band, n_states, k_cand, seed)
        sub = pairs if n_data >= len(pairs) else [pairs[i] for i in
              np.random.default_rng(seed).choice(len(pairs), n_data, replace=False)]
        lin = base26._linear_r2(states, sub, "none")
        r = base26.train_eval_cell(states, sub, size, False, "none", epochs, seed)
        rows.append(dict(impl=impl, size=size, n_states=len(states), n_pairs=len(sub),
                         epochs=epochs, band=band_name, r2=round(r["r2"], 4),
                         linear_r2=round(lin, 4), n_params=r["n_params"], secs=round(time.time() - t0, 1)))
        log.info(f"[r2cell {impl}] R²={r['r2']:+.4f} linear={lin:+.4f} ({time.time()-t0:.0f}s)")
    set_q("cnm")
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


def aggregate(tag):
    pq = R / f"{d5_io.run_id(EXP, tag)}_qnoise.csv"
    pl = R / f"{d5_io.run_id(EXP, tag)}_labelnoise.csv"
    if not (pq.exists() and pl.exists()):
        return
    ln = pd.read_csv(pl)
    ceil = {}
    for impl, g in ln.groupby("impl"):
        vn = float((g["lab_sd"] ** 2).mean()); vs = float(g["lab_mean"].var(ddof=1))
        ceil[impl] = 1 - vn / max(vs, 1e-12)
    print(f"[aggregate] ceiling={ {k: round(v,3) for k,v in ceil.items()} }")
    return ceil


def run(n_graphs, n_targets, reps_q, k_cand, reps_lab, band_name, n_states, n_data, size, epochs, seed, tag):
    d5_io.save_manifest(EXP, tag, dict(n_graphs=n_graphs, n_targets=n_targets, reps_q=reps_q, k_cand=k_cand,
                                       reps_lab=reps_lab, band=band_name, n_states=n_states, n_data=n_data,
                                       size=size, epochs=epochs, seed=seed))
    t0 = time.time()
    states = collect_states(n_graphs, n_targets, seed)
    log.info(f"states={len(states)} ({time.time()-t0:.0f}s)")
    run_qnoise(states, reps_q, tag)
    run_labelnoise(states, k_cand, reps_lab, band_name, tag)
    run_r2cell(n_targets, n_states, k_cand, band_name, size, n_data, epochs, seed, tag)
    aggregate(tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-graphs", type=int, default=50); ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--reps-q", type=int, default=20); ap.add_argument("--k-cand", type=int, default=8)
    ap.add_argument("--reps-lab", type=int, default=6); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--n-states", type=int, default=300); ap.add_argument("--n-data", type=int, default=2000)
    ap.add_argument("--size", type=str, default="small"); ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", type=str, default="x3")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        for sfx in ("qnoise", "labelnoise", "r2cell"):
            (R / f"{d5_io.run_id(EXP, 'smoke')}_{sfx}.csv").unlink(missing_ok=True)
        run(6, 2, 4, 4, 3, "u0.4", 30, 200, "tiny", 5, 0, "smoke")
        log.info("SMOKE OK"); return
    run(a.n_graphs, a.n_targets, a.reps_q, a.k_cand, a.reps_lab, a.band, a.n_states, a.n_data,
        a.size, a.epochs, a.seed, a.tag)


if __name__ == "__main__":
    main()
