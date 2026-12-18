import argparse, glob, logging, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_io
import exp_d5_13_unified_benchmark as UNI
from chdgn.stages.stage1_degree import _sample_powerlaw_degree_sequence, _make_graphical

log = logging.getLogger("d5_48")
EXP = "exp_d5_48"
STAGE_CAPS = {"stage2": {"max_iterations": 2000}, "stage3": {"max_iterations": 1500},
              "stage4": {"max_iterations": 600}, "stage5": {"max_iterations": 500},
              "stage6": {"max_iterations": 1500}}
KEYS = base.KEYS
FAMILIES_A = ["ws", "er", "pl_g3.0", "pl_g2.5", "pl_g2.1"]
EDGELIST_DIR = ROOT / "real_networks" / "edgelists"
STATS_CSV = ROOT / "real_networks" / "network_stats.csv"
SCENARIOS = list(base.SCENARIOS.values())


def _seeded_powerlaw_seq(n, gamma, rng, k_min=1):
    k_max = max(k_min + 1, min(int(n ** (1 / (gamma - 1))) + 1, n // 4))
    ks = np.arange(k_min, k_max + 1, dtype=float)
    probs = ks ** (-gamma); probs /= probs.sum()
    return rng.choice(ks.astype(int), size=n, p=probs)


def _rescale_and_fix(seq, tgt_sum, n):
    dmax = n // 4
    seq = np.array(seq, float)
    seq = np.clip(seq, 1, dmax)
    if seq.sum() > 0:
        seq = np.maximum(1, np.round(seq * tgt_sum / seq.sum())).astype(int)
    seq = np.clip(seq, 1, dmax).tolist()
    seq = _make_graphical(seq)
    while len(seq) < n:
        seq.append(1)
    seq = seq[:n]
    for _ in range(8000):
        s = sum(seq)
        if s == tgt_sum and nx.is_graphical(seq):
            break
        order = np.argsort(seq)
        if s < tgt_sum:
            for i in order[::-1]:
                if seq[i] < dmax:
                    seq[i] += 1; break
        else:
            for i in order:
                if seq[i] > 1:
                    seq[i] -= 1; break
    if sum(seq) % 2 != 0:
        for i in np.argsort(seq)[::-1]:
            if seq[i] < dmax:
                seq[i] += 1; break
    seq = _make_graphical(seq)
    while len(seq) < n:
        seq.append(1)
    return seq[:n]


def make_degseq(family, N, kbar, seed):
    random.seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tgt_sum = int(round(kbar * N)); tgt_sum += tgt_sum % 2
    if family == "regular":
        return [kbar] * N
    elif family == "ws":
        G = nx.watts_strogatz_graph(N, kbar, 0.3, seed=seed)
        seq = [d for _, d in G.degree()]
    elif family == "er":
        G = nx.gnm_random_graph(N, tgt_sum // 2, seed=seed)
        seq = [max(1, d) for d in (d for _, d in G.degree())]
    elif family.startswith("pl_g"):
        seq = _seeded_powerlaw_seq(N, float(family[4:]), rng)
    else:
        raise ValueError(f"unknown family {family}")
    return _rescale_and_fix(seq, tgt_sum, N)


def load_real_degseq(label):
    G = nx.read_edgelist(EDGELIST_DIR / f"{label}.edgelist", nodetype=int)
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G = nx.convert_node_labels_to_integers(G)
    return [d for _, d in G.degree()]


def sigma_e2(seq):
    d = np.array(seq, float); w = d / d.sum(); mean = (w * d).sum()
    return float((w * (d - mean) ** 2).sum())


def gen_targets(n_targets, seed_base):
    out = []
    for i in range(n_targets):
        sc = dict(SCENARIOS[i % len(SCENARIOS)])
        spec = base.make_spec(sc)
        env = base.SwapEnv(spec, forward_sweep=True)
        G, _ = env.reset(seed_base + i)
        out.append(e37.target_from(G))
    return out


def r_binding_and_initres(especs, seed, greedy_k, T):
    import d0_common as d0
    cand_abl = d0.D0Config(encoder="gcn", pe="none", frac_bridge=0.0).cand_cfg()
    tot, rbind, init = 0, 0, []
    for ti, sp in enumerate(especs):
        env = base.SwapEnv(sp, forward_sweep=True)
        G, res = env.reset(7000 + seed + ti); G = G.copy(); n = G.number_of_nodes()
        init.append(float(np.max(np.abs(res))))
        for _ in range(T):
            tot += 1
            if int(np.argmax(np.abs(res))) == 4:
                rbind += 1
            cands, _ = base.candidates_for(G, n, cand_abl)
            if len(cands) < 2:
                break
            idx = d0.greedy_select(env, G, res, cands, None, greedy_k)
            base.apply_swap(G, cands[idx]); res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
    return round(100 * rbind / max(tot, 1), 1), round(float(np.mean(init)), 3)


def run_cell_a(family, seed, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    N, kbar = 200, 6
    base.N_NODES = N; base.AVG_DEG = float(kbar); base.STAGE_CFG = dict(STAGE_CAPS)
    D = make_degseq(family, N, kbar, seed)
    base.DEGREE_SEQ = D
    s2 = sigma_e2(D)
    try:
        d5_io.save_manifest(EXP, tag, dict(seed=seed, family=family, N=N, kbar=kbar, sigma_e2=round(s2, 2),
                                           methods=methods, train_targets=train_targets, eval_targets=eval_targets,
                                           episodes=episodes, greedy_k=greedy_k, T=T, stage_caps=STAGE_CAPS))
        ttargets = gen_targets(train_targets, 1000 + seed)
        etargets = gen_targets(eval_targets, 7000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        rbind, init_res = r_binding_and_initres(especs, seed, greedy_k, T)
        rows, t0 = [], time.time()
        for method in methods:
            holder = [None]
            try:
                roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
            except Exception as e:
                log.error(f"[a {family} s{seed}] {method} FAILED: {e}"); continue
            for b in UNI.BANDS:
                rows.append(dict(exp=EXP, tag=tag, mode="a", seed=seed, family=family, N=N, kbar=kbar,
                                 sigma_e2=round(s2, 2), init_res=round(init_res, 3), r_binding=rbind,
                                 method=method, family_m=UNI.FAMILY[method], band=b, sat_rate=sat[b]))
            log.info(f"[a {family} s{seed} σe²={s2:.0f}] {method:14s} u0.4={sat['u0.4']} u0.3={sat['u0.3']} "
                     f"u0.2={sat['u0.2']} rbind={rbind}% ({time.time()-t0:.0f}s)")
    finally:
        base.DEGREE_SEQ = None
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_a_{family}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows)")
    return df


def run_cell_b(label, seed, warm, methods, episodes, greedy_k, T, tag):
    stats = pd.read_csv(STATS_CSV).set_index("label")
    if label not in stats.index:
        log.error(f"[b] unknown label {label}"); return None
    row = stats.loc[label]
    target = {k: float(row[k]) for k in KEYS}
    D = load_real_degseq(label)
    N = len(D); kbar_real = 2 * len(nx.havel_hakimi_graph(D).edges()) / N
    base.N_NODES = N; base.AVG_DEG = float(kbar_real); base.STAGE_CFG = dict(STAGE_CAPS)
    if warm == "own":
        base.DEGREE_SEQ = D
    else:
        base.DEGREE_SEQ = None
        base.AVG_DEG = float(max(2, int(round(kbar_real / 2)) * 2))
    s2 = sigma_e2(D)
    try:
        d5_io.save_manifest(EXP, tag, dict(seed=seed, label=label, warm=warm, N=N, kbar=round(kbar_real, 2),
                                           sigma_e2=round(s2, 2), methods=methods, episodes=episodes, T=T))
        ttargets = gen_targets(8, 1000 + seed) if warm == "own" else e37.sample_targets(8, seed=1000 + seed, kbar=int(base.AVG_DEG), N=N)
        especs = [base.make_spec(target)] * 10
        rows, t0 = [], time.time()
        for method in methods:
            holder = [None]
            try:
                roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
            except Exception as e:
                log.error(f"[b {label} {warm} s{seed}] {method} FAILED: {e}"); continue
            for b in UNI.BANDS:
                rows.append(dict(exp=EXP, tag=tag, mode="b", seed=seed, label=label, warm=warm, N=N,
                                 kbar=round(kbar_real, 2), sigma_e2=round(s2, 2),
                                 method=method, band=b, sat_rate=sat[b]))
            log.info(f"[b {label} {warm} s{seed}] {method:14s} u1.0={sat['u1.0']} u0.6={sat['u0.6']} "
                     f"u0.4={sat['u0.4']} ({time.time()-t0:.0f}s)")
    finally:
        base.DEGREE_SEQ = None
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_b_{label}_{warm}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows)")
    return df


def ladder_stats(raw, band="u0.4"):
    from scipy import stats as st
    piv = (raw[raw.band == band]
           .pivot_table(index=["family", "seed"], columns="method", values="sat_rate")
           .join(raw.groupby(["family", "seed"])[["sigma_e2", "r_binding"]].first()))
    piv["niche"] = piv["value_fiedler"] - piv["random"]
    piv["gap"] = piv["greedy"] - piv["random"]
    rows = []
    for fam, g in piv.groupby("family"):
        rows.append(dict(family=fam, n_seeds=len(g), sigma_e2=round(g.sigma_e2.mean(), 1),
                         r_binding=round(g.r_binding.mean(), 1),
                         gap=round(g.gap.mean(), 1), gap_se=round(g.gap.sem(), 1),
                         p_gap=round(float(st.ttest_rel(g.greedy, g["random"]).pvalue), 4),
                         niche=round(g.niche.mean(), 1), niche_se=round(g.niche.sem(), 1),
                         p_niche=round(float(st.ttest_rel(g.value_fiedler, g["random"]).pvalue), 3)))
    tab = pd.DataFrame(rows).sort_values("sigma_e2")
    r, p = st.pearsonr(np.log(piv.sigma_e2), piv.niche)
    print(f"\n[ladder] niche vs log σe² (n={len(piv)} seed-points): r={r:.3f}, p={p:.3f}")
    print(f"[ladder] gap range {tab.gap.min():+.1f}..{tab.gap.max():+.1f} pp | "
          f"min p_niche={tab.p_niche.min():.3f} | r-binding {tab.r_binding.iloc[0]:.0f}%→{tab.r_binding.iloc[-1]:.0f}%")
    return tab


def aggregate(tag):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    mode = raw["mode"].iloc[0]
    gcols = ["family"] if mode == "a" else ["label", "warm"]
    out = []
    for key, g in raw.groupby(gcols + ["method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = per_seed.shape[0]; sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        d = dict(zip(gcols + ["method", "band"], key))
        d["sigma_e2"] = round(float(g.groupby("seed")["sigma_e2"].first().mean()), 2)
        d.update(n_seeds=S, sat_rate=round(float(per_seed.mean()), 1),
                 sat_rate_se=round(sd / math.sqrt(S), 1) if S > 1 else 0.0)
        if mode == "a":
            d["r_binding"] = round(float(g["r_binding"].mean()), 1)
        out.append(d)
    summ = pd.DataFrame(out)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] {tag}: {len(files)} cells, mode={mode}")
    if mode == "a":
        print("\n=== (a) σe² ladder @u0.4: paired over seeds ===\n" + ladder_stats(raw).to_string(index=False))
    else:
        piv = summ[summ.band == "u0.4"].pivot_table(index="label", columns=["warm", "method"], values="sat_rate")
        print("\n=== (b) sat_rate @u0.4 own vs ws ===\n" + piv.to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["a", "b"], default="a")
    ap.add_argument("--family", type=str, default="ws")
    ap.add_argument("--label", type=str, default="dolphins")
    ap.add_argument("--warm", choices=["own", "ws"], default="own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--train-targets", type=int, default=10)
    ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="ws_a")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.smoke:
        log.info("SMOKE: (a) ws + pl_g2.1, 1 seed, reduced")
        for fam in ["ws", "pl_g2.1"]:
            run_cell_a(fam, 0, ["random", "greedy"], 3, 3, 8, 4, 15, "smoke_a")
        log.info("SMOKE: (b) dolphins own vs ws")
        for w in ["own", "ws"]:
            run_cell_b("dolphins", 0, w, ["random", "greedy"], 8, 4, 15, "smoke_b")
        aggregate("smoke_a"); aggregate("smoke_b"); log.info("SMOKE OK"); return
    if a.mode == "a":
        run_cell_a(a.family, a.seed, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)
    else:
        run_cell_b(a.label, a.seed, a.warm, methods, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
