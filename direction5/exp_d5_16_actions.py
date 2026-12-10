"""
exp_d5_16 — alternative ACTIONS expand the feasible region? (user idea; NewExp §4 [2-1] "feasibility vs budget" probe)

Hypothesis: the infeasible metric regions (260712_타깃재실험.md §3) exist BECAUSE the only action is
degree-PRESERVING double-edge swap → all reachable graphs share the fixed ⟨k⟩=6 (near-regular) degree
sequence. Targets that need a DIFFERENT degree structure (soft-RGG/Holme-Kim-like: high C, high Q, high r,
degree-heterogeneous) are unreachable. Introducing degree-CHANGING actions should EXPAND feasibility.

Action sets (all start from the SAME Stage1 ⟨k⟩=6 warm-start, forward_sweep=False to avoid spinning on
infeasible targets), greedily minimize worst-scaled = max_k|res_k|:
  A0_swap      : double-edge swap only        (degree-preserving, current)  -> stays at ⟨k⟩=6 near-regular
  A1_rewire    : + single-edge rewire (move one endpoint) -> changes 2 degrees, preserves m/⟨k⟩ (degree-heterogeneity)
  A2_adddel    : + edge add / delete           -> changes m and ⟨k⟩ (density -> breaks C-Q-λ₂ wall via density)

For each (target-source, action-set): run greedy for `budget` steps, record feasibility (reached u1.0) +
best worst-scaled + final ⟨k⟩. Compare A0<A1<A2 feasibility gain, esp. on INFEASIBLE mix3 targets.
★Distinguishes degree-constraint-limited targets (recovered by A1/A2) from Cheeger-limited (never reached).

NOTE: degree-changing actions break the degree-preserving novelty (NewExp §4: "배제(core), budget ablation only").
This is a CHARACTERIZATION probe (how much of the wall is degree-constraint vs Cheeger), not a proposed method.

Usage: smoke: PY exp_d5_16_actions.py --smoke ; run: PY exp_d5_16_actions.py --n 12 --budget 50 --tag act
"""
import argparse, logging, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_targets as dtg
import d5_io

log = logging.getLogger("d5_16")
EXP = "exp_d5_16"
ACTION_SETS = {"A0_swap": set(), "A1_rewire": {"rewire"}, "A2_adddel": {"rewire", "adddel"}}
CAND = base.Ablation("act", k_pe=0, frac_bridge=0.0)


def worst(res):
    return float(np.abs(np.asarray(res, np.float32)).max())


# ── operations (apply / revert) ──────────────────────────────────────────────
def gen_ops(G, extra, k, rng):
    ops = []
    for sw in base.sample_candidates(G, k):          # double-swap (degree-preserving)
        ops.append(("swap", sw))
    nodes = list(G.nodes())
    if "rewire" in extra:                            # move one endpoint of an edge (changes 2 degrees, keeps m)
        edges = list(G.edges())
        for _ in range(k):
            u, v = edges[rng.randrange(len(edges))]
            w = nodes[rng.randrange(len(nodes))]
            if w != u and w != v and not G.has_edge(u, w):
                ops.append(("rewire", (u, v, w)))
    if "adddel" in extra:                            # add a non-edge / delete an edge (changes m, ⟨k⟩)
        edges = list(G.edges())
        for _ in range(max(1, k // 2)):
            e = edges[rng.randrange(len(edges))]
            ops.append(("del", (e[0], e[1])))
            u, w = nodes[rng.randrange(len(nodes))], nodes[rng.randrange(len(nodes))]
            if u != w and not G.has_edge(u, w):
                ops.append(("add", (u, w)))
    return ops


def apply_op(G, op):
    t, p = op
    if t == "swap":
        a, b, c, d = p; G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
    elif t == "rewire":
        u, v, w = p; G.remove_edge(u, v); G.add_edge(u, w)
    elif t == "add":
        G.add_edge(p[0], p[1])
    elif t == "del":
        G.remove_edge(p[0], p[1])


def revert_op(G, op):
    t, p = op
    if t == "swap":
        a, b, c, d = p; G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    elif t == "rewire":
        u, v, w = p; G.remove_edge(u, w); G.add_edge(u, v)
    elif t == "add":
        G.remove_edge(p[0], p[1])
    elif t == "del":
        G.add_edge(p[0], p[1])


def greedy_actions(spec, extra, budget, k, seed):
    """Greedy worst-scaled minimization from a Stage1 ⟨k⟩=6 start using the allowed action set."""
    env = base.SwapEnv(spec, forward_sweep=False)      # Stage1 only (fast, no spinning on infeasible targets)
    G, res = env.reset(seed); G = G.copy()
    rng = random.Random(seed * 31 + 7)
    best = worst(res)
    for _ in range(budget):
        if best <= 1.0:
            break
        ops = gen_ops(G, extra, k, rng)
        if not ops:
            break
        bop, bsc = None, 1e9
        for op in ops:
            apply_op(G, op)
            sc = worst(env.residuals(G)) if nx.is_connected(G) else 1e9   # metrics need connected
            revert_op(G, op)
            if sc < bsc:
                bsc, bop = sc, op
        if bop is None or bsc >= 1e8:
            break
        apply_op(G, bop); res = env.residuals(G); best = min(best, worst(res))
    kbar = 2 * G.number_of_edges() / G.number_of_nodes()
    return best, int(best <= 1.0), round(kbar, 2)


def run(n, source, budget, k, seed, tag):
    d5_io.save_manifest(EXP, tag, dict(n=n, source=source, budget=budget, k=k, seed=seed,
                                       action_sets=list(ACTION_SETS)))
    targets = dtg.sample_targets(n, 7000 + seed, source=source)
    rows = []
    t0 = time.time()
    for ti, tp in enumerate(targets):
        spec = base.make_spec(tp)
        for aname, extra in ACTION_SETS.items():
            b, feas, kbar = greedy_actions(spec, extra, budget, k, seed * 1000 + ti)
            rows.append({**d5_io.meta_cols(EXP, tag, seed, source=source, action_set=aname, target=ti,
                                           budget=budget, k=k),
                         "best_worst": round(b, 3), "feasible_u1": feas, "kbar_final": kbar})
        log.info(f"[{source} tgt{ti+1}/{n}] A0/A1/A2 feas="
                 f"{[r['feasible_u1'] for r in rows[-3:]]} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_{source}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag=""):
    import glob
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (src, a), g in raw.groupby(["source", "action_set"]):
        out.append({"source": src, "action_set": a, "n": len(g),
                    "feasible_pct": round(100 * g["feasible_u1"].mean(), 1),
                    "best_worst_median": round(float(g["best_worst"].median()), 2),
                    "kbar_final_mean": round(float(g["kbar_final"].mean()), 2)})
    summ = pd.DataFrame(out).sort_values(["source", "action_set"])
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] {raw['source'].nunique()} sources x {raw['action_set'].nunique()} action-sets")
    piv = summ.pivot(index="source", columns="action_set", values="feasible_pct")
    print("\n=== feasible % (reach u1.0) by source x action-set (↑ with richer actions = wall was degree-limited) ===")
    print(piv.to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--source", type=str, default="mix3", choices=["ws", "soft_rgg", "sbm", "holme_kim", "mix3"])
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="act")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: n=2, budget=15, source=mix3")
        df = run(2, "mix3", budget=15, k=4, seed=0, tag="smoke")
        assert set(df["action_set"]) == set(ACTION_SETS), "missing action set"
        aggregate("smoke"); log.info("SMOKE OK"); return
    run(a.n, a.source, a.budget, a.k, a.seed, a.tag)


if __name__ == "__main__":
    main()
