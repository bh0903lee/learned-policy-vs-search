"""
exp_d5_17 — is "greedy-infeasible" actually STRUCTURAL infeasibility? (user methodological point)

Caveat (user): greedy failing to reach a target does NOT prove mathematical infeasibility. Two cases:
  (1) truly structurally impossible, or (2) possible but greedy didn't find it.
To strengthen the structural claim, test greedy-infeasible mix3 targets with (a) a STRONGER optimizer —
BEAM search (multi-step lookahead) — and (b) PLATEAU analysis (does best worst-scaled flatten = wall,
or keep descending = just needs more search?). If beam ALSO fails AND best-worst plateaus, structural
infeasibility is much better supported.

For each greedy-infeasible mix3 target (+ feasible controls): run
  - greedy (double-swap) recording the best-worst-scaled TRAJECTORY -> plateau slope over last steps.
  - beam search (width b, depth via budget) over double-swaps -> best worst-scaled reached, feasible?
Output: beam feasible% and plateau (Δbest over last 20% of steps) for infeasible vs feasible targets.

Usage: smoke: PY exp_d5_17_plateau_beam.py --smoke ; run: PY exp_d5_17_plateau_beam.py --n 12 --seed 0 --tag pb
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

log = logging.getLogger("d5_17")
EXP = "exp_d5_17"
CAND = base.Ablation("pb", k_pe=0, frac_bridge=0.0)


def worst(res):
    return float(np.abs(np.asarray(res, np.float32)).max())


def greedy_traj(spec, budget, k, seed):
    """Greedy double-swap; returns best-worst-scaled trajectory (for plateau analysis)."""
    env = base.SwapEnv(spec, forward_sweep=False)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    rng = random.Random(seed * 31 + 3)
    best = worst(res); traj = [best]
    for _ in range(budget):
        cands = base.sample_candidates(G, k)
        if not cands:
            break
        bsw, bsc = None, 1e9
        for sw in cands:
            a, b, c, d = sw; G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            sc = worst(env.residuals(G)) if nx.is_connected(G) else 1e9
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
            if sc < bsc:
                bsc, bsw = sc, sw
        if bsw is None:
            break
        base.apply_swap(G, bsw); res = env.residuals(G); best = min(best, worst(res)); traj.append(best)
        if best <= 1.0:
            break
    return traj


def beam_search(spec, budget, b, k_expand, seed):
    """Beam search over double-swaps (multi-step lookahead, stronger than greedy). Returns best worst-scaled."""
    env = base.SwapEnv(spec, forward_sweep=False)
    G0, res0 = env.reset(seed); G0 = G0.copy(); n = G0.number_of_nodes()
    rng = random.Random(seed * 53 + 1)
    beam = [(worst(res0), G0.copy())]        # (score, graph)
    best = worst(res0)
    for _ in range(budget):
        cand_states = []
        for sc, G in beam:
            for sw in base.sample_candidates(G, k_expand):
                a, bb, c, d = sw
                H = G.copy()
                H.remove_edge(a, bb); H.remove_edge(c, d); H.add_edge(a, d); H.add_edge(c, bb)
                if nx.is_connected(H):
                    cand_states.append((worst(env.residuals(H)), H))
        if not cand_states:
            break
        cand_states.sort(key=lambda x: x[0])
        beam = cand_states[:b]
        best = min(best, beam[0][0])
        if best <= 1.0:
            break
    return best


def run(n, seed, budget, beam_b, k, tag):
    d5_io.save_manifest(EXP, tag, dict(n=n, seed=seed, budget=budget, beam_b=beam_b, k=k))
    targets = dtg.sample_targets(n, 7000 + seed, source="mix3")
    rows = []
    t0 = time.time()
    for ti, tp in enumerate(targets):
        spec = base.make_spec(tp)
        traj = greedy_traj(spec, budget, k, seed * 1000 + ti)
        g_best = traj[-1]
        g_feas = int(g_best <= 1.0)
        # plateau: mean improvement per step over last 30% of the trajectory (near 0 = plateaued/wall)
        tail = traj[int(len(traj) * 0.7):]
        plateau_slope = (tail[0] - tail[-1]) / max(len(tail) - 1, 1)
        b_best = beam_search(spec, budget, beam_b, k, seed * 1000 + ti)
        b_feas = int(b_best <= 1.0)
        rows.append({**d5_io.meta_cols(EXP, tag, seed, target=ti, budget=budget, beam_b=beam_b, k=k),
                     "greedy_best": round(g_best, 3), "greedy_feas": g_feas,
                     "beam_best": round(b_best, 3), "beam_feas": b_feas,
                     "plateau_slope": round(plateau_slope, 4), "n_steps": len(traj) - 1})
        log.info(f"[tgt{ti+1}/{n}] greedy_best={g_best:.2f}(feas{g_feas}) beam_best={b_best:.2f}(feas{b_feas}) "
                 f"plateau_slope={plateau_slope:.3f} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag=""):
    import glob
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print(f"[aggregate] no files"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    # split by greedy feasibility: does beam recover any greedy-infeasible? do infeasible plateau?
    for lab, g in raw.groupby(raw["greedy_feas"] == 1):
        name = "greedy-FEASIBLE" if lab else "greedy-INFEASIBLE"
        print(f"\n== {name} (n={len(g)}) ==")
        print(f"  beam feasible: {100*g['beam_feas'].mean():.0f}%  (does stronger optimizer recover them?)")
        print(f"  greedy_best median: {g['greedy_best'].median():.2f}  beam_best median: {g['beam_best'].median():.2f}")
        print(f"  plateau_slope median: {g['plateau_slope'].median():.4f}  (near 0 = plateaued = wall evidence)")
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    return raw


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--beam-b", type=int, default=6)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--tag", type=str, default="pb")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: n=2, budget=15, beam_b=4")
        df = run(2, 0, budget=15, beam_b=4, k=4, tag="smoke")
        assert {"greedy_best", "beam_best", "plateau_slope"}.issubset(df.columns)
        aggregate("smoke"); log.info("SMOKE OK"); return
    run(a.n, a.seed, a.budget, a.beam_b, a.k, a.tag)


if __name__ == "__main__":
    main()
