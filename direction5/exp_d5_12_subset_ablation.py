"""
exp_d5_12 — Constraint-SUBSET ablation for Paper A (characterize WHY/WHERE learning fails).

Question: how does the difficulty (and learning's ability to help) depend on WHICH metrics are jointly
constrained? Enumerate all 31 non-empty subsets S of the 5 metrics (2^5-1), and for each measure:
  random (floor), greedy (ceiling), BC (behaviour-cloning of greedy = program's strongest learner).
Hypotheses:
  (H-count)  greedy-random gap grows with |S| (more joint constraints = harder = more search headroom).
  (H-core)   difficulty is driven by WHICH metrics, esp. the Cheeger-coupled {modularity Q, spectral_gap λ₂}
             (d4_tightband _HARD=[0,0,1,1,0]) — NOT merely |S|. Subsets containing {Q,λ₂} are the hard core.
  (H-learn)  the fraction of the gap BC captures = (bc-random)/(greedy-random) shrinks toward 0 on the
             hard core → "learning viable for easy/small subsets, useless for the Cheeger-hard core".
This validates T6 (Cheeger) empirically and makes the negative ("learning can't beat greedy") mechanistic.

Metric masking: for subset S, masked_worst(res,S)=max_{k in S}|res_k|/factor_k; satisfied iff <=1.
  - random trajectory is subset-INDEPENDENT -> ONE rollout per (target,seed) covers all 31 subsets (free).
  - greedy is masked (greedy_select with w=mask(S)) -> per-subset rollout.
  - BC = masked DAgger-of-greedy (expert=masked greedy's choice), per-subset trained (clean, no shared-capacity
    confound). Reuses d4_1-style DAgger + d0_common (D0Policy, greedy_select) + d5_9 masked trick.

Shardable: --subset-ids selects which of the 31 subsets this process handles (parallelise across processes).
Eval on HELD-OUT targets (seed 7000+s) = unseen target vectors (same N=200, WS) -> mild generalization already.

Reproducibility (실험가이드2): torch seed fixed [R1]; mean±sd over seeds [R2]; aggregate side-effect-free [R4];
log to file [R6]; d5_io CSV + manifest. Standard 12-band grid [R8].

Usage:
  smoke : PY exp_d5_12_subset_ablation.py --smoke
  run   : PY exp_d5_12_subset_ablation.py --seed 0 --subset-ids all --episodes 150 --tag abl
  shard : PY exp_d5_12_subset_ablation.py --seed 0 --subset-ids "0 1 2 3" --tag abl   (subset 0..3 only)
  agg   : PY -c "import sys;sys.path.insert(0,'direction5');import exp_d5_12_subset_ablation as m;m.aggregate('abl')"
"""
import argparse, glob, logging, random, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_targets as dtg                            # pluggable target sources
import d0_common as d0
TARGET_SOURCE = "ws"                                # set via --target-source
import d4_tightband as TB
import d5_io

log = logging.getLogger("d5_12")
DEV = d0.DEV

EXP = "exp_d5_12"
METRICS = base.KEYS  # clustering, avg_path_length, modularity, spectral_gap, assortativity
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
# 31 non-empty subsets, ordered by size then lexicographic (stable ids for sharding)
SUBSETS = [tuple(c) for k in range(1, 6) for c in combinations(range(5), k)]  # len == 31
HARD = {2, 3}  # modularity, spectral_gap (Cheeger-coupled sticky metrics)


def get_band(bname):
    if bname in TB.BAND_DEFS:
        return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


def mask_of(subset):
    m = np.zeros(5, np.float32)
    for j in subset:
        m[j] = 1.0
    return m


def masked_worst(res, factors, subset):
    return max(abs(float(res[j])) / float(factors[j]) for j in subset)


def sat_masked(traj, factors, subset):
    return any(masked_worst(r, factors, subset) <= 1.0 for r in traj)


def subset_label(subset):
    return "+".join(METRICS[j][:4] for j in subset)  # e.g. "clus+modu"


# ── baselines: random (subset-free) and masked greedy (per subset) ───────────
def random_traj(spec, seed, T):
    """Subset-INDEPENDENT random-swap residual trajectory -> reused for all 31 subsets."""
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes(); abl = _CAND
    rr = random.Random(seed * 11 + 7)
    traj = [res.copy()]
    for _ in range(T):
        cands, _ = base.candidates_for(G, n, abl)
        if not cands:
            break
        base.apply_swap(G, cands[rr.randrange(len(cands))]); res = env.residuals(G); traj.append(res.copy())
    return traj


def greedy_traj(spec, seed, T, subset, greedy_k):
    """Masked greedy (w=mask(S)): optimise only the metrics in S. Subset-dependent."""
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes(); abl = _CAND
    w = mask_of(subset)
    traj = [res.copy()]
    for _ in range(T):
        cands, _ = base.candidates_for(G, n, abl)
        if not cands:
            break
        idx = d0.greedy_select(env, G, res, cands, w, greedy_k)
        base.apply_swap(G, cands[idx]); res = env.residuals(G); traj.append(res.copy())
    return traj


# ── BC: masked DAgger-of-greedy (per subset) ─────────────────────────────────
def train_bc(cfg, targets, subset, episodes, seed0, greedy_k, T):
    """Behaviour-cloning of the MASKED greedy expert (d4_1-style DAgger). Cross-entropy to greedy's choice,
    beta-annealed expert mixing for state coverage, early-stop on masked satisfaction of subset S."""
    torch.manual_seed(seed0)                                   # [R1]
    np.random.seed(seed0)
    specs = [base.make_spec(t) for t in targets]
    envs = [base.SwapEnv(sp, forward_sweep=True) for sp in specs]
    for i, e in enumerate(envs):
        e._start(seed0 + i)
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    pol = d0.D0Policy(in_dim, cfg).to(DEV)
    opt = torch.optim.Adam(pol.parameters(), lr=cfg.lr)
    w = mask_of(subset)
    accs = []
    for ep in range(episodes):
        ti = ep % len(envs); env = envs[ti]
        G, res = env.reset(seed0 + ti); G = G.copy(); n = G.number_of_nodes()
        beta = max(0.0, 1.0 - ep / (0.5 * episodes))
        losses, correct, steps = [], 0, 0
        for _ in range(T):
            fp = d0._forward_pass(pol, G, n, res, cfg, None, sign_flip=True)
            if fp is None:
                break
            h, cands, cf = fp
            if len(cands) < 2:
                break
            scores = pol.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf, None)
            exp_idx = d0.greedy_select(env, G, res, cands, w, greedy_k)      # MASKED expert
            losses.append(F.cross_entropy(scores.unsqueeze(0), torch.tensor([exp_idx], device=DEV)))
            correct += int(scores.argmax().item() == exp_idx); steps += 1
            act = exp_idx if random.random() < beta else int(scores.argmax().item())
            base.apply_swap(G, cands[act]); res = env.residuals(G)
            if masked_worst(res, np.ones(5, np.float32), subset) <= 1.0:      # masked solve at TOL (factor 1)
                break
        if losses:
            loss = torch.stack(losses).mean(); opt.zero_grad(); loss.backward(); opt.step()
            accs.append(correct / max(steps, 1))
    imit_acc = 100 * np.mean(accs[-50:]) if accs else 0.0
    return pol, imit_acc


def learned_traj(pol, spec, cfg, seed, T):
    """Deterministic argmax rollout of a trained policy -> residual trajectory (subset-independent form,
    but the policy itself was trained for a specific subset)."""
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    traj = [res.copy()]
    for _ in range(T):
        fp = d0._forward_pass(pol, G, n, res, cfg, None, sign_flip=False)
        if fp is None:
            break
        h, cands, cf = fp
        with torch.no_grad():
            scores = pol.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf, None)
            idx = int(scores.argmax().item())
        base.apply_swap(G, cands[idx]); res = env.residuals(G); traj.append(res.copy())
    return traj


_CAND = None  # set in run() from cfg


def run(seed, subset_ids, train_targets, eval_targets, episodes, greedy_k, T, tag):
    global _CAND
    cfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True)  # lookahead helps imitate 1-step greedy
    cfg.T = T
    _CAND = cfg.cand_cfg()
    d5_io.save_manifest(EXP, tag, dict(seed=seed, subset_ids=subset_ids, train_targets=train_targets,
                                       eval_targets=eval_targets, episodes=episodes, greedy_k=greedy_k, T=T,
                                       n_subsets=len(SUBSETS), bands=BANDS))
    ttargets = dtg.sample_targets(train_targets, 1000 + seed, source=TARGET_SOURCE)
    etargets = dtg.sample_targets(eval_targets, 7000 + seed, source=TARGET_SOURCE)
    especs = [base.make_spec(t) for t in etargets]
    # random trajectories (subset-free) computed ONCE, reused for every subset
    rand_trajs = [random_traj(sp, 7000 + seed + ti, T) for ti, sp in enumerate(especs)]
    rows = []
    t0 = time.time()
    for sid in subset_ids:
        S = SUBSETS[sid]
        # train BC for this subset
        pol, imit = train_bc(cfg, ttargets, S, episodes, seed0=100 + seed * 1000 + sid, greedy_k=greedy_k, T=T)
        # per eval target: greedy + bc trajectories (random already have)
        greedy_trajs = [greedy_traj(sp, 7000 + seed + ti, T, S, greedy_k) for ti, sp in enumerate(especs)]
        bc_trajs = [learned_traj(pol, sp, cfg, 7000 + seed + ti, T) for ti, sp in enumerate(especs)]
        for b in BANDS:
            factors = get_band(b)[0]
            r_sat = np.mean([sat_masked(tr, factors, S) for tr in rand_trajs])
            g_sat = np.mean([sat_masked(tr, factors, S) for tr in greedy_trajs])
            b_sat = np.mean([sat_masked(tr, factors, S) for tr in bc_trajs])
            rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, subset_id=sid,
                                           subset=subset_label(S), k=len(S), has_hard=int(bool(set(S) & HARD)),
                                           episodes=episodes, greedy_k=greedy_k, T=T, eval_targets=eval_targets),
                         "random": round(100 * r_sat, 1), "greedy": round(100 * g_sat, 1),
                         "bc": round(100 * b_sat, 1), "bc_imit_acc": round(imit, 1)})
        log.info(f"[seed{seed} subset {sid+1}/{len(SUBSETS)} {subset_label(S)} k={len(S)}] "
                 f"imit={imit:.0f}% ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}_sh{subset_ids[0]}-{subset_ids[-1]}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag=""):
    """Side-effect-free [R4]. Combines all shards/seeds -> _raw and _summary. Captured fraction of gap by BC."""
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*_sh*.csv")))
    if not files:
        print(f"[aggregate] no shard files for tag='{tag}'")
        return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (sid, b), g in raw.groupby(["subset_id", "band"]):
        r, gr, bc = g["random"].mean(), g["greedy"].mean(), g["bc"].mean()
        gap = gr - r
        captured = (bc - r) / gap * 100 if gap > 1e-6 else np.nan   # % of greedy-random gap BC captures
        row0 = g.iloc[0]
        out.append({"subset_id": sid, "subset": row0["subset"], "k": row0["k"], "has_hard": row0["has_hard"],
                    "band": b, "n_seeds": g["seed"].nunique(),
                    "random": round(r, 1), "greedy": round(gr, 1), "bc": round(bc, 1),
                    "greedy_minus_random": round(gap, 1), "bc_minus_random": round(bc - r, 1),
                    "bc_captured_pct": round(captured, 1) if not np.isnan(captured) else np.nan,
                    "bc_imit_acc": round(g["bc_imit_acc"].mean(), 1)})
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=BANDS, ordered=True)
    summ = summ.sort_values(["k", "subset_id", "band"]).reset_index(drop=True)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] wrote summary ({len(summ)} rows, {raw['subset_id'].nunique()}/31 subsets, "
          f"{raw['seed'].nunique()} seeds)")
    # headline: gap & captured vs k, and hard-core effect, at a representative mid band (u0.4)
    mid = summ[summ["band"] == "u0.4"]
    if len(mid):
        print("\n=== u0.4: greedy-random gap & BC-captured %, by k and hard-core ===")
        by_k = mid.groupby("k").agg(gap=("greedy_minus_random", "mean"),
                                    captured=("bc_captured_pct", "mean"),
                                    imit=("bc_imit_acc", "mean")).round(1)
        print(by_k.to_string())
        print("\n  by hard-core ({Q,λ2} present?):")
        print(mid.groupby("has_hard").agg(gap=("greedy_minus_random", "mean"),
                                          captured=("bc_captured_pct", "mean")).round(1).to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset-ids", type=str, default="all", help="'all' or space-separated ids into SUBSETS")
    ap.add_argument("--train-targets", type=int, default=10)
    ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--greedy-k", type=int, default=6)
    ap.add_argument("--T", type=int, default=25)
    ap.add_argument("--tag", type=str, default="abl")
    ap.add_argument("--target-source", type=str, default="ws",
                    choices=["ws", "soft_rgg", "sbm", "holme_kim", "mix3", "mix6"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global TARGET_SOURCE
    TARGET_SOURCE = a.target_source
    if a.aggregate:
        aggregate(a.tag)
        return
    if a.smoke:
        log.info("SMOKE: 3 subsets (ids 0,10,30), episodes=8, targets 2/2, T=15")
        df = run(0, [0, 10, 30], train_targets=2, eval_targets=2, episodes=8, greedy_k=4, T=15, tag="smoke")
        assert len(df) == 3 * len(BANDS), f"unexpected row count {len(df)}"
        assert set(df["subset_id"]) == {0, 10, 30}
        aggregate("smoke")
        log.info("SMOKE OK")
        return
    ids = list(range(len(SUBSETS))) if a.subset_ids == "all" else [int(x) for x in a.subset_ids.split()]
    run(a.seed, ids, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
