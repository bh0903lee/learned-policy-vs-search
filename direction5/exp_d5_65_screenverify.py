"""
exp_d5_65 — SCREEN-THEN-VERIFY hybrid (review-3 M5 / R4 Q3): the standard amortization hybrid that the paper lacks.
A residual-free scorer (BC / SCST / EoH-evolved function) ranks a LARGE candidate pool (K_screen = 64 / 256)
at zero oracle cost, and only the top-8 are evaluated with the true five-metric oracle (= greedy's K=8 calls
per step). If a learned screen picks better 8 than random 8, satisfaction should exceed greedy(K=8) at equal
oracle budget; Finding 8 (no local ranking signal) predicts it will not.

Arms (all share the same warm start / eval targets / seeds per unified protocol, exp_d5_13):
  random             : uniformly random valid swap (0 oracle calls/step)
  greedy8            : standard unified greedy (K=8 random of the 32-candidate pool; 8 calls/step)
  greedy_pool8       : control — 8 uniformly random from the K_screen pool, true-evaluated (8 calls/step)
  greedy_pool64      : oracle-optimal screen upper bound — all 64 of the pool true-evaluated (64 calls/step)
  screen_{bc,scst,eoh}_{64,256} : scorer ranks the K_screen pool, top-8 true-evaluated (8 calls/step)
Training: BC/SCST per seed with the unified recipe (episodes=300, train targets seed 1000+s); eval targets seed 7000+s.
Run   : PY exp_d5_65_screenverify.py --seed 0 --tag sv
Smoke : PY exp_d5_65_screenverify.py --smoke
Agg   : PY exp_d5_65_screenverify.py --aggregate --tag sv
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d0_common as d0
import d4_tightband as TB
import d5_io
import exp_d5_13_unified_benchmark as UNI
import exp_d5_7_scst_policy as SCST
import exp_d5_27_eoh_scoring as EOH
import exp_d5_1_beam as B

log = logging.getLogger("d5_65")
DEV = d0.DEV
EXP = "exp_d5_65"
BANDS = UNI.BANDS
EOH_BEST = ("def score(feat):\n"
            "    return -feat['delta_r'] + 0.05 * (feat['d_a'] + feat['d_d'] - feat['d_b'] - feat['d_c']) / feat['n']")


def eoh_scorer():
    ns = {}
    exec(EOH_BEST, ns)
    return ns["score"]


def pool_candidates(G, n, cfg, k_screen):
    """K_screen valid swaps with the same bridge-biased sampler as the unified benchmark (exp30.candidates_for)."""
    pe = base.laplacian_pe(G, n, max(cfg.k_pe, 1))
    fied = pe[:, 0] if pe.shape[1] > 0 else None
    cands = base.sample_candidates_spectral(G, k_screen, fied, cfg.frac_bridge)
    return cands, pe, fied


def rank_learned(policy, cfg, G, n, res, pe, cands):
    with torch.no_grad():
        X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe[:, :cfg.k_pe] if cfg.k_pe > 0 else None), device=DEV)
        An = d0.norm_adj_dev(G, n)
        Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
        h = policy.encode(An, Araw, X)
        cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
        sc = policy.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf, None)
        return np.asarray(sc.detach().cpu().numpy(), dtype=np.float64)


def rank_eoh(score_fn, G, n, cands, fied, res, band):
    w0 = B.worst_scaled(res, band)
    feats = EOH._cheap_feats(G, n, cands, fied, w0)
    return np.array([float(score_fn(f)) for f in feats], dtype=np.float64)


def run_traj_screen(spec, cfg, seed, T, k_screen, top_m, scorer, band):
    """scorer: ('learned', policy) | ('eoh', fn) | ('random', None) | ('all', None). Returns residual trajectory."""
    rng = random.Random(seed)
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    traj = [res.copy()]
    kind, obj = scorer
    for _ in range(T):
        cands, pe, fied = pool_candidates(G, n, cfg, k_screen)
        if not cands:
            break
        if kind == "all":
            top = cands
        elif kind == "random":
            top = rng.sample(cands, min(top_m, len(cands)))
        else:
            s = rank_learned(obj, cfg, G, n, res, pe, cands) if kind == "learned" else rank_eoh(obj, G, n, cands, fied, res, band)
            order = np.argsort(-s, kind="stable")[:top_m]
            top = [cands[i] for i in order]
        idx = d0.greedy_select(env, G, res, top, None, None)          # true-evaluate exactly the screened set
        base.apply_swap(G, top[idx]); res = env.residuals(G); traj.append(res.copy())
    return traj


def run(seed, train_targets, eval_targets, episodes, greedy_k, T, k_list, tag, methods=None):
    d5_io.save_manifest(EXP, tag, dict(seed=seed, train_targets=train_targets, eval_targets=eval_targets,
                                       episodes=episodes, greedy_k=greedy_k, T=T, k_list=k_list, bands=BANDS))
    ttargets = e37.sample_targets(train_targets, seed=1000 + seed)
    etargets = e37.sample_targets(eval_targets, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    band = UNI.get_band(UNI.TRAIN_BAND)
    cfg_ref = d0.D0Config(encoder="gcn", pe="none"); cfg_ref.T = T
    cfg_pol = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True); cfg_pol.T = T
    t0 = time.time()
    arms = {}
    arms["random"] = lambda sp, sd: TB.run_traj("random", sp, cfg_ref, sd)
    arms["greedy8"] = lambda sp, sd: TB.run_traj("greedy", sp, cfg_ref, sd, greedy_k=greedy_k)
    kmax = max(k_list); kub = min(64, kmax)      # oracle-optimal screen upper bound capped at 64 calls/step (256 = 8 h/seed)
    arms[f"greedy_pool{greedy_k}"] = lambda sp, sd: run_traj_screen(sp, cfg_ref, sd, T, kmax, greedy_k, ("random", None), band)
    arms[f"greedy_pool{kub}"] = lambda sp, sd: run_traj_screen(sp, cfg_ref, sd, T, kub, kub, ("all", None), band)
    log.info(f"[seed{seed}] training BC/SCST (unified recipe, episodes={episodes})…")
    pol_bc = UNI.train_bc_offline(cfg_pol, ttargets, episodes, 100 + seed, greedy_k, T)
    pol_scst = SCST.train_scst(cfg_pol, ttargets, band, episodes, seed)
    log.info(f"[seed{seed}] trained ({time.time()-t0:.0f}s)")
    fn_eoh = eoh_scorer()
    for k in k_list:
        arms[f"screen_bc_{k}"] = (lambda kk: (lambda sp, sd: run_traj_screen(sp, cfg_pol, sd, T, kk, greedy_k, ("learned", pol_bc), band)))(k)
        arms[f"screen_scst_{k}"] = (lambda kk: (lambda sp, sd: run_traj_screen(sp, cfg_pol, sd, T, kk, greedy_k, ("learned", pol_scst), band)))(k)
        arms[f"screen_eoh_{k}"] = (lambda kk: (lambda sp, sd: run_traj_screen(sp, cfg_ref, sd, T, kk, greedy_k, ("eoh", fn_eoh), band)))(k)
    calls = {"random": 0, "greedy8": greedy_k, f"greedy_pool{greedy_k}": greedy_k, f"greedy_pool{kub}": kub}
    rows = []
    for name, roller in arms.items():
        if methods and name not in methods:
            continue
        t1 = time.time()
        trajs = [roller(sp, 7000 + seed + ti) for ti, sp in enumerate(especs)]
        for b in BANDS:
            s = sum(TB.sat_traj(tr, UNI.get_band(b)) for tr in trajs)
            rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, method=name, oracle_calls_per_step=calls.get(name, greedy_k),
                                           episodes=episodes, greedy_k=greedy_k, T=T, eval_targets=eval_targets),
                         "sat_rate": round(100 * s / len(especs), 1)})
        d = {r["band"]: r["sat_rate"] for r in rows if r["method"] == name}
        log.info(f"[seed{seed}] {name:16s} u1.0={d['u1.0']} u0.6={d['u0.6']} u0.4={d['u0.4']} u0.3={d['u0.3']} u0.2={d['u0.2']} ({time.time()-t1:.0f}s)")
        pd.DataFrame(rows).to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv", index=False)   # incremental
    log.info(f"[seed{seed}] done ({time.time()-t0:.0f}s)")
    return pd.DataFrame(rows)


def aggregate(tag):
    from scipy import stats
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    summ = d.groupby(["method", "band"]).sat_rate.agg(["mean", "std", "count"]).reset_index()
    summ["se"] = summ["std"] / np.sqrt(summ["count"])
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    piv = d.pivot_table(index=["seed", "band"], columns="method", values="sat_rate")
    lines = [f"# exp_d5_65 screen-then-verify — tag {tag}, seeds {sorted(d.seed.unique())}\n",
             "Paired deltas vs greedy8 (seed-level, pp; mean±SE, paired t p):\n",
             "| method | oracle/step | " + " | ".join(f"u={b[1:]}" for b in ["u0.6", "u0.5", "u0.4", "u0.35", "u0.3", "u0.2"]) + " |",
             "|---|---|" + "---|" * 6]
    calls = d.groupby("method").oracle_calls_per_step.first()
    for m in piv.columns:
        if m == "greedy8":
            continue
        cells = []
        for b in ["u0.6", "u0.5", "u0.4", "u0.35", "u0.3", "u0.2"]:
            x = piv.xs(b, level="band")
            dd = (x[m] - x["greedy8"]).dropna()
            p = stats.ttest_1samp(dd, 0).pvalue if len(dd) > 1 else float("nan")
            cells.append(f"{dd.mean():+.1f}±{dd.sem():.1f} (p={p:.2f})")
        lines.append(f"| {m} | {calls[m]} | " + " | ".join(cells) + " |")
    lines.append("\nAbsolute satisfaction (mean over seeds):\n")
    tab = summ.pivot(index="method", columns="band", values="mean")[BANDS].round(1)
    lines.append(tab.to_markdown())
    out = d5_io.RES / f"260828_screenverify_{tag}.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines)); print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--k-list", type=str, default="64,256")
    ap.add_argument("--methods", type=str, default="")
    ap.add_argument("--tag", type=str, default="sv")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    if a.aggregate:
        aggregate(a.tag); return
    k_list = [int(x) for x in a.k_list.split(",")]
    methods = [m for m in a.methods.split(",") if m] or None
    if a.smoke:
        run(0, 2, 2, 5, a.greedy_k, 8, [16], "smoke", methods)
        print("SMOKE OK"); return
    run(a.seed, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, k_list, a.tag, methods)


if __name__ == "__main__":
    main()
