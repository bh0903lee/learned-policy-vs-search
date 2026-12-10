"""
exp_d5_13 — UNIFIED benchmark (Paper A): re-run all learning methods on ONE standard grid.

Problem this fixes: past experiments used inconsistent settings (band sets 5∼12, seeds 2∼12, targets 12∼60),
so cross-method comparison is imprecise. Here EVERY method is evaluated on the SAME protocol:
  - standard 12-band grid (u1.0∼u0.1), held-out eval targets (seed 7000+s = unseen target vectors),
  - each learned method trained ONCE at the peak-headroom band (u0.3) on train targets (seed 1000+s),
    then rolled out and scored on ALL 12 bands via a residual trajectory (band-independent eval; same as E2).
  - random/greedy trajectories are band-independent (one rollout scores all bands).
This yields an apples-to-apples main table (method × band × seed).

Methods (swap-policy / search family — this module):
  random, greedy, beam            (bounds / non-learned search)
  bc                              (offline behaviour-cloning of greedy: collect greedy choices, CE train)
  dagger                          (online DAgger-of-greedy; d4_1.train_dagger)
  value_none, value_fiedler       (value regression ±global Fiedler PE; d5_4)
  scst                            (self-critical residual-free policy; d5_7)
  ppo, reinforce                  (policy gradient; d4_tightband.train_band)
Divergent-paradigm methods (GFlowNet / guidance / MPC / curriculum) need separate generators and are wired
in a follow-up pass (their existing non-unified results stand in the meantime) — see핸드오프2 [E4].

Reproducibility (실험가이드2): torch seed fixed in each trainer [R1]; mean±sd±se over seeds [R2];
aggregate side-effect-free [R4]; log to file [R6]; d5_io CSV + manifest; standard 12-band grid [R8].

Usage:
  smoke : PY exp_d5_13_unified_benchmark.py --smoke
  run   : PY exp_d5_13_unified_benchmark.py --seed 0 --methods all --tag uni
  agg   : PY -c "import sys;sys.path.insert(0,'direction5');import exp_d5_13_unified_benchmark as m;m.aggregate('uni')"
"""
import argparse, glob, logging, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d0_common as d0
import d4_tightband as TB
import d5_io
import exp_d5_1_beam as BEAM
import exp_d5_4_value_policy as VAL
import exp_d5_7_scst_policy as SCST
import exp_d4_1_dagger as DAG

log = logging.getLogger("d5_13")
DEV = d0.DEV

EXP = "exp_d5_13"
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
TRAIN_BAND = "u0.3"     # peak-headroom band: each learned method trained here, evaluated on all bands
# method family tags for the results table
FAMILY = {"random": "bound", "greedy": "bound", "beam": "search",
          "bc": "imitation", "dagger": "imitation",
          "value_none": "value", "value_fiedler": "value",
          "scst": "policy-grad", "ppo": "policy-grad", "reinforce": "policy-grad"}
METHODS = list(FAMILY.keys())


def get_band(bname):
    if bname in TB.BAND_DEFS:
        return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


# ── offline BC of greedy (collect fixed dataset from greedy rollouts, CE train) ──
def train_bc_offline(cfg, targets, episodes, seed0, greedy_k, T):
    """Behaviour cloning: collect (state, greedy's choice) along greedy rollouts, then CE-train a scorer.
    Offline (fixed dataset) — distinct from online dagger. Reuses d0 greedy_select + D0Policy."""
    torch.manual_seed(seed0); np.random.seed(seed0); random.seed(seed0)
    specs = [base.make_spec(t) for t in targets]
    data = []   # (G snapshot, res, cands, expert_idx)
    for ti, sp in enumerate(specs):
        env = base.SwapEnv(sp, forward_sweep=True)
        G, res = env.reset(seed0 + ti); G = G.copy(); n = G.number_of_nodes()
        for _ in range(T):
            cands, _ = base.candidates_for(G, n, cfg.cand_cfg())
            if len(cands) < 2:
                break
            exp_idx = d0.greedy_select(env, G, res, cands, None, greedy_k)
            data.append((G.copy(), res.copy(), list(cands), exp_idx))
            base.apply_swap(G, cands[exp_idx]); res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    pol = d0.D0Policy(in_dim, cfg).to(DEV)
    if not data:
        return pol
    opt = torch.optim.Adam(pol.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(seed0)
    for ep in range(episodes):
        G, res, cands, exp_idx = data[int(rng.integers(len(data)))]
        n = G.number_of_nodes()
        fp = d0._forward_pass(pol, G, n, res, cfg, None, sign_flip=True)
        if fp is None:
            continue
        h, _c, cf = fp
        # rebuild scores on the STORED candidate set (cf from fp corresponds to _c; recompute cf for stored cands)
        cf2 = d0.lookahead_feats(G, cands) if cfg.lookahead else None
        scores = pol.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf2, None)
        loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([exp_idx], device=DEV))
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


# ── per-method training -> returns a "roller": spec,seed -> residual trajectory ──
def build_roller(method, cfg_holder, ttargets, seed, episodes, greedy_k, T):
    """Train (if needed) and return a function spec,sd -> residual trajectory. cfg_holder[0] set per method."""
    band = get_band(TRAIN_BAND)
    if method in ("random", "greedy"):
        cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T; cfg_holder[0] = cfg
        m = method
        return lambda spec, sd: TB.run_traj(m, spec, cfg, sd, greedy_k=greedy_k)
    if method == "beam":
        # beam is band-specific & returns bool; wrap to a pseudo-trajectory scorer handled specially in eval
        return "beam"
    if method in ("bc", "dagger", "scst", "ppo", "reinforce"):
        cfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True); cfg.T = T; cfg_holder[0] = cfg
        if method == "bc":
            pol = train_bc_offline(cfg, ttargets, episodes, 100 + seed, greedy_k, T)
        elif method == "dagger":
            pol = DAG.train_dagger(cfg, ttargets, episodes, seed0=100 + seed, greedy_k=greedy_k)
        elif method == "scst":
            pol = SCST.train_scst(cfg, ttargets, band, episodes, seed)
        else:  # ppo / reinforce
            cfg.rl = method
            pol = TB.train_band(cfg, ttargets, episodes, 100 + seed, band)
        return lambda spec, sd: TB.run_traj("learned", spec, cfg, sd, policy=pol)
    if method in ("value_none", "value_fiedler"):
        pe = "fiedler" if method == "value_fiedler" else "none"
        cfg = d0.D0Config(encoder="gcn", pe=pe); cfg.T = T; cfg_holder[0] = cfg
        data = VAL.collect(band, ttargets, seed, cfg, depth=3, b=4, k_expand=6, rollouts=2, rollout_len=10, value_k=6)
        net = VAL.train_value(cfg, data, max(episodes * 4, 400), seed)   # value needs more steps (per-sample)
        return lambda spec, sd: VAL.value_traj(net, spec, cfg, sd, band, value_k=6)
    raise ValueError(method)


def eval_method(method, roller, especs, seed, greedy_k, T):
    """Return {band: sat_rate%}. random/greedy/learned/value use trajectory+sat_traj; beam is per-band bool."""
    out = {b: 0 for b in BANDS}
    nT = len(especs)
    if roller == "beam":
        for b in BANDS:
            s = 0
            for ti, sp in enumerate(especs):
                s += int(BEAM.beam_plan(sp, get_band(b), T, b=4, k_expand=6, seed=7000 + seed + ti))
            out[b] = round(100 * s / nT, 1)
        return out
    trajs = [roller(sp, 7000 + seed + ti) for ti, sp in enumerate(especs)]
    for b in BANDS:
        s = sum(TB.sat_traj(tr, get_band(b)) for tr in trajs)
        out[b] = round(100 * s / nT, 1)
    return out


def run(seed, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    d5_io.save_manifest(EXP, tag, dict(seed=seed, methods=methods, train_targets=train_targets,
                                       eval_targets=eval_targets, episodes=episodes, greedy_k=greedy_k, T=T,
                                       train_band=TRAIN_BAND, bands=BANDS))
    ttargets = e37.sample_targets(train_targets, seed=1000 + seed)
    etargets = e37.sample_targets(eval_targets, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    rows = []
    t0 = time.time()
    for method in methods:
        holder = [None]
        try:
            roller = build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
            sat = eval_method(method, roller, especs, seed, greedy_k, T)
        except Exception as e:
            log.error(f"[seed{seed}] method {method} FAILED: {e}")
            continue
        for b in BANDS:
            rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, method=method, family=FAMILY[method],
                                           episodes=episodes, greedy_k=greedy_k, T=T, train_band=TRAIN_BAND,
                                           eval_targets=eval_targets),
                         "sat_rate": sat[b]})
        log.info(f"[seed{seed}] {method:14s} done  u0.4={sat['u0.4']} u0.3={sat['u0.3']} u0.2={sat['u0.2']} "
                 f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag=""):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print(f"[aggregate] no per-seed files for tag='{tag}'")
        return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (method, b), g in raw.groupby(["method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = per_seed.shape[0]; sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        out.append({"method": method, "family": g.iloc[0]["family"], "band": b, "n_seeds": S,
                    "sat_rate": round(float(per_seed.mean()), 1), "sat_rate_sd": round(sd, 1),
                    "sat_rate_se": round(sd / math.sqrt(S), 1) if S > 1 else 0.0})
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=BANDS, ordered=True)
    summ["method"] = pd.Categorical(summ["method"], categories=METHODS, ordered=True)
    summ = summ.sort_values(["method", "band"]).reset_index(drop=True)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] wrote summary ({raw['method'].nunique()} methods, {raw['seed'].nunique()} seeds)")
    piv = summ.pivot(index="band", columns="method", values="sat_rate").reindex(BANDS)
    print("\n=== unified sat_rate % (method × band) ===")
    print(piv.to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", type=str, default="all")
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="uni")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag)
        return
    if a.smoke:
        log.info("SMOKE: methods=[random,greedy,bc,scst,value_fiedler], episodes=8, targets 3/3, T=15")
        df = run(0, ["random", "greedy", "bc", "scst", "value_fiedler"], train_targets=3, eval_targets=3,
                 episodes=8, greedy_k=4, T=15, tag="smoke")
        assert df["method"].nunique() >= 4, "methods missing"
        assert set(df["band"]) == set(BANDS)
        aggregate("smoke")
        log.info("SMOKE OK")
        return
    methods = METHODS if a.methods == "all" else a.methods.split()
    run(a.seed, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
