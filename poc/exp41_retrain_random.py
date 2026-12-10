"""
Experiment 41 (260702 follow-up): does training the policy on DIVERSE random
targets fix the out-of-distribution collapse seen in exp37?

exp37/39 showed the learned scorer (trained on the 5 curated scenarios A-E) is a
net negative on 900 random targets, collapsing in the high-lambda_2 / mid-Q / low-C
regions -- classic OOD overfitting. The decisive question: is learning fundamentally
useless here, or was the training distribution just too narrow?

This trains the SAME full-policy architecture on a broad set of random feasible
targets (instead of A-E), then evaluates on a DISJOINT set of random test targets,
head-to-head vs the fixed schedule and vs random+early-stop. We reuse exp30's
SwapEnv/train machinery but override the training scenarios with random targets.

  * If retrain-on-random >= fixed and >= random-selection  -> learning is redeemed
    (the paper's story survives with a better training distribution).
  * If it still loses to random-selection                  -> learning is genuinely
    not helping on this problem; the honest reframing stands.

Reuses exp30_ablation + exp37 (sample_targets). New file only.

Usage
-----
    python poc/exp41_retrain_random.py --smoke
    python poc/exp41_retrain_random.py --seeds 0 1 2 --train-targets 40 \
        --test-targets 100 --episodes 500 --aggregate > poc/results/exp41_log.txt 2>&1
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pandas as pd
import torch
from scipy import stats
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp41")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR


def train_on_targets(abl, targets, n_episodes, seed0, lr=1e-3, gamma=0.97):
    """Like base.train but the per-episode scenario is drawn from `targets`
    (a list of descriptor dicts) instead of the fixed A-E SCENARIOS."""
    specs = [base.make_spec(t) for t in targets]
    envs = [base.SwapEnv(sp, forward_sweep=abl.forward_sweep) for sp in specs]
    in_dim = 4 + max(abl.k_pe, 0)
    policy = base.SwapPolicy(in_dim).to(base.DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    # one warm-start state per target (seed = seed0 + index)
    logger.info(f"  [retrain] pre-building {len(envs)} start-states ...")
    for i, env in enumerate(envs):
        env._start(seed0 + i)
    t0 = time.time(); hist = []
    for ep in range(n_episodes):
        ti = ep % len(envs); env = envs[ti]
        G, res = env.reset(seed0 + ti); G = G.copy()
        logps, values, rewards = [], [], []; n = G.number_of_nodes()
        for _t in range(base.T_SWAPS):
            cands, pe = base.candidates_for(G, n, abl)
            if not cands:
                break
            X = torch.tensor(base.node_features_pe(G, n, abl.k_pe, sign_flip=True, pe=pe),
                             device=base.DEVICE)
            h = policy.encode(base.norm_adj(G, n), X)
            rest = torch.tensor(res, device=base.DEVICE)
            scores = policy.score(h, torch.tensor(cands, device=base.DEVICE).long(), rest)
            dist = torch.distributions.Categorical(logits=scores)
            idx = dist.sample()
            logps.append(dist.log_prob(idx)); values.append(policy.baseline(h, rest))
            pb = base.phi(res); base.apply_swap(G, cands[int(idx.item())]); res = env.residuals(G)
            r = (base.phi(res) - pb) - base.STEP_COST
            solved = bool(np.all(np.abs(res) <= 1.0))
            if solved:
                r += base.SOLVE_BONUS
            rewards.append(r)
            if solved:
                break
        returns, Gr = [], 0.0
        for r in reversed(rewards):
            Gr = r + gamma * Gr; returns.insert(0, Gr)
        returns = torch.tensor(returns, device=base.DEVICE); values_t = torch.stack(values)
        adv = returns - values_t.detach()
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        loss = -(torch.stack(logps) * adv).sum() + 0.5 * torch.nn.functional.smooth_l1_loss(values_t, returns)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(int(bool(np.all(np.abs(res) <= 1.0))))
        if ep % 100 == 0 or ep == n_episodes - 1:
            logger.info(f"  [retrain] ep {ep:3d} last50 solve="
                        f"{100*np.mean(hist[-50:]):.0f}%  ({time.time()-t0:.0f}s)")
    return policy


def run_seed(seed, n_train, n_test, n_episodes, n_trials):
    out = RESULTS_DIR / f"exp41_raw_seed{seed}.csv"
    if out.exists() and (len(pd.read_csv(out)) >= n_test):
        logger.info(f"[seed {seed}] already complete"); return
    full = base.Ablation("full")
    rand = base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0)
    # disjoint train / test target pools (different seeds)
    train_t = e37.sample_targets(n_train, seed=10_000 + seed)
    test_t = e37.sample_targets(n_test, seed=20_000 + seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    logger.info(f"[seed {seed}] retraining on {n_train} random targets ({n_episodes} ep) ...")
    policy = train_on_targets(full, train_t, n_episodes, seed0=seed * 1000)
    eval_seed0 = 1_100_000 + seed * 1000
    rows = []
    for ti, tgt in enumerate(test_t):
        spec = base.make_spec(tgt)
        df_fix = base.eval_fixed(spec, n_trials, seed0=eval_seed0 + ti)
        df_lrn = base.eval_variant(full, policy, spec, n_trials, seed0=eval_seed0 + ti)
        df_rnd = base.eval_variant(rand, None, spec, n_trials, seed0=eval_seed0 + ti)
        rows.append({"seed": seed, "target": ti,
                     "t_spectral_gap": round(tgt["spectral_gap"], 3),
                     "fixed_sat": round(df_fix["overall_sat"].mean() * 100, 1),
                     "retrained_sat": round(df_lrn["overall_sat"].mean() * 100, 1),
                     "rand_sat": round(df_rnd["overall_sat"].mean() * 100, 1)})
        if (ti + 1) % 20 == 0 or ti == len(test_t) - 1:
            pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    sd = pd.DataFrame(rows)
    logger.info(f"[seed {seed}] DONE  fixed={sd.fixed_sat.mean():.1f} "
                f"retrained={sd.retrained_sat.mean():.1f} rand={sd.rand_sat.mean():.1f}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2: return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp41_raw_seed*.csv")))
    if not files:
        logger.error("no exp41_raw_seed*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(RESULTS_DIR / "exp41_retrain_raw.csv", index=False)
    summ = []
    for m in ["fixed_sat", "retrained_sat", "rand_sat"]:
        mm, hh = _ci95(raw[m].values)
        summ.append({"method": m.replace("_sat", ""), "n": len(raw),
                     "mean_sat": round(mm, 1), "ci95": round(hh, 1)})
    pd.DataFrame(summ).to_csv(RESULTS_DIR / "exp41_retrain_summary.csv", index=False)
    logger.info("\n" + "=" * 60)
    logger.info(f"FINAL exp41 -- retrain-on-random, {len(raw)} held-out test targets")
    logger.info("=" * 60)
    for r in summ:
        logger.info(f"  {r['method']:<12}{r['mean_sat']:5.1f} +/- {r['ci95']:.1f}%")
    for a, b in [("retrained_sat", "fixed_sat"), ("retrained_sat", "rand_sat")]:
        d = raw[a].values - raw[b].values; dm, dh = _ci95(d)
        _, p = stats.ttest_rel(raw[a], raw[b]) if len(raw) > 1 else (np.nan, np.nan)
        logger.info(f"  {a.replace('_sat','')} - {b.replace('_sat','')}: "
                    f"{dm:+.1f} +/- {dh:.1f}  p={p:.4f}")
    logger.info("  (retrained>=fixed AND >=rand -> learning redeemed; else honest reframe stands)")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--train-targets", type=int, default=40)
    ap.add_argument("--test-targets", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds = [0]; a.train_targets = 4; a.test_targets = 5; a.episodes = 12
        run_seed(0, 4, 5, 12, 1); aggregate(); return
    for s in a.seeds:
        run_seed(s, a.train_targets, a.test_targets, a.episodes, a.trials)
    if a.aggregate:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
