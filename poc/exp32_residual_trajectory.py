import argparse
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import torch

import exp26d_spectral_candidates as base

base.DEVICE = torch.device("cpu")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp32")
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = base.RESULTS_DIR
T_SWAPS = base.T_SWAPS
K_PE = base.K_PE
K_CANDIDATES = base.K_CANDIDATES


def _metrics(res):
    a = np.abs(res)
    return float(a.mean()), float(a.max()), int(np.sum(a <= 1.0))


def learned_rollout(env, starts, policy):
    n_trials = len(starts)
    CT = np.zeros((n_trials, T_SWAPS + 1))
    Mx = np.full((n_trials, T_SWAPS + 1), np.nan)
    Ns = np.full((n_trials, T_SWAPS + 1), np.nan)
    for t, (G0, res0) in enumerate(starts):
        G = G0.copy(); res = res0.copy(); n = G.number_of_nodes()
        _, Mx[t, 0], Ns[t, 0] = _metrics(res)
        for step in range(T_SWAPS):
            s0 = time.time()
            pe = base.laplacian_pe(G, n, K_PE)
            cands = base.sample_candidates_spectral(G, K_CANDIDATES, pe[:, 0])
            if not cands:
                CT[t, step + 1:] = CT[t, step]; Mx[t, step + 1:] = Mx[t, step]
                Ns[t, step + 1:] = Ns[t, step]; break
            with torch.no_grad():
                X = torch.tensor(base.node_features_pe(G, n, sign_flip=False, pe=pe),
                                 device=base.DEVICE)
                h = policy.encode(base.norm_adj(G, n), X)
                scores = policy.score(h, torch.tensor(cands, device=base.DEVICE).long(),
                                      torch.tensor(res, device=base.DEVICE))
                idx = int(scores.argmax().item())
            base.apply_swap(G, cands[idx]); res = env.residuals(G)
            CT[t, step + 1] = CT[t, step] + (time.time() - s0)
            _, Mx[t, step + 1], Ns[t, step + 1] = _metrics(res)
            if np.all(np.abs(res) <= 1.0):
                CT[t, step + 2:] = CT[t, step + 1]
                Mx[t, step + 2:] = Mx[t, step + 1]; Ns[t, step + 2:] = Ns[t, step + 1]
                break
    return CT, Mx, Ns


def fixed_trajectory(spec, n_trials, seed0=70_000):
    from chdgn import CHDGN
    KS = [1, 2, 3, 4, 5]
    CT = np.zeros((n_trials, len(KS))); Mx = np.zeros((n_trials, len(KS)))
    Ns = np.zeros((n_trials, len(KS)))
    tgt = spec.scalar_targets
    for t in range(n_trials):
        for j, k in enumerate(KS):
            random.seed(seed0 + t); np.random.seed(seed0 + t)
            s0 = time.time()
            G = CHDGN(spec, n_passes=k, verbose=False,
                      stage_configs=base.STAGE_CFG).generate()
            CT[t, j] = time.time() - s0
            m = base.compute_metrics(G, base.KEYS)
            res = np.array([(m[kk] - tgt[kk]) / base.TOL[kk] for kk in base.KEYS])
            _, Mx[t, j], Ns[t, j] = _metrics(res)
    return CT, Mx, Ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["A", "C", "D"])
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--ckpt", default=str(RESULTS_DIR / "exp32_policy_AE.pt"),
                    help="A-E-trained policy; trained + saved here if missing")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.scenarios = ["A", "D"]; args.trials = 3; args.episodes = 30

    logger.info("=" * 64)
    logger.info("Experiment 32: residual trajectory vs wall-clock (learned vs fixed)")
    logger.info(f"  scenarios={args.scenarios}  trials={args.trials}  episodes={args.episodes}")
    logger.info("=" * 64)

    policy = base.SwapPolicy().to(base.DEVICE)
    if Path(args.ckpt).exists():
        policy.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
        logger.info(f"  loaded A-E policy from {Path(args.ckpt).name}")
    else:
        logger.info(f"  training A-E policy ({args.episodes} ep) → {Path(args.ckpt).name} ...")
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        policy, _envs, _hist = base.train(n_episodes=args.episodes)
        torch.save(policy.state_dict(), args.ckpt)
    policy.eval()

    rows = []
    for sk in args.scenarios:
        spec = base.make_spec(base.SCENARIOS[sk])
        env = base.SwapEnv(spec)
        starts = [(lambda gr, rr: (gr.copy(), rr.copy()))(*env.reset(70_000 + t))
                  for t in range(args.trials)]

        random.seed(123); np.random.seed(123)
        CTl, Mxl, Nsl = learned_rollout(env, starts, policy)
        ctl, mxl, nsl = np.nanmean(CTl, 0), np.nanmean(Mxl, 0), np.nanmean(Nsl, 0)
        for step in range(T_SWAPS + 1):
            rows.append({"scenario": sk, "mode": "learned", "idx": step,
                         "time": round(float(ctl[step]), 4),
                         "max_res": round(float(mxl[step]), 4),
                         "n_sat": round(float(nsl[step]), 4)})

        CTf, Mxf, Nsf = fixed_trajectory(spec, args.trials)
        ctf, mxf, nsf = CTf.mean(0), Mxf.mean(0), Nsf.mean(0)
        for j, k in enumerate([1, 2, 3, 4, 5]):
            rows.append({"scenario": sk, "mode": "fixed", "idx": k,
                         "time": round(float(ctf[j]), 4),
                         "max_res": round(float(mxf[j]), 4),
                         "n_sat": round(float(nsf[j]), 4)})

        logger.info(f"  [{sk}] learned: {ctl[-1]:.1f}s max {mxl[0]:.2f}→{mxl[-1]:.2f} "
                    f"n_sat→{nsl[-1]:.1f}  |  fixed(n=5): {ctf[-1]:.1f}s "
                    f"max→{mxf[-1]:.2f} n_sat→{nsf[-1]:.1f}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp32_trajectory.csv", index=False)
    logger.info("\nSaved exp32_trajectory.csv.  Done.")


if __name__ == "__main__":
    main()
