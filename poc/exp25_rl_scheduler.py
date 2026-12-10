"""
Experiment 25: Learned Stage Scheduler (Hierarchical RL)  — ML Candidate 1

Motivation
----------
CHDGN's correction loop (n_passes) re-runs *every* violated stage in a FIXED
order, every pass. That is wasteful (runs stages that don't help) and can
over-correct (Stage 4 re-inflates C that Stage 2 just fixed). Choosing *which*
stage to run next, adaptively, from the current violation state is a sequential
decision problem — the natural home for RL.

Why this can beat greedy where exp09/11/15 failed
-------------------------------------------------
Those tried to replace a single stage's near-optimal greedy edge-selection, so
there was no headroom and reward was sparse (0). Here we keep the strong greedy
operators untouched and learn only the *meta-schedule*. The action space is tiny
(6) and the reward is DENSE (per-step reduction in mean residual), so gradients
never vanish — the two failure modes of the earlier attempts are removed.

Formulation
-----------
  State  : signed residuals r_i = (achieved_i - target_i) / tol_i   (5-dim)
  Action : {0..4 → run Stage 2..6, 5 → STOP}
  Reward : Φ(s') - Φ(s),  Φ(s) = -mean_i |r_i|        (potential-based, dense)
           + SOLVE_BONUS when all |r_i| <= 1 (terminal)
           - STEP_COST per stage run (efficiency pressure)
  Episode: starts after Stage-1 init + one forward sweep (stages 2..6 once),
           i.e. exactly where the fixed correction loop would start.

Agent : DQN (MLP 5→64→64→6), experience replay, target network, ε-greedy.

Baseline: CHDGN(n_passes=5) — the fixed scheduler — on the same scenario/seeds.

Usage
-----
    python poc/exp25_rl_scheduler.py 2>&1 | tee poc/results/exp25_log.txt
"""

import logging
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics
from chdgn.stages import (
    Stage1DegreeSequence, Stage2Clustering, Stage3PathLength,
    Stage4Community, Stage5SpectralGap, Stage6Assortativity,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logging.getLogger("chdgn").setLevel(logging.WARNING)  # silence stage spam

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Setup ─────────────────────────────────────────────────────────────────────
N_NODES = 200
AVG_DEG = 6.0
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOL = {
    "clustering": 0.05, "avg_path_length": 0.30, "modularity": 0.05,
    "spectral_gap": 0.03, "assortativity": 0.05,
}

# All 5 paper scenarios (A,B from exp21; C,D,E from exp24). The DQN state is the
# residual vector (achieved-target)/tol, which is scenario-AGNOSTIC, so ONE policy
# is trained on a mix of all five and evaluated on all five — a fair head-to-head
# with the fixed n_passes=5 scheduler on the same scenarios under the same stage caps.
SCENARIOS = {
    "A": dict(clustering=0.25, avg_path_length=3.70, modularity=0.55, spectral_gap=0.15, assortativity=-0.10),
    "B": dict(clustering=0.25, avg_path_length=3.70, modularity=0.55, spectral_gap=0.12, assortativity=-0.20),
    "C": dict(clustering=0.35, avg_path_length=3.80, modularity=0.60, spectral_gap=0.09, assortativity=+0.15),
    "D": dict(clustering=0.20, avg_path_length=3.40, modularity=0.52, spectral_gap=0.16, assortativity=+0.05),
    "E": dict(clustering=0.28, avg_path_length=3.70, modularity=0.57, spectral_gap=0.10, assortativity=-0.18),
}

# Stage operators in action order (0..4). Action 5 = STOP.
STAGE_CLASSES = [
    ("clustering",      Stage2Clustering),
    ("avg_path_length", Stage3PathLength),
    ("modularity",      Stage4Community),
    ("spectral_gap",    Stage5SpectralGap),
    ("assortativity",   Stage6Assortativity),
]
N_ACTIONS = 6  # 5 stages + STOP
STOP_ACTION = 5

# Cap stage cost during training/eval for tractable episodes.
STAGE_CONFIGS = {
    "stage2": {"max_iterations": 30_000},
    "stage5": {"max_iterations": 3_000},
}

SOLVE_BONUS = 5.0
STEP_COST = 0.05
MAX_STEPS = 8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_spec(params: dict) -> ConstraintSpec:
    return ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEG, tolerances=TOL, **params)


# ── Environment ───────────────────────────────────────────────────────────────
class StageSchedulerEnv:
    """Each step runs one chosen greedy stage operator on the current graph."""

    def __init__(self, spec: ConstraintSpec, stage_configs: dict):
        self.spec = spec
        self.targets = spec.scalar_targets
        self.stage_configs = stage_configs
        self.G = None
        self._cache: dict[int, nx.Graph] = {}  # seed -> post-forward-sweep graph

    def _forward_sweep(self, seed: int) -> nx.Graph:
        """Stage 1 + one sweep of stages 2..6. Cached per seed (expensive)."""
        if seed in self._cache:
            return self._cache[seed].copy()
        random.seed(seed); np.random.seed(seed)
        G = Stage1DegreeSequence(self.spec, verbose=False).run()
        for key, StageCls in STAGE_CLASSES:
            cfg = self.stage_configs.get("stage" + key_to_num(key), {})
            G = StageCls(self.spec, **cfg, verbose=False).run(G)
        self._cache[seed] = G.copy()
        return G

    def _residuals(self) -> np.ndarray:
        m = compute_metrics(self.G, KEYS)
        return np.array(
            [(m[k] - self.targets[k]) / TOL[k] for k in KEYS], dtype=np.float32
        )

    @staticmethod
    def _potential(res: np.ndarray) -> float:
        return -float(np.mean(np.abs(res)))

    @staticmethod
    def _solved(res: np.ndarray) -> bool:
        return bool(np.all(np.abs(res) <= 1.0))

    def reset(self, seed: int | None = None) -> np.ndarray:
        # Start from the (cached) post-forward-sweep graph for this seed.
        self.G = self._forward_sweep(seed if seed is not None else 0)
        self.res = self._residuals()
        return self.res.copy()

    def step(self, action: int):
        if action == STOP_ACTION:
            return self.res.copy(), 0.0, True, {"stage": "STOP"}
        key, StageCls = STAGE_CLASSES[action]
        cfg = self.stage_configs.get("stage" + key_to_num(key), {})
        phi_before = self._potential(self.res)
        self.G = StageCls(self.spec, **cfg, verbose=False).run(self.G)
        self.res = self._residuals()
        phi_after = self._potential(self.res)
        reward = (phi_after - phi_before) - STEP_COST
        done = self._solved(self.res)
        if done:
            reward += SOLVE_BONUS
        return self.res.copy(), reward, done, {"stage": key}


def key_to_num(key: str) -> str:
    return {
        "clustering": "2", "avg_path_length": "3", "modularity": "4",
        "spectral_gap": "5", "assortativity": "6",
    }[key]


# ── DQN ───────────────────────────────────────────────────────────────────────
class QNet(nn.Module):
    def __init__(self, state_dim=5, n_actions=N_ACTIONS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, lr=1e-3, gamma=0.95, buffer=5000, batch=64):
        self.q = QNet().to(DEVICE)
        self.tgt = QNet().to(DEVICE)
        self.tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma = gamma
        self.buf = deque(maxlen=buffer)
        self.batch = batch

    def act(self, state, eps):
        if random.random() < eps:
            return random.randrange(N_ACTIONS)
        with torch.no_grad():
            s = torch.tensor(state, device=DEVICE).unsqueeze(0)
            return int(self.q(s).argmax(dim=1).item())

    def remember(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))

    def train_step(self):
        if len(self.buf) < self.batch:
            return None
        batch = random.sample(self.buf, self.batch)
        s, a, r, s2, d = zip(*batch)
        s = torch.tensor(np.array(s), device=DEVICE)
        a = torch.tensor(a, device=DEVICE).long().unsqueeze(1)
        r = torch.tensor(r, device=DEVICE).float().unsqueeze(1)
        s2 = torch.tensor(np.array(s2), device=DEVICE)
        d = torch.tensor(d, device=DEVICE).float().unsqueeze(1)
        q = self.q(s).gather(1, a)
        with torch.no_grad():
            q2 = self.tgt(s2).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * q2 * (1 - d)
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return float(loss.item())

    def sync_target(self):
        self.tgt.load_state_dict(self.q.state_dict())


# ── Training ──────────────────────────────────────────────────────────────────
def train(n_episodes=500, n_train_seeds=12, seed0=0):
    """One DQN trained on a MIX of all 5 scenarios (residual state is scenario-agnostic)."""
    envs = {k: StageSchedulerEnv(make_spec(p), STAGE_CONFIGS) for k, p in SCENARIOS.items()}
    agent = DQNAgent()
    eps, eps_min, eps_decay = 1.0, 0.05, 0.99

    train_seeds = [seed0 + i for i in range(n_train_seeds)]
    logger.info(f"  Pre-building {len(SCENARIOS)}×{n_train_seeds} cached start-states ...")
    tcache = time.time()
    for k, env in envs.items():
        for s in train_seeds:
            env._forward_sweep(s)
    logger.info(f"  Cache ready in {time.time()-tcache:.0f}s. Training {n_episodes} episodes ...")

    scen_keys = list(SCENARIOS.keys())
    history = []
    t0 = time.time()
    for ep in range(n_episodes):
        sk = scen_keys[ep % len(scen_keys)]          # round-robin over scenarios
        env = envs[sk]
        state = env.reset(seed=train_seeds[(ep // len(scen_keys)) % n_train_seeds])
        ep_r, steps, solved = 0.0, 0, False
        traj = []
        for _ in range(MAX_STEPS):
            a = agent.act(state, eps)
            s2, r, done, info = env.step(a)
            agent.remember(state, a, r, s2, done)
            agent.train_step()
            state = s2; ep_r += r; steps += 1
            traj.append(info["stage"][:3])
            if done:
                solved = env._solved(state); break
        eps = max(eps_min, eps * eps_decay)
        if ep % 5 == 0:
            agent.sync_target()
        history.append({"episode": ep, "scenario": sk, "reward": round(ep_r, 3),
                        "steps": steps, "solved": int(solved), "eps": round(eps, 3)})
        if ep % 25 == 0 or ep == n_episodes - 1:
            recent = history[-25:]
            sr = np.mean([h["solved"] for h in recent]) * 100
            ar = np.mean([h["reward"] for h in recent])
            logger.info(f"  ep {ep:3d} [{sk}]  eps={eps:.2f}  reward={ep_r:6.2f} steps={steps} "
                        f"solved={solved}  | last25: solve={sr:.0f}% avgR={ar:.2f}")
    logger.info(f"  Training done in {time.time()-t0:.0f}s")
    return agent, envs, pd.DataFrame(history)


# ── Evaluation ────────────────────────────────────────────────────────────────
def eval_learned(agent, spec, n_trials=30, seed0=10_000):
    env = StageSchedulerEnv(spec, STAGE_CONFIGS)
    rows = []
    for t in range(n_trials):
        t0 = time.time()
        state = env.reset(seed=seed0 + t)
        steps, traj = 0, []
        for _ in range(MAX_STEPS):
            a = agent.act(state, eps=0.0)
            if a == STOP_ACTION:
                break
            state, r, done, info = env.step(a)
            steps += 1; traj.append(info["stage"])
            if done:
                break
        m = compute_metrics(env.G, KEYS)
        res = np.array([(m[k] - spec.scalar_targets[k]) / TOL[k] for k in KEYS])
        rows.append({
            "trial": t, "elapsed": round(time.time() - t0, 2),
            "stage_runs": steps, "overall_sat": int(np.all(np.abs(res) <= 1.0)),
            "n_sat": int(np.sum(np.abs(res) <= 1.0)),
            "traj": "-".join(traj),
            **{f"{k[:3]}_ach": round(m[k], 4) for k in KEYS},
        })
    return pd.DataFrame(rows)


def eval_fixed(spec, n_trials=30, seed0=10_000):
    """Baseline: fixed n_passes=5 scheduler, same stage caps, same seeds."""
    rows = []
    for t in range(n_trials):
        random.seed(seed0 + t); np.random.seed(seed0 + t)
        t0 = time.time()
        gen = CHDGN(spec, n_passes=5, verbose=False, stage_configs=STAGE_CONFIGS)
        G = gen.generate()
        m = compute_metrics(G, KEYS)
        res = np.array([(m[k] - spec.scalar_targets[k]) / TOL[k] for k in KEYS])
        # count stage runs from report (all stage reports minus the Stage-1 init)
        n_stage_runs = len(gen.last_report.stage_reports) - 1
        rows.append({
            "trial": t, "elapsed": round(time.time() - t0, 2),
            "stage_runs": n_stage_runs, "overall_sat": int(np.all(np.abs(res) <= 1.0)),
            "n_sat": int(np.sum(np.abs(res) <= 1.0)),
            **{f"{k[:3]}_ach": round(m[k], 4) for k in KEYS},
        })
    return pd.DataFrame(rows)


def main():
    logger.info("=" * 70)
    logger.info("Experiment 25: Learned Stage Scheduler (DQN) vs Fixed n_passes=5")
    logger.info(f"  Device={DEVICE}, N={N_NODES}, scenarios={list(SCENARIOS.keys())}")
    logger.info(f"  Stage caps: stage2={STAGE_CONFIGS['stage2']}, stage5={STAGE_CONFIGS['stage5']}")
    logger.info("=" * 70)

    logger.info("\n[1] Training ONE DQN scheduler on all 5 scenarios (mixed) ...")
    agent, _envs, hist = train()
    hist.to_csv(RESULTS_DIR / "exp25_training_history.csv", index=False)

    logger.info("\n[2] Evaluating LEARNED vs FIXED on each scenario (30 held-out trials) ...")
    all_learned, all_fixed, summary = [], [], []
    for sk, params in SCENARIOS.items():
        spec = make_spec(params)
        logger.info(f"\n  ── Scenario {sk} ──")
        dl = eval_learned(agent, spec, n_trials=30); dl["scenario"] = sk
        df = eval_fixed(spec, n_trials=30);          df["scenario"] = sk
        all_learned.append(dl); all_fixed.append(df)
        row = {
            "scenario": sk,
            "learned_sat": round(dl["overall_sat"].mean() * 100, 1),
            "fixed_sat":   round(df["overall_sat"].mean() * 100, 1),
            "learned_nsat": round(dl["n_sat"].mean(), 2),
            "fixed_nsat":   round(df["n_sat"].mean(), 2),
            "learned_runs": round(dl["stage_runs"].mean(), 1),
            "fixed_runs":   round(df["stage_runs"].mean(), 1),
            "learned_time": round(dl["elapsed"].mean(), 1),
            "fixed_time":   round(df["elapsed"].mean(), 1),
        }
        summary.append(row)
        logger.info(f"    LEARNED sat={row['learned_sat']:.0f}% (runs={row['learned_runs']}, {row['learned_time']}s)  "
                    f"| FIXED sat={row['fixed_sat']:.0f}% (runs={row['fixed_runs']}, {row['fixed_time']}s)")

    pd.concat(all_learned).to_csv(RESULTS_DIR / "exp25_eval_learned.csv", index=False)
    pd.concat(all_fixed).to_csv(RESULTS_DIR / "exp25_eval_fixed.csv", index=False)
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(RESULTS_DIR / "exp25_summary.csv", index=False)

    logger.info("\n" + "=" * 70)
    logger.info("FINAL — Learned Scheduler vs Fixed n_passes=5 (per scenario, capped stages)")
    logger.info("=" * 70)
    logger.info(f"  {'Scen':<5} {'LEARNED sat':>12} {'FIXED sat':>10} "
                f"{'L runs':>7} {'F runs':>7} {'L time':>7} {'F time':>7}")
    logger.info("  " + "─" * 62)
    for r in summary:
        logger.info(f"  {r['scenario']:<5} {r['learned_sat']:>11.0f}% {r['fixed_sat']:>9.0f}% "
                    f"{r['learned_runs']:>7} {r['fixed_runs']:>7} "
                    f"{r['learned_time']:>6}s {r['fixed_time']:>6}s")
    logger.info("  " + "─" * 62)
    L = df_sum["learned_sat"].mean(); Fx = df_sum["fixed_sat"].mean()
    logger.info(f"  {'MEAN':<5} {L:>11.1f}% {Fx:>9.1f}%")
    logger.info(f"\n  Learned scheduler {'BEATS' if L > Fx else 'does not beat'} fixed "
                f"by {L-Fx:+.1f} pts (mean satisfaction over 5 scenarios).")
    logger.info("\nDone.")


if __name__ == "__main__":
    main()
