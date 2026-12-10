"""
Experiment 15: REINFORCE with Advantage Baseline

In exp11, REINFORCE without a value baseline showed high variance:
  - satisfaction dropped from 87.5% (ep 8) → 50% (ep 88) → 87.5% (ep 168)
  - loss oscillated: -56 → -199 → -52

This experiment adds a simple moving-average baseline V(s) ≈ E[R]:
  advantage A(t) = R(t) - baseline
  policy_loss   = -sum(log_prob * A)
  baseline update: baseline = 0.9 * baseline + 0.1 * mean(R)

Compares: (A) REINFORCE (no baseline), (B) REINFORCE + MA baseline, (C) Greedy

Usage:
    python poc/exp15_reinforce_baseline.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import networkx as nx

from chdgn import ConstraintSpec
from chdgn.stages.stage1_degree import Stage1DegreeSequence
from chdgn.stages.stage2_clustering import Stage2Clustering
from chdgn.gnn.stage2_agent import Stage2ClusteringAgent
from chdgn.gnn.trainer import BehaviorCloningTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Experiment settings
N_NODES = 100
AVG_DEGREE = 6.0
C_TARGET = 0.30
TOL = 0.05
SPEC = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE, clustering=C_TARGET)

BC_EXAMPLES = 200
BC_EPOCHS = 30
RL_EPISODES = 300        # more than exp11 (200) for better convergence
BATCH_SIZE = 8
LR = 1e-3
EVAL_TRIALS = 30


# ---------------------------------------------------------------------------
# Episode runner (shared between REINFORCE variants)
# ---------------------------------------------------------------------------

def run_episode(agent: Stage2ClusteringAgent, spec: ConstraintSpec, direction: str = "increase"):
    """Run one generation episode; return (final_C, log_prob_sum, steps)."""
    stage1 = Stage1DegreeSequence(spec)
    G = stage1.run()
    current_c = nx.average_clustering(G)
    log_probs = []
    for _ in range(200):
        if abs(current_c - C_TARGET) <= TOL:
            break
        result = agent.propose_swap_with_logprob(G, spec, direction=direction)
        if result is None:
            break
        swap, lp = result
        u, v, a, b = swap.u, swap.v, swap.a, swap.b
        if G.has_edge(u, v) and G.has_edge(a, b) and not G.has_edge(u, a) and not G.has_edge(v, b):
            G.remove_edge(u, v)
            G.remove_edge(a, b)
            G.add_edge(u, a)
            G.add_edge(v, b)
        current_c = nx.average_clustering(G)
        log_probs.append(lp)
    reward = 1.0 - min(1.0, abs(current_c - C_TARGET) / TOL)
    return current_c, reward, log_probs


# ---------------------------------------------------------------------------
# REINFORCE training variants
# ---------------------------------------------------------------------------

def _agent_params(agent: Stage2ClusteringAgent):
    return list(agent.encoder.parameters()) + list(agent.scorer.parameters())


def train_reinforce(agent: Stage2ClusteringAgent, use_baseline: bool, n_episodes: int) -> list[dict]:
    optimizer = optim.Adam(_agent_params(agent), lr=LR)
    baseline = 0.0
    history = []

    for ep in range(n_episodes):
        batch_lp, batch_r = [], []
        for _ in range(BATCH_SIZE):
            direction = "increase" if np.random.random() < 0.6 else "decrease"
            _, reward, log_probs = run_episode(agent, SPEC, direction)
            if log_probs:
                batch_lp.append(torch.stack(log_probs).sum())
                batch_r.append(reward)

        if not batch_lp:
            continue

        rewards = torch.tensor(batch_r, dtype=torch.float32)

        if use_baseline:
            # Moving-average baseline
            baseline = 0.9 * baseline + 0.1 * rewards.mean().item()
            advantages = rewards - baseline
        else:
            advantages = rewards

        lp_tensor = torch.stack(batch_lp)
        loss = -(lp_tensor * advantages).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(_agent_params(agent), 1.0)
        optimizer.step()

        if (ep + 1) % 40 == 0:
            sat_r = float((rewards >= 0.8).float().mean())
            history.append({
                "episode": ep + 1,
                "mean_reward": float(rewards.mean()),
                "satisfaction": sat_r,
                "loss": float(loss),
                "baseline_val": baseline if use_baseline else 0.0,
            })
            logger.info(
                f"  Ep {ep+1:3d}/{n_episodes}: reward={rewards.mean():.3f}, "
                f"sat={sat_r:.3f}, loss={loss:.2f}"
                + (f", baseline={baseline:.3f}" if use_baseline else "")
            )

    return history


def evaluate_agent(agent: Stage2ClusteringAgent, n_trials: int) -> dict:
    """Evaluate clustering satisfaction over n_trials independent episodes."""
    results = []
    for _ in range(n_trials):
        final_c, reward, _ = run_episode(agent, SPEC, direction="increase")
        results.append({"final_c": final_c, "satisfied": float(abs(final_c - C_TARGET) <= TOL)})
    df = pd.DataFrame(results)
    return {
        "mean_c": float(df["final_c"].mean()),
        "std_c":  float(df["final_c"].std()),
        "satisfaction": float(df["satisfied"].mean()),
    }


def evaluate_greedy(n_trials: int) -> dict:
    """Evaluate greedy Stage2 on the same task."""
    results = []
    for _ in range(n_trials):
        stage1 = Stage1DegreeSequence(SPEC)
        G = stage1.run()
        greedy = Stage2Clustering(SPEC, verbose=False)
        G = greedy.run(G)
        final_c = nx.average_clustering(G)
        results.append({"final_c": final_c, "satisfied": float(abs(final_c - C_TARGET) <= TOL)})
    df = pd.DataFrame(results)
    return {
        "mean_c": float(df["final_c"].mean()),
        "std_c":  float(df["final_c"].std()),
        "satisfaction": float(df["satisfied"].mean()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 65)
    logger.info("Experiment 15: REINFORCE + Advantage Baseline")
    logger.info(f"  BC: {BC_EXAMPLES} examples, {BC_EPOCHS} epochs")
    logger.info(f"  RL: {RL_EPISODES} episodes, batch={BATCH_SIZE}")
    logger.info("=" * 65)

    # ---- BC initialization (shared) ----
    logger.info("\n[Phase 1] BC initialization ...")
    shared_agent = Stage2ClusteringAgent(hidden_dim=64, n_layers=2, device="cpu")
    bc_trainer = BehaviorCloningTrainer(agent=shared_agent, stage=2, spec=SPEC, direction="increase")
    bc_trainer.train(n_epochs=BC_EPOCHS, batch_size=32, n_graphs=BC_EXAMPLES)

    # Save BC weights for fair comparison
    bc_state = {
        "encoder": {k: v.clone() for k, v in shared_agent.encoder.state_dict().items()},
        "scorer":  {k: v.clone() for k, v in shared_agent.scorer.state_dict().items()},
    }

    after_bc = evaluate_agent(shared_agent, EVAL_TRIALS)
    logger.info(f"After BC: mean={after_bc['mean_c']:.4f}, sat={after_bc['satisfaction']:.3f}")

    summary_rows = []

    # ---- Variant A: REINFORCE (no baseline) ----
    logger.info("\n[Phase 2A] REINFORCE — NO baseline")
    agent_a = Stage2ClusteringAgent(hidden_dim=64, n_layers=2, device="cpu")
    agent_a.encoder.load_state_dict(bc_state["encoder"])
    agent_a.scorer.load_state_dict(bc_state["scorer"])
    hist_a = train_reinforce(agent_a, use_baseline=False, n_episodes=RL_EPISODES)
    eval_a = evaluate_agent(agent_a, EVAL_TRIALS)
    logger.info(f"After REINFORCE (no baseline): mean={eval_a['mean_c']:.4f}, sat={eval_a['satisfaction']:.3f}")

    # ---- Variant B: REINFORCE + MA baseline ----
    logger.info("\n[Phase 2B] REINFORCE + Moving-Average Baseline")
    agent_b = Stage2ClusteringAgent(hidden_dim=64, n_layers=2, device="cpu")
    agent_b.encoder.load_state_dict(bc_state["encoder"])
    agent_b.scorer.load_state_dict(bc_state["scorer"])
    hist_b = train_reinforce(agent_b, use_baseline=True, n_episodes=RL_EPISODES)
    eval_b = evaluate_agent(agent_b, EVAL_TRIALS)
    logger.info(f"After REINFORCE (w/ baseline): mean={eval_b['mean_c']:.4f}, sat={eval_b['satisfaction']:.3f}")

    # ---- Baseline: Greedy ----
    logger.info("\n[Greedy baseline]")
    eval_greedy = evaluate_greedy(EVAL_TRIALS)
    logger.info(f"Greedy: mean={eval_greedy['mean_c']:.4f}, sat={eval_greedy['satisfaction']:.3f}")

    # ---- Save results ----
    for row in hist_a:
        row["variant"] = "REINFORCE_no_baseline"
    for row in hist_b:
        row["variant"] = "REINFORCE_with_baseline"

    df_hist = pd.DataFrame(hist_a + hist_b)
    df_hist.to_csv(RESULTS_DIR / "exp15_training_history.csv", index=False)

    summary_rows = [
        {"method": "BC_only",                 **after_bc},
        {"method": "REINFORCE_no_baseline",   **eval_a},
        {"method": "REINFORCE_with_baseline", **eval_b},
        {"method": "Greedy",                  **eval_greedy},
    ]
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RESULTS_DIR / "exp15_summary.csv", index=False)

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY (target C=0.30)")
    logger.info("=" * 65)
    for row in summary_rows:
        logger.info(
            f"  {row['method']:30s}: mean={row['mean_c']:.4f}, "
            f"std={row['std_c']:.4f}, satisfaction={row['satisfaction']:.3f}"
        )

    logger.info(f"\nAll results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
