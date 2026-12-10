"""
Experiment 11: PPO Fine-tuning of Stage 2 GNN Agent

Two-stage training:
  1. Behavior Cloning (BC) initialization (same as exp09)
  2. REINFORCE / PPO fine-tuning with reward = constraint satisfaction

Reward: R = max(0, 1 - |C_final - C_target| / tolerance) at episode end
         + 0.01 per successful swap (dense reward shaping)

Usage:
    python poc/exp11_ppo.py
    python poc/exp11_ppo.py --bc-epochs 30 --ppo-episodes 200 --n-eval 30
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from chdgn import CHDGN, ConstraintSpec
from chdgn.gnn import Stage2GNNAgent
from chdgn.gnn.trainer import BehaviorCloningTrainer
from chdgn.stages.stage1_degree import Stage1DegreeSequence

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ── Episode runner ─────────────────────────────────────────────────────────────

def run_episode(
    agent: "Stage2GNNAgent",
    spec: ConstraintSpec,
    max_swaps: int = 300,
    dense_reward: bool = True,
) -> tuple[float, list]:
    """
    Run one episode: generate Stage 1 graph, apply agent swaps, compute reward.

    Returns
    -------
    (final_reward, log_probs)  — final_reward ∈ [0,1], log_probs from agent
    """
    stage1 = Stage1DegreeSequence(spec)
    G = stage1.run()

    target = spec.clustering
    tol = spec.tolerances.get("clustering", 0.05)
    log_probs = []
    cumulative_reward = 0.0

    for _ in range(max_swaps):
        current_c = nx.average_clustering(G)
        if abs(current_c - target) <= tol:
            break

        direction = "increase" if current_c < target else "decrease"

        # Get swap + log probability from agent
        result = agent.propose_swap_with_logprob(G, spec, direction=direction)
        if result is None:
            break

        swap, log_prob = result
        u, v, a, b = swap.u, swap.v, swap.a, swap.b

        if (G.has_edge(u, v) and G.has_edge(a, b)
                and not G.has_edge(u, a) and not G.has_edge(v, b)
                and u != a and v != b):
            G.remove_edge(u, v)
            G.remove_edge(a, b)
            G.add_edge(u, a)
            G.add_edge(v, b)
            log_probs.append(log_prob)

            if dense_reward:
                # Small step reward: how much closer to target?
                new_c = nx.average_clustering(G)
                step_reward = 0.01 * max(0.0, abs(current_c - target) - abs(new_c - target))
                cumulative_reward += step_reward

    final_c = nx.average_clustering(G)
    terminal_reward = max(0.0, 1.0 - abs(final_c - target) / tol)
    total_reward = cumulative_reward + terminal_reward

    return total_reward, log_probs, final_c


# ── REINFORCE update ───────────────────────────────────────────────────────────

def reinforce_update(
    optimizer: "optim.Optimizer",
    episodes_log_probs: list[list],
    episodes_rewards: list[float],
    baseline: float = 0.0,
    entropy_coef: float = 0.01,
) -> float:
    """Simple REINFORCE policy gradient update."""
    if not HAS_TORCH:
        return 0.0

    optimizer.zero_grad()
    total_loss = torch.tensor(0.0, requires_grad=True)

    for log_probs, reward in zip(episodes_log_probs, episodes_rewards):
        if not log_probs:
            continue
        advantage = reward - baseline
        # Policy gradient loss: -log_prob * advantage
        episode_loss = -torch.stack(log_probs).sum() * advantage
        total_loss = total_loss + episode_loss

    if len(episodes_log_probs) > 0:
        total_loss = total_loss / len(episodes_log_probs)

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for g in optimizer.param_groups for p in g['params']], 1.0
    )
    optimizer.step()

    return float(total_loss.item())


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate_agent(agent, spec: ConstraintSpec, n_eval: int) -> dict:
    target = spec.clustering
    tol = spec.tolerances.get("clustering", 0.05)
    vals = []
    satisfied = []

    for _ in range(n_eval):
        _, _, final_c = run_episode(agent, spec, max_swaps=500, dense_reward=False)
        vals.append(final_c)
        satisfied.append(float(abs(final_c - target) <= tol))

    return {
        "mean_c": float(np.mean(vals)),
        "std_c": float(np.std(vals)),
        "satisfaction": float(np.mean(satisfied)),
    }


def evaluate_greedy(spec: ConstraintSpec, n_eval: int) -> dict:
    target = spec.clustering
    tol = spec.tolerances.get("clustering", 0.05)
    vals = []
    satisfied = []

    for _ in range(n_eval):
        gen = CHDGN(spec, stage_configs={"stage2": {"max_iterations": 5000}}, verbose=False)
        G = gen.generate()
        c = nx.average_clustering(G)
        vals.append(c)
        satisfied.append(float(abs(c - target) <= tol))

    return {
        "mean_c": float(np.mean(vals)),
        "std_c": float(np.std(vals)),
        "satisfaction": float(np.mean(satisfied)),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(
    n_nodes: int = 100,
    avg_degree: float = 6.0,
    clustering_target: float = 0.30,
    n_graphs_bc: int = 200,
    bc_epochs: int = 30,
    ppo_episodes: int = 200,
    ppo_batch_size: int = 8,
    n_eval: int = 30,
    device: str = "cpu",
) -> None:
    logger.info("=" * 65)
    logger.info("Experiment 11: PPO Fine-tuning of Stage 2 GNN Agent")
    logger.info("=" * 65)

    spec = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=clustering_target,
    )

    rows = []

    # ── Phase 1: Behavior Cloning initialization ───────────────────────────────
    logger.info(f"\n[Phase 1] BC initialization: {n_graphs_bc} graphs, {bc_epochs} epochs")
    agent = Stage2GNNAgent(hidden_dim=64, n_layers=2, device=device)
    trainer = BehaviorCloningTrainer(
        agent=agent, stage=2, spec=spec,
        direction="increase", device=device, n_negatives=3,
    )
    data = trainer.generate_training_data(n_graphs=n_graphs_bc)
    history = trainer.train(n_epochs=bc_epochs, batch_size=32, data=data)

    if history["epoch_losses"]:
        logger.info(f"BC final: loss={history['epoch_losses'][-1]:.4f}, acc={history['epoch_accuracies'][-1]:.4f}")
        rows.append({
            "phase": "bc_final", "epoch": bc_epochs,
            "loss": history["epoch_losses"][-1],
            "accuracy": history["epoch_accuracies"][-1],
        })

    # Evaluate after BC
    bc_results = evaluate_agent(agent, spec, n_eval)
    logger.info(f"After BC: mean={bc_results['mean_c']:.4f}, satisfaction={bc_results['satisfaction']:.3f}")
    rows.append({"phase": "after_bc", **bc_results})

    # ── Phase 2: REINFORCE / PPO fine-tuning ─────────────────────────────────
    if not HAS_TORCH:
        logger.warning("PyTorch not available — skipping PPO fine-tuning.")
    else:
        logger.info(f"\n[Phase 2] REINFORCE fine-tuning: {ppo_episodes} episodes, batch={ppo_batch_size}")

        # Use agent's optimizer
        if hasattr(agent, 'encoder'):
            params = list(agent.encoder.parameters()) + list(agent.scorer.parameters())
        elif hasattr(agent, 'network'):
            params = list(agent.network.parameters())
        else:
            params = [p for p in agent.__dict__.values() if isinstance(p, torch.Tensor) and p.requires_grad]

        # Try to collect trainable params from the agent
        all_params = []
        for attr_name in dir(agent):
            if attr_name.startswith('_'):
                continue
            attr = getattr(agent, attr_name, None)
            if isinstance(attr, nn.Module):
                all_params.extend(attr.parameters())

        if not all_params:
            logger.warning("Could not find agent parameters — skipping PPO update.")
        else:
            optimizer = optim.Adam(all_params, lr=1e-4)
            baseline_reward = 0.5  # running mean baseline

            episode_rewards_hist = []
            episode_satisfaction_hist = []

            for ep in range(0, ppo_episodes, ppo_batch_size):
                batch_log_probs = []
                batch_rewards = []
                batch_final_c = []

                for _ in range(ppo_batch_size):
                    reward, log_probs, final_c = run_episode(
                        agent, spec, max_swaps=300, dense_reward=True
                    )
                    batch_log_probs.append(log_probs)
                    batch_rewards.append(reward)
                    batch_final_c.append(final_c)

                mean_r = float(np.mean(batch_rewards))
                episode_rewards_hist.append(mean_r)
                tol = spec.tolerances.get("clustering", 0.05)
                sat = float(np.mean([abs(c - clustering_target) <= tol for c in batch_final_c]))
                episode_satisfaction_hist.append(sat)

                # Update baseline (exponential moving average)
                baseline_reward = 0.9 * baseline_reward + 0.1 * mean_r

                # REINFORCE update
                loss = reinforce_update(optimizer, batch_log_probs, batch_rewards, baseline_reward)

                if (ep // ppo_batch_size) % 5 == 0:
                    logger.info(
                        f"  Episode {ep+ppo_batch_size}/{ppo_episodes}: "
                        f"mean_reward={mean_r:.4f}, satisfaction={sat:.3f}, loss={loss:.4f}"
                    )
                    rows.append({
                        "phase": "ppo_episode",
                        "episode": ep + ppo_batch_size,
                        "mean_reward": mean_r,
                        "satisfaction": sat,
                        "loss": loss,
                    })

        # Evaluate after PPO
        ppo_results = evaluate_agent(agent, spec, n_eval)
        logger.info(f"After PPO: mean={ppo_results['mean_c']:.4f}, satisfaction={ppo_results['satisfaction']:.3f}")
        rows.append({"phase": "after_ppo", **ppo_results})

    # ── Greedy baseline ────────────────────────────────────────────────────────
    logger.info(f"\n[Baseline] Greedy evaluation on {n_eval} trials ...")
    greedy_results = evaluate_greedy(spec, n_eval)
    logger.info(f"Greedy: mean={greedy_results['mean_c']:.4f}, satisfaction={greedy_results['satisfaction']:.3f}")
    rows.append({"phase": "greedy", **greedy_results})

    # ── Save & Summary ─────────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp11_ppo.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"\nResults saved to {out_path}")

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY")
    logger.info("=" * 65)
    logger.info(f"Target C = {clustering_target:.3f}")
    for phase_name in ["after_bc", "after_ppo", "greedy"]:
        subset = df[df["phase"] == phase_name]
        if not subset.empty and "satisfaction" in subset.columns:
            row = subset.iloc[0]
            logger.info(
                f"  {phase_name:12s}: mean={row.get('mean_c', 'N/A'):.4f}, "
                f"satisfaction={row.get('satisfaction', 'N/A'):.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 11: PPO Fine-tuning")
    parser.add_argument("--n-nodes", type=int, default=100)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--clustering", type=float, default=0.30)
    parser.add_argument("--n-graphs-bc", type=int, default=200)
    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--ppo-episodes", type=int, default=200)
    parser.add_argument("--ppo-batch-size", type=int, default=8)
    parser.add_argument("--n-eval", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    main(
        n_nodes=args.n_nodes,
        avg_degree=args.avg_degree,
        clustering_target=args.clustering,
        n_graphs_bc=args.n_graphs_bc,
        bc_epochs=args.bc_epochs,
        ppo_episodes=args.ppo_episodes,
        ppo_batch_size=args.ppo_batch_size,
        n_eval=args.n_eval,
        device=args.device,
    )
