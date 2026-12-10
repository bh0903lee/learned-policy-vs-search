"""
Experiment 09: GNN Agent Training and Evaluation (Phase 2)

Trains Stage 2-4 GNN agents via behavior cloning from algorithmic stages,
then evaluates constraint satisfaction improvement over greedy baseline.

Smoke test usage (fast):
    python poc/exp09_gnn_agent.py --n-graphs 100 --n-epochs 10 --n-eval 20

Full training:
    python poc/exp09_gnn_agent.py --n-graphs 500 --n-epochs 50 --n-eval 50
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

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics
from chdgn.gnn import Stage2GNNAgent, Stage3GNNAgent, Stage4GNNAgent
from chdgn.gnn.trainer import BehaviorCloningTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ── Greedy baseline evaluation ─────────────────────────────────────────────────

def eval_greedy_baseline(spec: ConstraintSpec, n_eval: int = 20) -> dict:
    """
    Evaluate greedy CHDGN on clustering constraint.
    Returns mean clustering value and satisfaction rate.
    """
    target = spec.clustering
    tol = spec.tolerances.get("clustering", 0.05)
    vals = []
    satisfied = []
    t0 = time.time()

    for i in range(n_eval):
        gen = CHDGN(spec, stage_configs={"stage2": {"max_iterations": 5000}}, verbose=False)
        G = gen.generate()
        c = nx.average_clustering(G)
        vals.append(c)
        satisfied.append(float(abs(c - target) <= tol))

    elapsed = time.time() - t0
    return {
        "method": "greedy",
        "clustering_mean": float(np.mean(vals)),
        "clustering_std": float(np.std(vals)),
        "satisfaction_rate": float(np.mean(satisfied)),
        "n_eval": n_eval,
        "elapsed_sec": elapsed,
    }


# ── GNN agent evaluation ───────────────────────────────────────────────────────

def eval_gnn_agent(
    agent: Stage2GNNAgent,
    spec: ConstraintSpec,
    n_eval: int = 20,
) -> dict:
    """
    Evaluate a trained Stage2 GNN agent:
    - Generates Stage 1 graphs
    - Applies GNN-proposed swaps (up to max_swaps times)
    - Measures final clustering
    """
    from chdgn.stages.stage1_degree import Stage1DegreeSequence

    target = spec.clustering
    tol = spec.tolerances.get("clustering", 0.05)
    vals = []
    satisfied = []
    swap_counts = []
    t0 = time.time()

    for _ in range(n_eval):
        stage1 = Stage1DegreeSequence(spec)
        G = stage1.run()

        n_swaps = 0
        max_swaps = 500
        for _ in range(max_swaps):
            current_c = nx.average_clustering(G)
            if abs(current_c - target) <= tol:
                break

            direction = "increase" if current_c < target else "decrease"
            swap = agent.propose_swap(G, spec, direction=direction)
            if swap is None:
                break

            u, v, a, b = swap.u, swap.v, swap.a, swap.b
            # Validate swap
            if (G.has_edge(u, v) and G.has_edge(a, b)
                    and not G.has_edge(u, a) and not G.has_edge(v, b)
                    and u != a and v != b):
                G.remove_edge(u, v)
                G.remove_edge(a, b)
                G.add_edge(u, a)
                G.add_edge(v, b)
                n_swaps += 1

        final_c = nx.average_clustering(G)
        vals.append(final_c)
        satisfied.append(float(abs(final_c - target) <= tol))
        swap_counts.append(n_swaps)

    elapsed = time.time() - t0
    return {
        "method": "gnn_agent",
        "clustering_mean": float(np.mean(vals)),
        "clustering_std": float(np.std(vals)),
        "satisfaction_rate": float(np.mean(satisfied)),
        "n_eval": n_eval,
        "elapsed_sec": elapsed,
        "avg_swaps_applied": float(np.mean(swap_counts)),
    }


# ── Main experiment ────────────────────────────────────────────────────────────

def main(
    n_nodes: int = 50,
    avg_degree: float = 6.0,
    clustering_target: float = 0.3,
    n_graphs: int = 100,
    n_epochs: int = 10,
    n_eval: int = 20,
    device: str = "cpu",
):
    logger.info("=" * 60)
    logger.info("Experiment 09: GNN Agent Training and Evaluation")
    logger.info("=" * 60)
    logger.info(
        f"Config: n_nodes={n_nodes}, avg_degree={avg_degree}, "
        f"clustering={clustering_target}, n_graphs={n_graphs}, "
        f"n_epochs={n_epochs}, n_eval={n_eval}, device={device}"
    )

    spec = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=clustering_target,
    )

    results_rows = []

    # ── Step 1: Generate training data ─────────────────────────────────────────
    logger.info("\n[Step 1] Generating training data ...")
    agent = Stage2GNNAgent(hidden_dim=64, n_layers=2, device=device)
    trainer = BehaviorCloningTrainer(
        agent=agent,
        stage=2,
        spec=spec,
        direction="increase",
        device=device,
        n_negatives=3,
    )
    t0 = time.time()
    data = trainer.generate_training_data(n_graphs=n_graphs)
    logger.info(f"Training data: {len(data)} examples in {time.time()-t0:.1f}s")

    # ── Step 2: Train Stage2 agent ─────────────────────────────────────────────
    logger.info(f"\n[Step 2] Training Stage2 agent for {n_epochs} epochs ...")
    history = trainer.train(
        n_epochs=n_epochs,
        batch_size=min(32, max(1, len(data) // 4)),
        data=data,
    )

    if history["epoch_losses"]:
        final_loss = history["epoch_losses"][-1]
        final_acc = history["epoch_accuracies"][-1]
        logger.info(f"Training complete: final_loss={final_loss:.4f}, acc={final_acc:.4f}")
        results_rows.append({
            "phase": "training",
            "epoch": n_epochs,
            "loss": final_loss,
            "accuracy": final_acc,
        })

    # ── Step 3: Evaluate GNN agent ─────────────────────────────────────────────
    logger.info(f"\n[Step 3] Evaluating GNN agent on {n_eval} test graphs ...")
    gnn_results = eval_gnn_agent(agent, spec, n_eval=n_eval)
    logger.info(
        f"GNN agent:  clustering={gnn_results['clustering_mean']:.4f} "
        f"(±{gnn_results['clustering_std']:.4f}), "
        f"satisfaction={gnn_results['satisfaction_rate']:.3f}"
    )
    results_rows.append({
        "phase": "eval_gnn",
        **gnn_results,
    })

    # ── Step 4: Evaluate greedy baseline ──────────────────────────────────────
    logger.info(f"\n[Step 4] Evaluating greedy baseline on {n_eval} test graphs ...")
    greedy_results = eval_greedy_baseline(spec, n_eval=n_eval)
    logger.info(
        f"Greedy:     clustering={greedy_results['clustering_mean']:.4f} "
        f"(±{greedy_results['clustering_std']:.4f}), "
        f"satisfaction={greedy_results['satisfaction_rate']:.3f}"
    )
    results_rows.append({
        "phase": "eval_greedy",
        **greedy_results,
    })

    # ── Step 5: Save results ───────────────────────────────────────────────────
    out_path = RESULTS_DIR / "exp09_gnn_agent.csv"
    df = pd.DataFrame(results_rows)
    df.to_csv(out_path, index=False)
    logger.info(f"\nResults saved to {out_path}")

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Target clustering: {clustering_target:.3f}")
    logger.info(
        f"GNN agent:   mean={gnn_results['clustering_mean']:.4f}, "
        f"satisfaction={gnn_results['satisfaction_rate']:.3f}, "
        f"avg_swaps={gnn_results.get('avg_swaps_applied', 0):.1f}"
    )
    logger.info(
        f"Greedy only: mean={greedy_results['clustering_mean']:.4f}, "
        f"satisfaction={greedy_results['satisfaction_rate']:.3f}"
    )

    delta = gnn_results["satisfaction_rate"] - greedy_results["satisfaction_rate"]
    logger.info(
        f"GNN vs Greedy satisfaction delta: {delta:+.3f} "
        f"({'better' if delta > 0 else 'worse' if delta < 0 else 'equal'})"
    )
    logger.info("=" * 60)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 09: GNN Agent Training (Phase 2)")
    parser.add_argument("--n-nodes", type=int, default=50)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--clustering", type=float, default=0.3)
    parser.add_argument("--n-graphs", type=int, default=100)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    main(
        n_nodes=args.n_nodes,
        avg_degree=args.avg_degree,
        clustering_target=args.clustering,
        n_graphs=args.n_graphs,
        n_epochs=args.n_epochs,
        n_eval=args.n_eval,
        device=args.device,
    )
