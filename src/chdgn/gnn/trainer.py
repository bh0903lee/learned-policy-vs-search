"""
Behavior Cloning Trainer for CHDGN GNN Agents.

Trains GNN agents by imitating the algorithmic stages.

Data generation:
    For each training example:
        1. Generate graph G with Stage 1
        2. Run one greedy swap (e.g., _try_increase_clustering)
        3. Record (G_before, swap_performed) as positive example
        4. Record (G_before, random_valid_swap) as negative example

Training loop:
    For each batch:
        - Compute node embeddings via GNN
        - Score candidate swaps
        - BCE loss: positive swaps should score high, negative swaps low
"""

from __future__ import annotations

import logging
import random
import time
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from .base import SwapAgent
from .graph_features import graph_to_tensors

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

logger = logging.getLogger(__name__)


def _generate_stage1_graph(spec: "ConstraintSpec") -> nx.Graph:
    """Generate a graph with the degree sequence from the spec (Stage 1 output)."""
    from ..stages.stage1_degree import Stage1DegreeSequence
    stage1 = Stage1DegreeSequence(spec)
    return stage1.run()


def _collect_greedy_swap_stage2(
    G: nx.Graph,
    direction: str = "increase",
) -> tuple[tuple, nx.Graph] | None:
    """
    Run one greedy Stage 2 swap and return ((u,v,a,b), G_after) or None.
    """
    from ..stages.stage2_clustering import _try_increase_clustering, _try_decrease_clustering
    G_copy = G.copy()
    before_edges = set(G_copy.edges())
    if direction == "increase":
        success = _try_increase_clustering(G_copy)
    else:
        success = _try_decrease_clustering(G_copy)

    if not success:
        return None

    after_edges = set(G_copy.edges())
    removed = list(before_edges - after_edges)
    if len(removed) < 2:
        return None

    u, v = removed[0]
    a, b = removed[1]
    return (u, v, a, b), G_copy


def _collect_greedy_swap_stage3(
    G: nx.Graph,
    direction: str = "decrease",
) -> tuple[tuple, nx.Graph] | None:
    """Run one greedy Stage 3 swap and return swap tuple or None."""
    from ..stages.stage3_path import _try_decrease_path_length, _try_increase_path_length
    G_copy = G.copy()
    before_edges = set(G_copy.edges())
    if direction == "decrease":
        success = _try_decrease_path_length(G_copy)
    else:
        success = _try_increase_path_length(G_copy)

    if not success:
        return None

    after_edges = set(G_copy.edges())
    removed = list(before_edges - after_edges)
    if len(removed) < 2:
        return None

    u, v = removed[0]
    a, b = removed[1]
    return (u, v, a, b), G_copy


def _collect_greedy_swap_stage4(
    G: nx.Graph,
    direction: str = "increase",
) -> tuple[tuple, nx.Graph] | None:
    """Run one greedy Stage 4 swap and return swap tuple or None."""
    from ..stages.stage4_community import (
        _try_increase_modularity,
        _try_decrease_modularity,
        _detect_communities,
    )
    partition = _detect_communities(G)
    G_copy = G.copy()
    before_edges = set(G_copy.edges())
    if direction == "increase":
        success = _try_increase_modularity(G_copy, partition)
    else:
        success = _try_decrease_modularity(G_copy, partition)

    if not success:
        return None

    after_edges = set(G_copy.edges())
    removed = list(before_edges - after_edges)
    if len(removed) < 2:
        return None

    u, v = removed[0]
    a, b = removed[1]
    return (u, v, a, b), G_copy


def _sample_random_swap(G: nx.Graph, n_attempts: int = 50) -> tuple | None:
    """Return a random valid degree-preserving swap as (u, v, a, b), or None."""
    edges = list(G.edges())
    if len(edges) < 2:
        return None
    rng = random.Random()
    for _ in range(n_attempts):
        e1, e2 = rng.sample(edges, 2)
        u, v = e1
        a, b = e2
        if u == a or u == b or v == a or v == b:
            continue
        if not G.has_edge(u, a) and not G.has_edge(v, b):
            return (u, v, a, b)
        if not G.has_edge(u, b) and not G.has_edge(v, a):
            return (u, b, v, a)
    return None


_STAGE_SWAP_COLLECTORS = {
    2: _collect_greedy_swap_stage2,
    3: _collect_greedy_swap_stage3,
    4: _collect_greedy_swap_stage4,
}


class BehaviorCloningTrainer:
    """
    Trains GNN agents by imitating the algorithmic stages.

    Parameters
    ----------
    agent : SwapAgent
        The GNN agent to train (Stage2ClusteringAgent, etc.).
    stage : int
        Which CHDGN stage (2, 3, or 4).
    spec : ConstraintSpec
        Constraint specification used to generate training graphs.
    direction : str
        Swap direction, e.g. 'increase' for clustering/modularity, 'decrease' for APL.
    device : str
        Torch device.
    n_negatives : int
        Number of negative (random) swaps per positive example.
    """

    def __init__(
        self,
        agent: SwapAgent,
        stage: int,
        spec: "ConstraintSpec",
        direction: str = "increase",
        device: str = "cpu",
        n_negatives: int = 3,
    ):
        self.agent = agent
        self.stage = stage
        self.spec = spec
        self.direction = direction
        self.device = device
        self.n_negatives = n_negatives

        if stage not in _STAGE_SWAP_COLLECTORS:
            raise ValueError(f"stage must be 2, 3, or 4 (got {stage})")

        self._swap_collector = _STAGE_SWAP_COLLECTORS[stage]

    # ── Data generation ────────────────────────────────────────────────────────

    def generate_training_data(self, n_graphs: int = 100) -> list:
        """
        Generate labeled swap examples via behavior cloning.

        For each graph:
            - Generate graph G via Stage 1
            - Run one greedy swap to get a positive example
            - Sample n_negatives random valid swaps as negatives

        Returns
        -------
        list of dicts with keys:
            'graph', 'nodes', 'node_idx', 'tensors', 'positive', 'negatives'
        """
        data = []
        n_success = 0
        t0 = time.time()

        logger.info(
            f"BehaviorCloningTrainer: generating {n_graphs} training examples "
            f"(stage={self.stage}, direction={self.direction})"
        )

        for i in range(n_graphs):
            G = _generate_stage1_graph(self.spec)
            result = self._swap_collector(G, self.direction)
            if result is None:
                continue
            pos_swap, _ = result

            # Sample negative swaps
            negs = []
            for _ in range(self.n_negatives * 5):
                neg = _sample_random_swap(G)
                if neg is not None and neg != pos_swap:
                    negs.append(neg)
                    if len(negs) >= self.n_negatives:
                        break

            if not negs:
                continue

            nodes = list(G.nodes())
            node_idx = {n: j for j, n in enumerate(nodes)}
            tensors = graph_to_tensors(G, include_spectral=(self.stage == 3))

            data.append({
                "graph": G,
                "nodes": nodes,
                "node_idx": node_idx,
                "tensors": tensors,
                "positive": pos_swap,
                "negatives": negs,
            })
            n_success += 1

            if (i + 1) % 20 == 0:
                logger.info(f"  Generated {i+1}/{n_graphs} examples ({n_success} valid)")

        elapsed = time.time() - t0
        logger.info(
            f"Data generation done: {n_success}/{n_graphs} valid examples in {elapsed:.1f}s"
        )
        return data

    # ── Training loop ──────────────────────────────────────────────────────────

    def train(
        self,
        n_epochs: int = 50,
        batch_size: int = 32,
        data: list | None = None,
        n_graphs: int = 100,
    ) -> dict:
        """
        Train the agent via behavior cloning.

        Parameters
        ----------
        n_epochs   : number of training epochs
        batch_size : number of examples per batch
        data       : pre-generated training data (or generate fresh if None)
        n_graphs   : number of graphs to generate if data is None

        Returns
        -------
        dict with training history: {'epoch_losses', 'epoch_accuracies'}
        """
        if data is None:
            data = self.generate_training_data(n_graphs=n_graphs)

        if not data:
            logger.warning("No training data available.")
            return {"epoch_losses": [], "epoch_accuracies": []}

        epoch_losses = []
        epoch_accs = []
        rng = random.Random(42)

        logger.info(
            f"Training agent on {len(data)} examples for {n_epochs} epochs "
            f"(batch_size={batch_size})"
        )

        for epoch in range(n_epochs):
            rng.shuffle(data)
            batches = [
                data[i:i + batch_size]
                for i in range(0, len(data), batch_size)
            ]

            batch_losses = []
            batch_accs = []

            for batch in batches:
                metrics = self.agent.train_step(batch)
                batch_losses.append(metrics.get("loss", 0.0))
                batch_accs.append(metrics.get("accuracy", 0.0))

            avg_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
            avg_acc = float(np.mean(batch_accs)) if batch_accs else 0.0
            epoch_losses.append(avg_loss)
            epoch_accs.append(avg_acc)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(
                    f"  Epoch {epoch+1:3d}/{n_epochs}: "
                    f"loss={avg_loss:.4f}, acc={avg_acc:.4f}"
                )

        return {"epoch_losses": epoch_losses, "epoch_accuracies": epoch_accs}

    # ── Evaluation ─────────────────────────────────────────────────────────────

    def evaluate(self, n_eval: int = 20) -> dict:
        """
        Evaluate agent swap quality on fresh graphs.

        Metrics:
            - swap_success_rate: fraction of propose_swap calls that return a valid swap
            - constraint_improvement: fraction of swaps that move the constraint in the
              correct direction

        Returns
        -------
        dict with 'swap_success_rate', 'constraint_improvement', 'n_eval'
        """
        n_success = 0
        n_improvement = 0

        constraint_fn = self._get_constraint_fn()

        for _ in range(n_eval):
            G = _generate_stage1_graph(self.spec)
            before_val = constraint_fn(G)

            swap = self.agent.propose_swap(G, self.spec, direction=self.direction)
            if swap is None:
                continue

            # Validate and apply swap
            u, v, a, b = swap.u, swap.v, swap.a, swap.b
            if not (G.has_edge(u, v) and G.has_edge(a, b)):
                continue
            if G.has_edge(u, a) or G.has_edge(v, b):
                continue

            G_after = G.copy()
            G_after.remove_edge(u, v)
            G_after.remove_edge(a, b)
            G_after.add_edge(u, a)
            G_after.add_edge(v, b)

            after_val = constraint_fn(G_after)
            n_success += 1

            if self.direction in ("increase",) and after_val > before_val:
                n_improvement += 1
            elif self.direction in ("decrease",) and after_val < before_val:
                n_improvement += 1

        swap_success_rate = n_success / max(n_eval, 1)
        constraint_improvement = n_improvement / max(n_success, 1)

        results = {
            "swap_success_rate": swap_success_rate,
            "constraint_improvement": constraint_improvement,
            "n_eval": n_eval,
            "n_success": n_success,
            "n_improvement": n_improvement,
        }
        logger.info(
            f"Evaluation: swap_success={swap_success_rate:.3f}, "
            f"improvement={constraint_improvement:.3f}"
        )
        return results

    def _get_constraint_fn(self):
        """Return a function that computes the target constraint value for a graph."""
        if self.stage == 2:
            return nx.average_clustering
        elif self.stage == 3:
            def apl(G):
                try:
                    lcc = max(nx.connected_components(G), key=len)
                    return nx.average_shortest_path_length(G.subgraph(lcc))
                except Exception:
                    return float("inf")
            return apl
        elif self.stage == 4:
            def modularity(G):
                try:
                    from networkx.algorithms.community import greedy_modularity_communities
                    from networkx.algorithms.community.quality import modularity as nx_mod
                    comms = list(greedy_modularity_communities(G))
                    return nx_mod(G, comms)
                except Exception:
                    return 0.0
            return modularity
        else:
            return lambda G: 0.0
