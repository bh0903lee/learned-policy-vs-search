"""
Stage 2 GNN Agent: Clustering Coefficient

Architecture: 2-layer GCN → node embeddings → edge scoring MLP

For INCREASE clustering:
    Score each candidate "triangle-closing" swap (u, v, a, b) where
    adding (u, v) closes a triangle.
    Score = sigmoid(MLP([h_u || h_v || h_a || h_b || delta_C_estimate]))

Training signal (behavior cloning):
    Positive: swaps from Stage2Clustering greedy algorithm that increase C
    Negative: random valid swaps that don't change C

Falls back to greedy algorithm if torch is unavailable.
"""

from __future__ import annotations

import logging
import os
import random
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from .base import SwapAgent, SwapProposal
from .graph_features import graph_to_tensors, edge_candidates

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

logger = logging.getLogger(__name__)

# ── Optional torch import ────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("torch not available — Stage2ClusteringAgent using greedy fallback.")


# ── Manual GCN (no torch_geometric needed) ───────────────────────────────────

if HAS_TORCH:
    class GCNLayer(nn.Module):
        """Single GCN layer: mean-aggregation over neighbors + linear transform."""

        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)
            self.act = nn.ReLU()

        def forward(
            self,
            x: "torch.Tensor",       # (N, in_dim)
            edge_index: "torch.Tensor",  # (2, E)
            N: int,
        ) -> "torch.Tensor":          # (N, out_dim)
            # Aggregate neighbor features (mean pooling)
            if edge_index.shape[1] == 0:
                agg = x
            else:
                src, dst = edge_index[0], edge_index[1]
                # sum neighbor features
                agg = torch.zeros_like(x)
                agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, x.shape[1]), x[src])
                # compute degree for normalization
                deg = torch.zeros(N, dtype=x.dtype, device=x.device)
                deg.scatter_add_(0, dst, torch.ones(dst.shape[0], dtype=x.dtype, device=x.device))
                deg = deg.clamp(min=1.0).unsqueeze(1)
                agg = agg / deg
                # include self-loop
                agg = (agg + x) / 2.0

            return self.act(self.linear(agg))

    class GCNEncoder(nn.Module):
        """2-layer GCN that produces node embeddings."""

        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2):
            super().__init__()
            layers = []
            dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
            for i in range(n_layers):
                layers.append(GCNLayer(dims[i], dims[i + 1]))
            self.layers = nn.ModuleList(layers)

        def forward(
            self,
            x: "torch.Tensor",
            edge_index: "torch.Tensor",
        ) -> "torch.Tensor":
            N = x.shape[0]
            for layer in self.layers:
                x = layer(x, edge_index, N)
            return x

    class SwapScoreMLP(nn.Module):
        """MLP that scores a swap given concatenated embeddings of 4 nodes."""

        def __init__(self, embed_dim: int):
            super().__init__()
            in_dim = embed_dim * 4  # [h_u || h_v || h_a || h_b]
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.ReLU(),
                nn.Linear(in_dim // 2, 1),
            )

        def forward(self, h_u, h_v, h_a, h_b) -> "torch.Tensor":
            x = torch.cat([h_u, h_v, h_a, h_b], dim=-1)
            return self.mlp(x).squeeze(-1)


class Stage2ClusteringAgent(SwapAgent):
    """
    GNN-based clustering swap agent.

    If torch is available, uses a 2-layer GCN + swap scoring MLP.
    Otherwise falls back to the greedy _try_increase_clustering algorithm.

    Parameters
    ----------
    hidden_dim : GCN hidden dimension
    n_layers   : number of GCN message-passing layers
    device     : 'cpu', 'cuda', etc.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 2,
        device: str = "cpu",
    ):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.device = device

        if HAS_TORCH:
            # Feature dim is 6 (base features from node_features())
            self.encoder = GCNEncoder(
                in_dim=6,
                hidden_dim=hidden_dim,
                out_dim=hidden_dim,
                n_layers=n_layers,
            ).to(device)
            self.scorer = SwapScoreMLP(embed_dim=hidden_dim).to(device)
            self.optimizer = torch.optim.Adam(
                list(self.encoder.parameters()) + list(self.scorer.parameters()),
                lr=1e-3,
            )
            self.loss_fn = nn.BCEWithLogitsLoss()
            logger.info(
                f"Stage2ClusteringAgent initialized with torch "
                f"(hidden={hidden_dim}, layers={n_layers}, device={device})"
            )
        else:
            self.encoder = None
            self.scorer = None
            logger.info("Stage2ClusteringAgent: torch unavailable, using greedy fallback.")

    # ── Core inference ────────────────────────────────────────────────────────

    def propose_swap(
        self,
        G: nx.Graph,
        spec: "ConstraintSpec",
        direction: str = "increase",
        n_candidates: int = 20,
        **kwargs,
    ) -> "SwapProposal | None":
        """
        Propose a swap that moves clustering toward the spec target.

        Parameters
        ----------
        G          : current graph
        spec       : ConstraintSpec
        direction  : 'increase' or 'decrease'
        n_candidates : number of random candidate swaps to score

        Returns
        -------
        SwapProposal or None
        """
        if not HAS_TORCH or self.encoder is None:
            return self._greedy_fallback(G, direction)

        return self._gnn_propose(G, direction, n_candidates)

    def _gnn_propose(
        self,
        G: nx.Graph,
        direction: str,
        n_candidates: int,
    ) -> "SwapProposal | None":
        """Use GCN to score and rank candidate swaps."""
        tensors = graph_to_tensors(G, include_spectral=False)
        x = torch.tensor(tensors["node_feat"], dtype=torch.float32, device=self.device)
        edge_index = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)

        with torch.no_grad():
            h = self.encoder(x, edge_index)  # (N, hidden_dim)

        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        nt_edges = edge_candidates(G, "clustering", spec=None)

        if len(nt_edges) < 2:
            return self._greedy_fallback(G, direction)

        # Generate candidate swaps
        candidates = self._sample_candidates(G, nodes, node_idx, nt_edges, n_candidates, direction)
        if not candidates:
            return self._greedy_fallback(G, direction)

        # Score each candidate
        best_swap, best_score = None, -float("inf")
        for (u, v, a, b) in candidates:
            iu, iv, ia, ib = node_idx[u], node_idx[v], node_idx[a], node_idx[b]
            score = self.scorer(
                h[iu].unsqueeze(0),
                h[iv].unsqueeze(0),
                h[ia].unsqueeze(0),
                h[ib].unsqueeze(0),
            ).item()
            if score > best_score:
                best_score = score
                best_swap = SwapProposal(u, v, a, b)

        return best_swap

    def _sample_candidates(
        self,
        G: nx.Graph,
        nodes: list,
        node_idx: dict,
        nt_edges: list,
        n: int,
        direction: str,
    ) -> list[tuple]:
        """Sample n candidate swaps of the appropriate type."""
        rng = random.Random()
        candidates = []

        if direction == "increase":
            # Find triangle-closing swaps: (u,v) would close a triangle
            for _ in range(n * 5):
                if len(candidates) >= n:
                    break
                if not nt_edges:
                    break
                u_node, a_node = rng.choice(nt_edges)  # edge to remove
                nbrs_u = set(G.neighbors(u_node))

                # Find v: non-neighbor of u that shares a neighbor (triangle-closing)
                potential_v = [
                    nd for nd in nodes
                    if nd != u_node
                    and not G.has_edge(u_node, nd)
                    and len(nbrs_u & set(G.neighbors(nd))) > 0
                ]
                if not potential_v:
                    continue
                v_node = rng.choice(potential_v)
                nbrs_v = set(G.neighbors(v_node))

                # Find b: neighbor of v, not u, not a, no edge (a, b)
                b_candidates = [
                    nd for nd in nbrs_v
                    if nd != u_node and nd != a_node and not G.has_edge(a_node, nd)
                ]
                if not b_candidates:
                    continue
                b_node = rng.choice(b_candidates)
                candidates.append((u_node, v_node, a_node, b_node))

        else:  # decrease
            for _ in range(n * 5):
                if len(candidates) >= n:
                    break
                if len(nt_edges) < 2:
                    break
                e1, e2 = rng.sample(nt_edges, 2)
                u, v = e1
                a, b = e2
                if u == a or u == b or v == a or v == b:
                    continue
                if not G.has_edge(u, a) and not G.has_edge(v, b):
                    candidates.append((u, v, a, b))

        return candidates

    def propose_swap_with_logprob(
        self,
        G: nx.Graph,
        spec: "ConstraintSpec",
        direction: str = "increase",
        n_candidates: int = 20,
    ) -> "tuple[SwapProposal, torch.Tensor] | None":
        """
        Propose a swap sampled from the policy distribution, returning (swap, log_prob).
        Used for REINFORCE/PPO training. Returns None if no valid candidates.
        """
        if not HAS_TORCH or self.encoder is None:
            return None

        tensors = graph_to_tensors(G, include_spectral=False)
        x = torch.tensor(tensors["node_feat"], dtype=torch.float32, device=self.device)
        edge_index = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)

        h = self.encoder(x, edge_index)  # (N, hidden_dim) — keep gradients for PPO

        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        nt_edges = edge_candidates(G, "clustering", spec=None)

        if len(nt_edges) < 2:
            return None

        candidates = self._sample_candidates(G, nodes, node_idx, nt_edges, n_candidates, direction)
        if not candidates:
            return None

        # Score all candidates and compute softmax probabilities
        scores = []
        for (u, v, a, b) in candidates:
            iu, iv, ia, ib = node_idx[u], node_idx[v], node_idx[a], node_idx[b]
            s = self.scorer(h[iu].unsqueeze(0), h[iv].unsqueeze(0),
                            h[ia].unsqueeze(0), h[ib].unsqueeze(0))
            scores.append(s)

        scores_tensor = torch.cat(scores, dim=0)  # (K,)
        log_probs = torch.log_softmax(scores_tensor, dim=0)

        # Sample from distribution (for exploration)
        with torch.no_grad():
            probs = torch.softmax(scores_tensor.detach(), dim=0)
            idx = torch.multinomial(probs, 1).item()

        chosen = candidates[idx]
        return SwapProposal(*chosen), log_probs[idx]

    def _greedy_fallback(self, G: nx.Graph, direction: str) -> "SwapProposal | None":
        """Fall back to the greedy algorithm from stage2_clustering.py."""
        from ..stages.stage2_clustering import _try_increase_clustering, _try_decrease_clustering
        G_copy = G.copy()
        if direction == "increase":
            success = _try_increase_clustering(G_copy)
        else:
            success = _try_decrease_clustering(G_copy)

        if not success:
            return None

        # Determine what changed
        orig_edges = set(G.edges())
        new_edges = set(G_copy.edges())
        removed = list(orig_edges - new_edges)
        added = list(new_edges - orig_edges)

        if len(removed) >= 2 and len(added) >= 2:
            u, v = removed[0]
            a, b = removed[1]
            return SwapProposal(u, v, a, b)
        return None

    # ── Training ──────────────────────────────────────────────────────────────

    def train_step(self, batch) -> dict:
        """
        One behavior-cloning training step.

        Parameters
        ----------
        batch : list of dicts, each with:
            'tensors'   : graph_to_tensors output
            'node_idx'  : node->index mapping
            'positive'  : (u, v, a, b) positive swap
            'negatives' : list of (u, v, a, b) negative swaps

        Returns
        -------
        dict with 'loss' and 'accuracy'
        """
        if not HAS_TORCH:
            return {"loss": 0.0, "accuracy": 0.0}

        self.encoder.train()
        self.scorer.train()
        self.optimizer.zero_grad()

        total_loss = 0.0
        n_correct = 0
        n_total = 0

        for item in batch:
            tensors = item["tensors"]
            node_idx = item["node_idx"]
            pos = item["positive"]
            negs = item["negatives"]

            x = torch.tensor(tensors["node_feat"], dtype=torch.float32, device=self.device)
            ei = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)
            h = self.encoder(x, ei)

            def score(swap):
                iu = node_idx[swap[0]]
                iv = node_idx[swap[1]]
                ia = node_idx[swap[2]]
                ib = node_idx[swap[3]]
                return self.scorer(
                    h[iu].unsqueeze(0),
                    h[iv].unsqueeze(0),
                    h[ia].unsqueeze(0),
                    h[ib].unsqueeze(0),
                )

            pos_score = score(pos)
            pos_label = torch.ones(1, device=self.device)
            loss = self.loss_fn(pos_score, pos_label)

            for neg in negs:
                neg_score = score(neg)
                neg_label = torch.zeros(1, device=self.device)
                loss = loss + self.loss_fn(neg_score, neg_label)

            total_loss += loss.item()
            # Accuracy: positive scored higher than all negatives
            if negs:
                neg_scores = torch.stack([score(neg) for neg in negs])
                if pos_score.item() > neg_scores.max().item():
                    n_correct += 1
            n_total += 1
            loss.backward()

        self.optimizer.step()

        return {
            "loss": total_loss / max(len(batch), 1),
            "accuracy": n_correct / max(n_total, 1),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        if not HAS_TORCH:
            logger.warning("save() called but torch unavailable — nothing saved.")
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "scorer": self.scorer.state_dict(),
                "hidden_dim": self.hidden_dim,
                "n_layers": self.n_layers,
            },
            path,
        )
        logger.info(f"Stage2ClusteringAgent saved to {path}")

    def load(self, path: str) -> None:
        if not HAS_TORCH:
            logger.warning("load() called but torch unavailable — nothing loaded.")
            return
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.scorer.load_state_dict(ckpt["scorer"])
        logger.info(f"Stage2ClusteringAgent loaded from {path}")
