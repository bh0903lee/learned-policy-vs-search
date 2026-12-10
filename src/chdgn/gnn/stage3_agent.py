"""
Stage 3 GNN Agent: Average Path Length

Architecture: 2-layer GraphSAGE-style GCN + Laplacian eigenvector features

Candidate swaps are scored by estimated APL reduction:
  - Add edge between far-apart nodes (shortcut) while preserving degree sequence
  - Only operates on non-triangle edges (constraint inheritance from Stage 2)

Falls back to greedy _try_decrease_path_length when torch is unavailable.
"""

from __future__ import annotations

import logging
import os
import random
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from .base import SwapAgent, SwapProposal
from .graph_features import graph_to_tensors, node_features, edge_candidates

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("torch not available — Stage3PathLengthAgent using greedy fallback.")


if HAS_TORCH:
    class SAGELayer(nn.Module):
        """GraphSAGE-style layer: concatenate self + mean-neighbor, then linear."""

        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.linear = nn.Linear(in_dim * 2, out_dim)
            self.act = nn.ReLU()

        def forward(
            self,
            x: "torch.Tensor",
            edge_index: "torch.Tensor",
            N: int,
        ) -> "torch.Tensor":
            if edge_index.shape[1] == 0:
                agg = torch.zeros_like(x)
            else:
                src, dst = edge_index[0], edge_index[1]
                agg = torch.zeros_like(x)
                agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, x.shape[1]), x[src])
                deg = torch.zeros(N, dtype=x.dtype, device=x.device)
                deg.scatter_add_(0, dst, torch.ones(dst.shape[0], dtype=x.dtype, device=x.device))
                deg = deg.clamp(min=1.0).unsqueeze(1)
                agg = agg / deg

            # Concatenate self + aggregated neighbor
            combined = torch.cat([x, agg], dim=-1)
            return self.act(self.linear(combined))

    class SAGEEncoder(nn.Module):
        """2-layer GraphSAGE encoder with spectral PE support."""

        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2):
            super().__init__()
            layers = []
            dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
            for i in range(n_layers):
                layers.append(SAGELayer(dims[i], dims[i + 1]))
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

    class ShortcutScoreMLP(nn.Module):
        """
        Score a shortcut swap: given embeddings of 4 nodes,
        predict whether this swap reduces APL.
        """

        def __init__(self, embed_dim: int):
            super().__init__()
            in_dim = embed_dim * 4
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.ReLU(),
                nn.Linear(in_dim // 2, 1),
            )

        def forward(self, h_u, h_v, h_a, h_b) -> "torch.Tensor":
            x = torch.cat([h_u, h_v, h_a, h_b], dim=-1)
            return self.mlp(x).squeeze(-1)


class Stage3PathLengthAgent(SwapAgent):
    """
    GNN-based path-length swap agent.

    Uses GraphSAGE-style message passing and Laplacian eigenvector features
    to score candidate shortcut-adding swaps.

    Parameters
    ----------
    hidden_dim     : hidden dimension for SAGE encoder
    n_layers       : number of message-passing layers
    k_spectral     : number of Laplacian eigenvectors (spectral PE)
    device         : torch device string
    """

    K_SPECTRAL = 8

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 2,
        k_spectral: int = 8,
        device: str = "cpu",
    ):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.k_spectral = k_spectral
        self.device = device

        # Feature dim = 6 base + k_spectral spectral PE
        in_dim = 6 + k_spectral

        if HAS_TORCH:
            self.encoder = SAGEEncoder(
                in_dim=in_dim,
                hidden_dim=hidden_dim,
                out_dim=hidden_dim,
                n_layers=n_layers,
            ).to(device)
            self.scorer = ShortcutScoreMLP(embed_dim=hidden_dim).to(device)
            self.optimizer = torch.optim.Adam(
                list(self.encoder.parameters()) + list(self.scorer.parameters()),
                lr=1e-3,
            )
            self.loss_fn = nn.BCEWithLogitsLoss()
            logger.info(
                f"Stage3PathLengthAgent initialized with torch "
                f"(hidden={hidden_dim}, layers={n_layers}, "
                f"k_spectral={k_spectral}, device={device})"
            )
        else:
            self.encoder = None
            self.scorer = None
            logger.info("Stage3PathLengthAgent: torch unavailable, using greedy fallback.")

    # ── Core inference ────────────────────────────────────────────────────────

    def propose_swap(
        self,
        G: nx.Graph,
        spec: "ConstraintSpec",
        direction: str = "decrease",
        n_candidates: int = 20,
        **kwargs,
    ) -> "SwapProposal | None":
        """
        Propose a swap that moves APL toward spec.avg_path_length.

        Parameters
        ----------
        direction : 'decrease' to add shortcut (default), 'increase' to remove shortcut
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
        tensors = graph_to_tensors(G, include_spectral=True)
        # Pad/trim spectral features to k_spectral
        nf = tensors["node_feat"]
        if nf.shape[1] < 6 + self.k_spectral:
            pad = np.zeros((nf.shape[0], 6 + self.k_spectral - nf.shape[1]), dtype=np.float32)
            nf = np.concatenate([nf, pad], axis=1)
        else:
            nf = nf[:, :6 + self.k_spectral]

        x = torch.tensor(nf, dtype=torch.float32, device=self.device)
        edge_index = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)

        with torch.no_grad():
            h = self.encoder(x, edge_index)

        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        nt_edges = edge_candidates(G, "avg_path_length", spec=None)

        if len(nt_edges) < 2:
            return self._greedy_fallback(G, direction)

        candidates = self._sample_candidates(G, nodes, node_idx, nt_edges, n_candidates, direction)
        if not candidates:
            return self._greedy_fallback(G, direction)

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
        rng = random.Random()
        candidates = []

        if direction == "decrease":
            # Shortcut candidates: connect far-apart nodes via non-triangle edge swap
            lcc = max(nx.connected_components(G), key=len)
            lcc_list = list(lcc)

            for _ in range(n * 10):
                if len(candidates) >= n:
                    break
                # Pick far-apart pair (u, v) not yet connected
                u_node = rng.choice(lcc_list)
                try:
                    lengths = dict(
                        nx.single_source_shortest_path_length(G, u_node, cutoff=4)
                    )
                except Exception:
                    continue
                far_nodes = [
                    nd for nd, d in lengths.items()
                    if d >= 3 and not G.has_edge(u_node, nd) and nd != u_node
                ]
                if not far_nodes:
                    continue
                v_node = rng.choice(far_nodes)

                # Find non-triangle edges incident to u and v
                nt_u = [(x, y) for (x, y) in nt_edges if x == u_node or y == u_node]
                if not nt_u:
                    continue
                e_ua = rng.choice(nt_u)
                a_node = e_ua[1] if e_ua[0] == u_node else e_ua[0]
                if a_node == v_node:
                    continue

                nt_v = [(x, y) for (x, y) in nt_edges if x == v_node or y == v_node]
                b_cands = [
                    (e[1] if e[0] == v_node else e[0])
                    for e in nt_v
                    if (e[1] if e[0] == v_node else e[0]) not in (u_node, a_node)
                    and not G.has_edge(a_node, e[1] if e[0] == v_node else e[0])
                ]
                if not b_cands:
                    continue
                b_node = rng.choice(b_cands)

                # Check adding (u,v) and (a,b) doesn't close triangles
                if (len(set(G.neighbors(u_node)) & set(G.neighbors(v_node))) > 0 or
                        len(set(G.neighbors(a_node)) & set(G.neighbors(b_node))) > 0):
                    continue

                candidates.append((u_node, v_node, a_node, b_node))

        else:  # increase path length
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

    def _greedy_fallback(self, G: nx.Graph, direction: str) -> "SwapProposal | None":
        from ..stages.stage3_path import _try_decrease_path_length, _try_increase_path_length
        G_copy = G.copy()
        if direction == "decrease":
            success = _try_decrease_path_length(G_copy)
        else:
            success = _try_increase_path_length(G_copy)

        if not success:
            return None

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

            # Ensure feature dim matches
            nf = tensors["node_feat"]
            target_dim = 6 + self.k_spectral
            if nf.shape[1] < target_dim:
                pad = np.zeros((nf.shape[0], target_dim - nf.shape[1]), dtype=np.float32)
                nf = np.concatenate([nf, pad], axis=1)
            else:
                nf = nf[:, :target_dim]

            x = torch.tensor(nf, dtype=torch.float32, device=self.device)
            ei = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)
            h = self.encoder(x, ei)

            def score(swap):
                iu = node_idx[swap[0]]
                iv = node_idx[swap[1]]
                ia = node_idx[swap[2]]
                ib = node_idx[swap[3]]
                return self.scorer(
                    h[iu].unsqueeze(0), h[iv].unsqueeze(0),
                    h[ia].unsqueeze(0), h[ib].unsqueeze(0),
                )

            pos_score = score(pos)
            loss = self.loss_fn(pos_score, torch.ones(1, device=self.device))
            for neg in negs:
                loss = loss + self.loss_fn(score(neg), torch.zeros(1, device=self.device))

            total_loss += loss.item()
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
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "scorer": self.scorer.state_dict(),
                "hidden_dim": self.hidden_dim,
                "n_layers": self.n_layers,
                "k_spectral": self.k_spectral,
            },
            path,
        )

    def load(self, path: str) -> None:
        if not HAS_TORCH:
            return
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.scorer.load_state_dict(ckpt["scorer"])
