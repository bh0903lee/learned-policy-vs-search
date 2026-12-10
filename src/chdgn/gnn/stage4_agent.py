"""
Stage 4 GNN Agent: Modularity

Architecture: 2-layer GCN with community embeddings appended as node features

Candidate swaps:
  - To INCREASE modularity: replace inter-community edges with intra-community edges
  - To DECREASE modularity: reverse

Community membership is encoded as a one-hot or index feature added to node features,
giving the model awareness of mesoscale structure.

Falls back to greedy _try_increase_modularity when torch is unavailable.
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

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("torch not available — Stage4ModularityAgent using greedy fallback.")


def _detect_communities(G: nx.Graph) -> dict[int, int]:
    """Detect communities, return node -> community_id dict."""
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(G))
        node_to_comm = {}
        for cid, comm in enumerate(communities):
            for node in comm:
                node_to_comm[node] = cid
        return node_to_comm
    except Exception:
        return {n: 0 for n in G.nodes()}


def _community_node_features(
    G: nx.Graph,
    nodes: list,
    partition: dict,
    max_comm_id: int,
) -> np.ndarray:
    """
    Build community-aware node feature matrix.

    Appends a normalized community ID feature to the base 6 features,
    giving (N, 7) total.
    """
    from .graph_features import node_features
    base = node_features(G, include_spectral=False)  # (N, 6)
    comm_feat = np.array(
        [partition.get(n, 0) / max(max_comm_id, 1) for n in nodes],
        dtype=np.float32,
    ).reshape(-1, 1)
    return np.concatenate([base, comm_feat], axis=1)  # (N, 7)


if HAS_TORCH:
    class GCNLayer(nn.Module):
        """GCN layer: mean neighbor aggregation + linear."""

        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)
            self.act = nn.ReLU()

        def forward(self, x, edge_index, N):
            if edge_index.shape[1] == 0:
                agg = x
            else:
                src, dst = edge_index[0], edge_index[1]
                agg = torch.zeros_like(x)
                agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, x.shape[1]), x[src])
                deg = torch.zeros(N, dtype=x.dtype, device=x.device)
                deg.scatter_add_(0, dst, torch.ones(dst.shape[0], dtype=x.dtype, device=x.device))
                deg = deg.clamp(min=1.0).unsqueeze(1)
                agg = agg / deg
                agg = (agg + x) / 2.0
            return self.act(self.linear(agg))

    class CommunityGCNEncoder(nn.Module):
        """GCN encoder for community-aware node features (7 input dims)."""

        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2):
            super().__init__()
            layers = []
            dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
            for i in range(n_layers):
                layers.append(GCNLayer(dims[i], dims[i + 1]))
            self.layers = nn.ModuleList(layers)

        def forward(self, x, edge_index):
            N = x.shape[0]
            for layer in self.layers:
                x = layer(x, edge_index, N)
            return x

    class ModularityScoreMLP(nn.Module):
        def __init__(self, embed_dim: int):
            super().__init__()
            in_dim = embed_dim * 4
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.ReLU(),
                nn.Linear(in_dim // 2, 1),
            )

        def forward(self, h_u, h_v, h_a, h_b):
            x = torch.cat([h_u, h_v, h_a, h_b], dim=-1)
            return self.mlp(x).squeeze(-1)


class Stage4ModularityAgent(SwapAgent):
    """
    GNN-based modularity swap agent.

    Community membership is encoded as an additional node feature so the GCN
    can learn community-aware swap policies.

    Parameters
    ----------
    hidden_dim : hidden dimension
    n_layers   : number of GCN layers
    device     : torch device
    """

    # Input dim: 6 base features + 1 community ID = 7
    IN_DIM = 7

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
            self.encoder = CommunityGCNEncoder(
                in_dim=self.IN_DIM,
                hidden_dim=hidden_dim,
                out_dim=hidden_dim,
                n_layers=n_layers,
            ).to(device)
            self.scorer = ModularityScoreMLP(embed_dim=hidden_dim).to(device)
            self.optimizer = torch.optim.Adam(
                list(self.encoder.parameters()) + list(self.scorer.parameters()),
                lr=1e-3,
            )
            self.loss_fn = nn.BCEWithLogitsLoss()
            logger.info(
                f"Stage4ModularityAgent initialized with torch "
                f"(hidden={hidden_dim}, layers={n_layers}, device={device})"
            )
        else:
            self.encoder = None
            self.scorer = None
            logger.info("Stage4ModularityAgent: torch unavailable, using greedy fallback.")

    # ── Core inference ────────────────────────────────────────────────────────

    def propose_swap(
        self,
        G: nx.Graph,
        spec: "ConstraintSpec",
        direction: str = "increase",
        n_candidates: int = 20,
        **kwargs,
    ) -> "SwapProposal | None":
        if not HAS_TORCH or self.encoder is None:
            return self._greedy_fallback(G, direction)

        return self._gnn_propose(G, direction, n_candidates)

    def _gnn_propose(
        self,
        G: nx.Graph,
        direction: str,
        n_candidates: int,
    ) -> "SwapProposal | None":
        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}

        partition = _detect_communities(G)
        max_comm_id = max(partition.values()) if partition else 0

        # Build community-aware features
        node_feat = _community_node_features(G, nodes, partition, max_comm_id)
        x = torch.tensor(node_feat, dtype=torch.float32, device=self.device)

        # Edge index
        tensors = graph_to_tensors(G)
        edge_index = torch.tensor(tensors["edge_index"], dtype=torch.long, device=self.device)

        with torch.no_grad():
            h = self.encoder(x, edge_index)

        nt_edges = edge_candidates(G, "modularity", spec=None)
        if len(nt_edges) < 2:
            return self._greedy_fallback(G, direction)

        candidates = self._sample_candidates(
            G, nodes, node_idx, nt_edges, partition, n_candidates, direction
        )
        if not candidates:
            return self._greedy_fallback(G, direction)

        best_swap, best_score = None, -float("inf")
        for (u, v, a, b) in candidates:
            iu, iv, ia, ib = node_idx[u], node_idx[v], node_idx[a], node_idx[b]
            score = self.scorer(
                h[iu].unsqueeze(0), h[iv].unsqueeze(0),
                h[ia].unsqueeze(0), h[ib].unsqueeze(0),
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
        partition: dict,
        n: int,
        direction: str,
    ) -> list[tuple]:
        rng = random.Random()
        candidates = []

        # For modularity increase: swap inter-community edges for intra-community edges
        # nt_edges here are already filtered to inter-community by edge_candidates()
        # We need additional intra-community non-triangle edges for the second slot

        all_nt_edges_list = []
        for u, v in G.edges():
            common = set(G.neighbors(u)) & set(G.neighbors(v))
            if len(common) == 0:
                all_nt_edges_list.append((u, v))

        intra_nt = [
            (u, v) for u, v in all_nt_edges_list
            if partition.get(u, -1) == partition.get(v, -2)
        ]
        inter_nt = [
            (u, v) for u, v in all_nt_edges_list
            if partition.get(u, -1) != partition.get(v, -2)
        ]

        if direction == "increase":
            if len(inter_nt) < 2:
                return []
            # Swap two inter-community edges → two intra-community edges
            for _ in range(n * 10):
                if len(candidates) >= n:
                    break
                if len(inter_nt) < 2:
                    break
                u, v = rng.choice(inter_nt)
                comm_u = partition.get(u, -1)
                comm_v = partition.get(v, -2)

                # Find another inter-community edge (a, b) such that
                # a ∈ comm_v, b ∈ comm_u  →  swap creates (u,b) intra C_u, (v,a) intra C_v
                for _ in range(30):
                    a, b = rng.choice(inter_nt)
                    if a == u or a == v or b == u or b == v:
                        continue
                    if partition.get(a, -1) == comm_v and partition.get(b, -2) == comm_u:
                        if (not G.has_edge(u, b) and not G.has_edge(v, a)
                                and len(set(G.neighbors(u)) & set(G.neighbors(b))) == 0
                                and len(set(G.neighbors(v)) & set(G.neighbors(a))) == 0):
                            candidates.append((u, v, a, b))
                            break
                    elif partition.get(a, -1) == comm_u and partition.get(b, -2) == comm_v:
                        if (not G.has_edge(u, a) and not G.has_edge(v, b)
                                and len(set(G.neighbors(u)) & set(G.neighbors(a))) == 0
                                and len(set(G.neighbors(v)) & set(G.neighbors(b))) == 0):
                            candidates.append((u, v, a, b))
                            break

        else:  # decrease modularity
            if not intra_nt or not inter_nt:
                return []
            for _ in range(n * 5):
                if len(candidates) >= n:
                    break
                u, v = rng.choice(intra_nt)  # intra-community edge to remove
                a, b = rng.choice(inter_nt)
                if a == u or a == v or b == u or b == v:
                    continue
                if not G.has_edge(u, a) and not G.has_edge(v, b):
                    candidates.append((u, v, a, b))

        return candidates

    def _greedy_fallback(self, G: nx.Graph, direction: str) -> "SwapProposal | None":
        from ..stages.stage4_community import _try_increase_modularity, _try_decrease_modularity, _detect_communities as _dc
        partition = _dc(G)
        G_copy = G.copy()
        if direction == "increase":
            success = _try_increase_modularity(G_copy, partition)
        else:
            success = _try_decrease_modularity(G_copy, partition)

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
            G = item["graph"]
            node_idx = item["node_idx"]
            nodes = item["nodes"]
            pos = item["positive"]
            negs = item["negatives"]

            partition = _detect_communities(G)
            max_comm_id = max(partition.values()) if partition else 0
            node_feat = _community_node_features(G, nodes, partition, max_comm_id)
            x = torch.tensor(node_feat, dtype=torch.float32, device=self.device)

            tensors = item["tensors"]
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
            },
            path,
        )

    def load(self, path: str) -> None:
        if not HAS_TORCH:
            return
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.scorer.load_state_dict(ckpt["scorer"])
