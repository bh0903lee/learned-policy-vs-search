"""
CHDGN Phase 2 — GNN Swap Agents

This package provides learned GNN policies that replace the greedy swap
functions in CHDGN stages 2–4. Each agent:
  - Encodes the graph via a lightweight GNN (no torch_geometric dependency)
  - Scores candidate degree-preserving swaps
  - Proposes the highest-scoring swap at inference time
  - Falls back to the greedy algorithm when torch is unavailable

Exports
-------
SwapAgent           : abstract base class
Stage2GNNAgent      : alias for Stage2ClusteringAgent  (clustering)
Stage3GNNAgent      : alias for Stage3PathLengthAgent  (avg path length)
Stage4GNNAgent      : alias for Stage4ModularityAgent  (modularity)
"""

from .base import SwapAgent, SwapProposal
from .stage2_agent import Stage2ClusteringAgent
from .stage3_agent import Stage3PathLengthAgent
from .stage4_agent import Stage4ModularityAgent

# Canonical aliases expected by the smoke test and external callers
Stage2GNNAgent = Stage2ClusteringAgent
Stage3GNNAgent = Stage3PathLengthAgent
Stage4GNNAgent = Stage4ModularityAgent

__all__ = [
    "SwapAgent",
    "SwapProposal",
    "Stage2ClusteringAgent",
    "Stage3PathLengthAgent",
    "Stage4ModularityAgent",
    "Stage2GNNAgent",
    "Stage3GNNAgent",
    "Stage4GNNAgent",
]
