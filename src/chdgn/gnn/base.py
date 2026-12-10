"""
Base classes for GNN-based swap agents.

All GNN agents replace the greedy swap functions in each CHDGN stage
with learned policies that can generalize across graph instances.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import namedtuple
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

# Represents a double-edge swap:
#   Remove edges (u, v) and (a, b)
#   Add edges    (u, a) and (v, b)
SwapProposal = namedtuple("SwapProposal", ["u", "v", "a", "b"])


class SwapAgent(ABC):
    """
    Abstract GNN agent that, given a graph G and constraint spec,
    proposes the best edge swap to move toward the target constraint.

    Input:
        G: current graph (networkx)
        spec: ConstraintSpec
        constraint_name: which constraint to optimize
    Output:
        SwapProposal(u, v, a, b) — remove edges (u,v) and (a,b),
                                    add edges (u,a) and (v,b)
        or None if no valid swap found
    """

    @abstractmethod
    def propose_swap(self, G: nx.Graph, spec: "ConstraintSpec", **kwargs) -> "SwapProposal | None":
        """
        Propose the best edge swap to improve the target constraint.

        Parameters
        ----------
        G : current graph
        spec : constraint specification
        **kwargs : additional stage-specific arguments

        Returns
        -------
        SwapProposal or None if no valid swap found
        """
        ...

    @abstractmethod
    def train_step(self, batch) -> dict:
        """
        Perform one training step on a batch of (graph, swap) examples.

        Parameters
        ----------
        batch : list of (graph_tensors, positive_swap, negative_swaps) tuples

        Returns
        -------
        dict with loss values, e.g. {'loss': 0.42, 'accuracy': 0.75}
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model weights and config to path."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model weights and config from path."""
        ...
