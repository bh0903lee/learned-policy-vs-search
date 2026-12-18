from __future__ import annotations

from abc import ABC, abstractmethod
from collections import namedtuple
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

SwapProposal = namedtuple("SwapProposal", ["u", "v", "a", "b"])


class SwapAgent(ABC):

    @abstractmethod
    def propose_swap(self, G: nx.Graph, spec: "ConstraintSpec", **kwargs) -> "SwapProposal | None":
        ...

    @abstractmethod
    def train_step(self, batch) -> dict:
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        ...
