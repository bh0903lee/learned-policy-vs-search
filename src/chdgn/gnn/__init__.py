from .base import SwapAgent, SwapProposal
from .stage2_agent import Stage2ClusteringAgent
from .stage3_agent import Stage3PathLengthAgent
from .stage4_agent import Stage4ModularityAgent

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
