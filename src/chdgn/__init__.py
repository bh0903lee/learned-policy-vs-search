"""
CHDGN: Constraint-Hierarchy Decomposed Generative Network

Generates complex networks satisfying multiple simultaneous structural
constraints via hierarchical decomposition with constraint inheritance.
"""

from .generator import CHDGN, ConstraintSpec
from .metrics import compute_metrics, constraint_violation

__version__ = "0.1.0"
__all__ = ["CHDGN", "ConstraintSpec", "compute_metrics", "constraint_violation"]
