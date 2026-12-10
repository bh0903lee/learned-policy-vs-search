"""direction5/mlj — Stage-0 common harness and diagnostics for the MLJ follow-up experiments.

Plan: direction5/journal_MLJ/실험계획_v2_1109.md §3 (S0-1..S0-5). See README.md in this folder.
Nothing in this package modifies existing modules; legacy code is imported and, where a stored warm start
must be injected into a legacy trainer, base.SwapEnv is swapped only inside a context manager.
"""
