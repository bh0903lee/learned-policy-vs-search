"""
Experiment 14: Positive Assortativity with BA/Scale-Free Initialization

Stage 6 can achieve negative assortativity (r ≤ 0) on any graph but fails
for positive r on WS graphs (near-uniform degree → ΔS ≈ 0).

This experiment:
  A) Characterizes the achievable r range for WS vs BA init
  B) Tests Stage 1 modification: BA init when assortativity target > 0.05
  C) Evaluates full 6-constraint generation with r=-0.2 and r=+0.1

Usage:
    python poc/exp14_positive_assortativity.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.stages.stage6_assortativity import Stage6Assortativity
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N = 200
AVG_DEGREE = 6.0
N_TRIALS = 10


# ---------------------------------------------------------------------------
# Helper: generate init graphs
# ---------------------------------------------------------------------------

def make_ws(n: int, k: int = 6, p: float = 0.253, seed: int = 0) -> nx.Graph:
    return nx.watts_strogatz_graph(n, k, p, seed=seed)


def make_ba(n: int, m: int = 3, seed: int = 0) -> nx.Graph:
    """BA graph with m=3 gives avg_degree ≈ 6."""
    return nx.barabasi_albert_graph(n, m, seed=seed)


def make_powerlaw_cluster(n: int, m: int = 3, p_tri: float = 0.4, seed: int = 0) -> nx.Graph:
    """Holme-Kim powerlaw_cluster_graph: scale-free + tunable clustering."""
    return nx.powerlaw_cluster_graph(n, m, p_tri, seed=seed)


# ---------------------------------------------------------------------------
# Part A: characterize achievable r range per init type
# ---------------------------------------------------------------------------

def characterize_assortativity_range(init_type: str, r_targets: list[float]) -> list[dict]:
    rows = []
    for r_target in r_targets:
        n_sat = 0
        final_rs = []
        for trial in range(N_TRIALS):
            if init_type == "WS":
                G = make_ws(N, seed=trial)
            elif init_type == "BA":
                G = make_ba(N, seed=trial)
            else:
                G = make_powerlaw_cluster(N, seed=trial)

            spec = ConstraintSpec(
                n_nodes=N, avg_degree=AVG_DEGREE,
                clustering=None, assortativity=r_target,
            )
            stage6 = Stage6Assortativity(spec, max_iterations=20_000, verbose=False)
            t0 = time.time()
            G = stage6.run(G)
            elapsed = time.time() - t0

            r_final = nx.degree_assortativity_coefficient(G)
            final_rs.append(r_final)
            satisfied = abs(r_final - r_target) <= 0.05
            if satisfied:
                n_sat += 1

        rows.append({
            "init_type": init_type, "r_target": r_target,
            "r_mean": float(np.mean(final_rs)),
            "r_std":  float(np.std(final_rs)),
            "satisfaction": n_sat / N_TRIALS,
        })
        logger.info(
            f"  {init_type:20s} r_target={r_target:+.2f}: "
            f"r_achieved={np.mean(final_rs):+.3f}±{np.std(final_rs):.3f}  "
            f"sat={n_sat}/{N_TRIALS}"
        )
    return rows


# ---------------------------------------------------------------------------
# Part B: Stage 1 BA-init modification verification
#   When assortativity > 0.05, Stage 1 should use BA/powerlaw init
# ---------------------------------------------------------------------------

def test_ba_init_full_pipeline(r_target: float, n_trials: int = 5) -> list[dict]:
    """
    Full CHDGN pipeline with assortativity target.
    Stage 1 must recognize r_target > 0 and use BA init.
    """
    spec = ConstraintSpec(
        n_nodes=N, avg_degree=AVG_DEGREE,
        clustering=0.25, avg_path_length=3.7, modularity=0.55,
        assortativity=r_target,
        tolerances={"clustering": 0.05, "avg_path_length": 0.3, "modularity": 0.05, "assortativity": 0.05},
    )
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = compute_metrics(G, ["clustering", "avg_path_length", "modularity", "assortativity"])
            rows.append({
                "r_target": r_target, "trial": trial, "elapsed": elapsed,
                "r_final": m.get("assortativity"), **m,
                "satisfied_r": abs(m.get("assortativity", 99) - r_target) <= 0.05,
            })
            logger.info(
                f"  Trial {trial}: r={m.get('assortativity', 'N/A'):.3f} "
                f"(target {r_target:+.2f}), C={m.get('clustering', 0):.3f}, "
                f"APL={m.get('avg_path_length', 0):.3f}, Q={m.get('modularity', 0):.3f}"
            )
        except Exception as e:
            elapsed = time.time() - t0
            rows.append({"r_target": r_target, "trial": trial, "elapsed": elapsed, "error": str(e)})
            logger.warning(f"  Trial {trial} failed: {e}")
    return rows


# ---------------------------------------------------------------------------
# Part C: Stage 1 patch — add BA init when assortativity > 0
# ---------------------------------------------------------------------------

def patch_stage1_for_ba_init():
    """
    Monkey-patch Stage1DegreeSequence.run() to use BA when r_target > 0.05.
    This is a temporary fix until Stage 1 is updated in the main codebase.
    """
    import networkx as _nx
    from chdgn.stages.stage1_degree import Stage1DegreeSequence

    original_run = Stage1DegreeSequence.run

    def patched_run(self):
        # Use BA init when positive assortativity target set
        if (self.spec.assortativity is not None
                and self.spec.assortativity > 0.05
                and self.spec.degree_gamma is None):
            n = self.spec.n_nodes
            avg_deg = 2 * self.spec.n_edges / n
            m_ba = max(2, round(avg_deg / 2))
            logger.info(
                f"Stage 1 [patched]: BA graph (N={n}, m={m_ba}) "
                f"for positive r_target={self.spec.assortativity:.2f}"
            )
            G = _nx.barabasi_albert_graph(n, m_ba)
            G = _nx.convert_node_labels_to_integers(G)
            return G
        return original_run(self)

    Stage1DegreeSequence.run = patched_run
    logger.info("Stage 1 patched: BA init for positive assortativity")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 65)
    logger.info("Experiment 14: Positive Assortativity — BA vs WS Init")
    logger.info("=" * 65)

    r_targets = [-0.30, -0.20, -0.10, 0.00, +0.10, +0.20, +0.30]
    all_rows_a = []

    # Part A: characterize per init type
    logger.info("\n[Part A] Achievable r range per initialization type")
    logger.info(f"  N={N}, {N_TRIALS} trials per (init, r_target) pair\n")

    for init_type in ["WS", "BA", "Powerlaw-Cluster"]:
        logger.info(f"--- {init_type} ---")
        rows = characterize_assortativity_range(init_type, r_targets)
        all_rows_a.extend(rows)

    df_a = pd.DataFrame(all_rows_a)
    out_a = RESULTS_DIR / "exp14_assortativity_range.csv"
    df_a.to_csv(out_a, index=False)
    logger.info(f"\nPart A results saved to {out_a}")

    # Part B: WS vs BA init — r_target achievability summary
    logger.info("\n[Part B] Satisfaction by init type and r_target")
    pivot = df_a.pivot_table(index="init_type", columns="r_target",
                              values="satisfaction", aggfunc="mean")
    logger.info("\n" + str((pivot * 100).round(0).to_string()))

    # Part C: Full pipeline with BA-patched Stage 1 for positive r
    logger.info("\n[Part C] Full 6-stage pipeline with patched BA init (r_target=+0.1, +0.2)")
    patch_stage1_for_ba_init()

    all_rows_c = []
    for r_t in [+0.10, +0.20]:
        logger.info(f"\n  Full pipeline: r_target={r_t:+.2f}")
        rows = test_ba_init_full_pipeline(r_t, n_trials=5)
        all_rows_c.extend(rows)

    df_c = pd.DataFrame(all_rows_c)
    out_c = RESULTS_DIR / "exp14_full_pipeline_ba.csv"
    df_c.to_csv(out_c, index=False)
    logger.info(f"\nPart C results saved to {out_c}")

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY — Part A: Satisfaction rate (%)")
    logger.info("=" * 65)
    logger.info(str((pivot * 100).round(0).to_string()))

    logger.info("\nSUMMARY — Part C: Full pipeline r satisfaction (BA init)")
    if not df_c.empty and "satisfied_r" in df_c.columns:
        for r_t in [+0.10, +0.20]:
            sub = df_c[df_c["r_target"] == r_t]
            if len(sub):
                sat = sub["satisfied_r"].mean() * 100
                r_mean = sub["r_final"].mean() if "r_final" in sub.columns else float("nan")
                logger.info(f"  r_target={r_t:+.2f}: sat={sat:.0f}%, r_achieved={r_mean:.3f}")


if __name__ == "__main__":
    main()
