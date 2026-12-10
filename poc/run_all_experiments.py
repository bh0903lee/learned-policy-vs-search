"""
CHDGN POC — Run All Experiments

GPU: H100 NVL (torch device 0,1 = nvidia-smi device 2,3)
     이 스크립트는 Phase 0 (순수 알고리즘, CPU 기반) 실험을 수행.
     GPU 사용은 Phase 2 GNN 에이전트 학습 시 활용.
"""

import sys
import os
import time
import logging
from pathlib import Path

# H100을 사용: nvidia-smi PCI bus index 2,3
# CUDA_DEVICE_ORDER=PCI_BUS_ID must be set before importing torch
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"  # H100 NVL (nvidia-smi index 2,3)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

import torch
if torch.cuda.is_available():
    print(f"GPU available: {torch.cuda.device_count()} device(s)")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
else:
    print("No GPU available — running on CPU only (expected for Phase 0)")


def run_exp01():
    print("\n" + "="*70)
    print("EXP01: Single-Stage Validation")
    print("="*70)
    from exp01_single_stage import main as exp01_main
    return exp01_main(n_nodes=200, avg_degree=6.0, n_trials=5)


def run_exp02():
    print("\n" + "="*70)
    print("EXP02: Multi-Constraint (5 simultaneous)")
    print("="*70)
    from exp02_multi_constraint import main as exp02_main
    return exp02_main(n_nodes=200, avg_degree=6.0, n_trials=5)


def run_exp03():
    print("\n" + "="*70)
    print("EXP03: Scalability Test")
    print("="*70)
    from exp03_scale_test import main as exp03_main
    return exp03_main(node_sizes=[100, 200, 500, 1000], avg_degree=6.0, n_trials=3)


def run_exp04():
    print("\n" + "="*70)
    print("EXP04: Baseline Comparison")
    print("="*70)
    from exp04_baseline_compare import main as exp04_main
    return exp04_main(n_trials=5)


def run_exp05():
    print("\n" + "="*70)
    print("EXP05: Constraint Inheritance Rate")
    print("="*70)
    from exp05_constraint_inherit import main as exp05_main
    return exp05_main(n_nodes=200, avg_degree=6.0, n_trials=10)


def run_visualize():
    print("\n" + "="*70)
    print("VISUALIZE: Generating figures")
    print("="*70)
    from visualize_results import main as viz_main
    viz_main()


if __name__ == "__main__":
    # Change working directory to poc/ so relative imports work
    os.chdir(Path(__file__).parent)

    total_t0 = time.time()

    steps = [
        ("exp01", run_exp01),
        ("exp02", run_exp02),
        ("exp03", run_exp03),
        ("exp04", run_exp04),
        ("exp05", run_exp05),
        ("visualize", run_visualize),
    ]

    results = {}
    for step_name, fn in steps:
        t0 = time.time()
        try:
            results[step_name] = fn()
            elapsed = time.time() - t0
            print(f"\n[{step_name}] Completed in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n[{step_name}] FAILED after {elapsed:.1f}s: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*70}")
    print(f"All experiments completed in {total_elapsed:.1f}s")
    print(f"Results in: {Path(__file__).parent / 'results'}/")
    print("="*70)
