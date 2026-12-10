"""H3 quality-gated training cost recovery in oracle calls and process CPU seconds."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import protocol as P
from mlj.stage1 import analysis


def quality_status(ci_low_pp: float, ci_high_pp: float, margin_pp: float = 5.0) -> str:
    if not all(map(math.isfinite, (ci_low_pp, ci_high_pp))) or ci_low_pp > ci_high_pp:
        raise ValueError("invalid quality CI")
    if ci_low_pp >= -margin_pp:
        return "qualified"
    if ci_high_pp < -margin_pp:
        return "inadequate"
    return "uncertain"


def cost_curve(train: float, infer: float, search: float, target_counts) -> dict:
    if not all(math.isfinite(x) and x >= 0 for x in (train, infer, search)):
        raise ValueError("costs must be finite and nonnegative")
    counts = list(target_counts)
    if not counts or any(not isinstance(m, int) or m < 1 for m in counts):
        raise ValueError("target counts must be positive integers")
    crossing = math.floor(train / (search - infer)) + 1 if search > infer else None
    return {"break_even_targets": crossing, "break_even_definition": "first M with learner strictly cheaper",
            "rows": [{"M": m, "learner_total": train + m * infer, "search_total": m * search,
                      "learner_minus_search": train + m * (infer - search)} for m in counts]}


def summarize_cost(status: str, train: float, infer: float, search: float, target_counts) -> dict:
    if status not in ("qualified", "inadequate", "uncertain"):
        raise ValueError("unknown quality status")
    if status != "qualified":
        return {"quality_status": status, "break_even_targets": None, "rows": [],
                "reason": "quality margin not established"}
    return {"quality_status": status, **cost_curve(train, infer, search, target_counts)}


def _phase_cost(timings, phase: str, metric: str) -> float:
    vals = []
    for df in timings:
        rows = df[df.phase == phase]
        if len(rows) != 1 or f"{metric}_method_total" not in df:
            raise ValueError(f"missing or duplicate {phase} {metric} timing row")
        row = rows.iloc[0]
        if str(row.get("ORACLE_ID")) != str(P.oracle_id()) or str(row.get("CODE_VERSION")) != str(P.code_version()):
            raise ValueError("timing provenance mismatch")
        x = float(row[f"{metric}_method_total"])
        if not math.isfinite(x) or x < 0:
            raise ValueError("invalid timing cost")
        vals.append(x)
    return float(np.mean(vals))


def training_cost(timings, metric):
    """All-in learner cost requires recorded preparation, never an invented zero."""
    return _phase_cost(timings,"train_original",metric)+_phase_cost(timings,"warm_train",metric)

def evaluate(registry_path: Path, target_counts, *, n_boot=10000, rng_seed=20261110) -> dict:
    registry, matrices, timings = analysis.load_registry(registry_path)
    h3 = next(x for x in analysis.analyze(matrices, n_boot=n_boot, rng_seed=rng_seed) if x["family"] == "H3")
    status = quality_status(h3["ci_low_pp"], h3["ci_high_pp"])
    result = {"quality": h3, "quality_status": status, "metrics": {},
              "cost_basis": "original train plus training bank preparation plus evaluation per target; shared evaluation bank build excluded",
              "observed_eval_T": registry["_observed_eval_T"]}
    for metric in ("oracle_calls", "cpu_s"):
        learner = timings["value_fiedler_k6"]
        search = timings["w_greedy_k6"]
        train = training_cost(learner, metric)
        n = registry["expected_targets"]
        infer = _phase_cost(learner, "eval", metric) / n
        search_cost = _phase_cost(search, "eval", metric) / n
        result["metrics"][metric] = {"C_train": train, "C_infer": infer, "C_search": search_cost,
                                      **summarize_cost(status, train, infer, search_cost, target_counts)}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", required=True, type=Path)
    ap.add_argument("--output-prefix", required=True, type=Path)
    ap.add_argument("--M", type=int, nargs="+", required=True, dest="target_counts")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261110)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    result = evaluate(a.registry, a.target_counts, n_boot=a.bootstrap, rng_seed=a.bootstrap_seed)
    if a.smoke:
        registry = json.loads(a.registry.read_text())
        if (any(not 9000 <= s <= 9999 for s in registry["expected_seeds"])
                or registry["expected_targets"] > 3
                or any(t > 10 for t in result["observed_eval_T"].values())
                or not a.output_prefix.name.startswith("r_mlj_s1_smoke")):
            raise ValueError("cost smoke requires dev seeds 9000..9999, <=3 targets, T<=10, smoke prefix")
    from mlj.stage1 import common as C
    costs = [{"metric": metric, **{k: v for k, v in x.items() if k != "rows"}, **row}
             for metric, x in result["metrics"].items() for row in (x["rows"] or [{}])]
    C.write_artifacts(a.output_prefix, "mlj_s1_cost_recovery",
                      {"M": a.target_counts, "bootstrap": a.bootstrap, "bootstrap_seed": a.bootstrap_seed},
                      {"quality": pd.DataFrame([result["quality"]]), "costs": pd.DataFrame(costs)},
                      extra_files=[a.registry, *analysis.registry_bundle_paths(a.registry, json.loads(a.registry.read_text()))],
                      metadata={"quality_status": result["quality_status"]})
    return result


if __name__ == "__main__":
    main()
