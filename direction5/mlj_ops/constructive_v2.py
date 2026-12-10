"""A3 constructive control v2: connected-parent filter (pre-registered, outcome-independent; user-approved 2026-11-10).

stage1/constructive.py raises on a disconnected parent G0 ('requires a connected parent G0'); 20/400 eval G0s are
disconnected, so 13/20 seeds failed. Decided rule: EXCLUDE disconnected parent G0s from the constructive control and
record the excluded (seed, target_id) list and count. This wrapper reuses stage1.constructive's population builder and
validator UNCHANGED; only the parent filter is added before make_population, and the evaluation loop is the same as
constructive.evaluate_population except that the deviation is put into every config (hence into every fingerprint):
  parent_filter='connected_only_v2', excluded_parents=[[seed, target_id], ...], n_excluded, wrapper, wrapper_sha256.
The same fields are also added to the population JSON body before its population_id is recomputed.

It lives outside direction5/*.py, direction5/mlj/*.py and direction5/mlj/stage1/*.py on purpose, so neither CODE_VERSION
nor the Stage-1 source digest (bound into the fingerprints of the finished bundles) changes. New tag/prefix only
(r_mlj_s1_constr2); the old constructive outputs are untouched.

Usage (cwd = direction5): $PY mlj_ops/constructive_v2.py --seed S --n-targets 20 --lengths 20 40 60 --eval-T 60 --K 6
    --bank-dir results/g0bank_r_mlj --value-checkpoint ... --bc-checkpoint ... --out-prefix results/mlj_s1_r_mlj_s1_constr2_seedS
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402
from mlj import protocol as P  # noqa: E402

P.set_oracle("dense")
from mlj.stage1 import constructive as CS  # noqa: E402

WRAPPER = "mlj_ops/constructive_v2.py"
WRAPPER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
METHODS = ("random", "greedy", "value_fiedler", "bc")


def filter_connected(entries):
    keep, excluded = [], []
    for e in entries:
        P.validate_entry(e)
        if nx.is_connected(P.graph_from_record(e["graph"])):
            keep.append(e)
        else:
            excluded.append([int(e["seed"]), int(e["target_id"])])
    return keep, excluded


def make_population_v2(entries, lengths, seed):
    keep, excluded = filter_connected(entries)
    if not keep:
        raise ValueError(f"seed {seed}: no connected parent G0")
    pop = CS.make_population(keep, lengths, seed)            # unchanged stage1 builder
    deviation = {"parent_filter": "connected_only_v2", "excluded_parents": excluded, "n_excluded": len(excluded),
                 "wrapper": WRAPPER, "wrapper_sha256": WRAPPER_SHA256}
    body = {k: v for k, v in pop.items() if k != "population_id"}
    body.update(deviation)
    body["population_id"] = P.sha256_json({k: v for k, v in body.items() if k != "population_id"})
    CS.validate_population(body)                             # unchanged stage1 validator (digest over the full body)
    return body, deviation


def evaluate_population_v2(population, deviation, prefix, eval_T=60, K=6, value_checkpoint=None, bc_checkpoint=None,
                           methods=METHODS):
    """Same as constructive.evaluate_population, with the deviation fields in every config."""
    from mlj.stage1 import runner
    from mlj.stage1.common import write_artifacts, preflight
    CS.validate_population(population)
    prefix = Path(prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    config = {"seed": population["seed"], "population_id": population["population_id"], **deviation}
    population_done = preflight(str(prefix) + "_population", "mlj_s1_constructive_population", config)
    if any(m not in METHODS for m in methods): raise ValueError("Unsupported control arm")
    if "value_fiedler" in methods and not value_checkpoint or "bc" in methods and not bc_checkpoint:
        raise ValueError("Requested learned arms require preserved checkpoints")
    population_path = Path(str(prefix) + "_population.json")
    if not population_done: P.atomic_write_text(population_path, json.dumps(population, indent=2))
    registry = pd.DataFrame([dict(seed=population["seed"], target_id=r["entry"]["target_id"], L=r["L"],
                                  parent_digest=r["parent"]["entry_digest"], derived_digest=r["entry"]["entry_digest"])
                             for r in population["records"]])
    write_artifacts(str(prefix) + "_population", "mlj_s1_constructive_population", config,
                    {"registry": registry}, extra_files=[population_path],
                    metadata={"population_id": population["population_id"], **deviation})
    bundles = []
    for L in sorted({r["L"] for r in population["records"]}):
        entries = [r["entry"] for r in population["records"] if r["L"] == L]
        for method in methods:
            ck = value_checkpoint if method == "value_fiedler" else bc_checkpoint if method == "bc" else None
            arm_prefix = f"{prefix}_L{L}_{method}"
            arm_config = {**config, "method": method, "eval_T": eval_T, "K": K, "L": L,
                          "model_id": P.file_sha256(ck) if ck else ""}
            done = preflight(arm_prefix, "mlj_s1_constructive_eval", arm_config)
            if done:
                bundles.append(done); continue
            tables, meta = runner.evaluate(entries, method, eval_T, K=K, checkpoint=ck, seed=population["seed"])
            for df in tables.values():
                df["L"] = L; df["population_id"] = population["population_id"]
                df["proof_within_eval_T"] = int(L <= eval_T)
            bundles.append(write_artifacts(arm_prefix, "mlj_s1_constructive_eval", arm_config, tables,
                                           extra_files=[population_path], checkpoints=[ck] if ck else [],
                                           metadata={"population_id": population["population_id"],
                                                     "bank": P.bank_digests(entries), "L": L,
                                                     "scope": population["scope"], **deviation}))
    return bundles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--lengths", type=int, nargs="+", default=[20, 40, 60]); ap.add_argument("--eval-T", type=int, default=60)
    ap.add_argument("--K", type=int, default=6); ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--value-checkpoint"); ap.add_argument("--bc-checkpoint")
    ap.add_argument("--population-only", action="store_true")
    a = ap.parse_args()
    if "r_mlj_s1_constr2" not in a.out_prefix and "r_mlj_s1_smoke" not in a.out_prefix:
        ap.error("v2 outputs must use the r_mlj_s1_constr2 (or smoke) prefix")
    entries = P.load_bank(a.seed, "eval", a.n_targets, a.bank_dir, build_if_missing=False)
    pop, dev = make_population_v2(entries, a.lengths, a.seed)
    print(f"[constructive_v2] seed {a.seed}: {len(entries) - dev['n_excluded']} connected parents, "
          f"excluded {dev['n_excluded']}: {dev['excluded_parents']}", flush=True)
    evaluate_population_v2(pop, dev, a.out_prefix, a.eval_T, a.K, a.value_checkpoint, a.bc_checkpoint,
                           methods=() if a.population_only else METHODS)


if __name__ == "__main__":
    main()
