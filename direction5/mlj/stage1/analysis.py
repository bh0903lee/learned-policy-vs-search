"""Predeclared Stage-1 seed-paired 12-band analysis.

Registry JSON lists ``expected_seeds``, ``expected_targets``, the declared ``evaluation`` context
(eval_T / eps_profile / conn / rng, S1-06), an optional ``scope`` ('full' | 'p1') and ``arms``. Each arm maps every seed
string to an explicit complete bundle path; no glob or available-case fallback
is used. Paths may be absolute or relative to the registry file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import protocol as P

PRIMARY_CONTRASTS = (
    dict(id="H1_W_vs_value", family="H1", a="w_greedy_k6", b="value_fiedler_k6"),
    dict(id="H2_BC_tight_vs_current", family="H2", a="bc_tight", b="bc_current"),
    dict(id="H2_DAgger_tight_vs_current", family="H2", a="dagger_tight", b="dagger_current"),
    dict(id="H3_value_vs_W_quality", family="H3", a="value_fiedler_k6", b="w_greedy_k6"),
)
FAMILIES = ("H1", "H2", "H3")
DELTA_PP = 5.0
# P1 (ICLR rebuttal subset: A1(b) rollout matched comparison) adds two descriptive arms; its only contrast is H1.
P1_EXTRA_ARMS = {
    "random": ("random", None, None, None),
    "wl1_greedy_k6": ("greedy", 6, "wl1", None),
}
SCOPES = {"full": None, "p1": ("H1_W_vs_value",)}
EVAL_CONTEXT_KEYS = ("eval_T", "eps_profile", "conn", "rng")
ARM_EXPECT = {
    "w_greedy_k6": ("greedy", 6, "W", None),
    "value_fiedler_k6": ("value_fiedler", 6, None, None),
    "bc_current": ("bc", None, None, "bc-current"),
    "bc_tight": ("bc", None, None, "bc-tight"),
    "dagger_current": ("dagger", None, None, "dagger-current"),
    "dagger_tight": ("dagger", None, None, "dagger-tight"),
}


def contrast_alpha(family: str) -> float:
    if family not in FAMILIES:
        raise ValueError(f"unknown family: {family}")
    return 0.05 / len(FAMILIES) / sum(c["family"] == family for c in PRIMARY_CONTRASTS)


def classify(low_pp: float, high_pp: float, delta_pp: float = DELTA_PP) -> str:
    if not (np.isfinite(low_pp) and np.isfinite(high_pp) and low_pp <= high_pp):
        raise ValueError("invalid interval")
    if low_pp > delta_pp:
        return "A_superior"
    if high_pp < -delta_pp:
        return "B_superior"
    if low_pp >= -delta_pp and high_pp <= delta_pp:
        return "equivalent"
    return "inconclusive"


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, n_boot: int = 10000,
                     rng_seed: int = 20261110, alpha: float = 0.05) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 2 or a.shape[1] != 12:
        raise ValueError("paired matrices must have matching (>=2 seeds, 12 bands) shape")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not 0 < alpha < 1 or n_boot < 1:
        raise ValueError("non-finite rates or invalid bootstrap settings")
    seed_diff = (a - b).mean(axis=1)
    rng = np.random.default_rng(rng_seed)
    draws = seed_diff[rng.integers(0, len(seed_diff), size=(n_boot, len(seed_diff)))].mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return dict(estimate_pp=float(seed_diff.mean()), ci_low_pp=float(lo), ci_high_pp=float(hi),
                n_seeds=len(seed_diff), n_bands=12, n_boot=n_boot, alpha=alpha,
                zero_difference_seeds=int(np.count_nonzero(seed_diff == 0)))


def seed_band_matrix(rows, expected_seeds, expected_bands) -> np.ndarray:
    """Reject a missing, repeated, or unexpected seed-band cell."""
    seeds, bands = list(expected_seeds), list(expected_bands)
    if len(set(seeds)) != len(seeds) or len(set(bands)) != 12 or len(bands) != 12:
        raise ValueError("expected grid must contain unique seeds and exactly 12 bands")
    table = {}
    for seed, band, rate in rows:
        key = (int(seed), band)
        if key in table or key[0] not in seeds or key[1] not in bands:
            raise ValueError(f"duplicate or unexpected cell: {key}")
        x = float(rate)
        if not np.isfinite(x) or not 0 <= x <= 100:
            raise ValueError(f"invalid sat_rate: {key}")
        table[key] = x
    expected = {(int(s), b) for s in seeds for b in bands}
    if set(table) != expected:
        raise ValueError(f"incomplete seed-band grid: missing {sorted(expected-set(table))[:5]}")
    return np.array([[table[int(s), b] for b in bands] for s in seeds], float)


def _int_values(values, what: str, path) -> list:
    """S1-06: counts/ids must be finite integers BEFORE any cast (1.5 / .75 are rejected, not truncated)."""
    out = []
    for v in values:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"non-numeric {what}: {v!r} in {path}")
        if not np.isfinite(x) or x != int(x):
            raise ValueError(f"non-integer {what}: {v!r} in {path}")
        out.append(int(x))
    return out


def arm_expect(arm: str):
    return ARM_EXPECT.get(arm) or P1_EXTRA_ARMS[arm]


def _check_model(path: Path, bundle: dict, df: pd.DataFrame, seed: int, method: str, kind: str) -> dict:
    """S1-05: every learned/value arm's linked checkpoint is cross-checked against the arm, seed, bundle model_id
    and the train fingerprint recorded in the tables/bundle."""
    from mlj.stage1 import runner as RN
    names = list(bundle.get("models", {})) if kind.startswith("mlj_s1_") else \
        [n for n in bundle["files"] if n.endswith(".pt")]
    if len(names) != 1:
        raise ValueError(f"exactly one linked checkpoint required: {path}")
    cp = path.parent / names[0]
    _, _, ck = RN.load_checkpoint(cp)                  # semantic fields vs train_meta + fingerprint
    if ck["method"] != method:
        raise ValueError(f"checkpoint method {ck['method']} != arm method {method}: {path}")
    if ck["train_meta"].get("seed", ck.get("seed")) != seed:
        raise ValueError(f"checkpoint training seed {ck['train_meta'].get('seed')} != {seed}: {path}")
    mid = P.file_sha256(cp)
    if bundle.get("model_id") != mid:
        raise ValueError(f"bundle model_id != checkpoint sha256: {path}")
    if "model_id" in df and set(df.model_id.astype(str)) != {mid}:
        raise ValueError(f"table model_id mismatch: {path}")
    if "train_fingerprint" in df and set(df.train_fingerprint.astype(str)) != {str(ck["train_fingerprint"])}:
        raise ValueError(f"table train_fingerprint mismatch: {path}")
    if bundle.get("train_fingerprint") not in (None, "", ck["train_fingerprint"]):
        raise ValueError(f"bundle train_fingerprint mismatch: {path}")
    return ck


def _bundle_table(path: Path, seed: int, expected_targets: int | None, arm: str) -> tuple[list, pd.DataFrame, dict, tuple, dict | None]:
    # The shared Stage-1 validator checks kind-specific files, hashes, manifest,
    # fingerprint, attempt, oracle, and model linkage. Stage-0 bundles use P's
    # required-file convention and receive the same checks below.
    from mlj.stage1 import common as C
    bundle = C.validate_bundle(path)
    kind = bundle.get("kind")
    files = bundle["files"]
    pre = path.name.removesuffix("_bundle.json")
    if kind not in ("mlj_uni", "mlj_s1_b1", "mlj_s1_matched", "mlj_s1_a2_eval"):
        raise ValueError(f"unexpected evaluation kind: {kind}")
    method, k, score, label = arm_expect(arm)
    if method not in ("greedy", "random") and (not bundle.get("model_id") or
                                 (kind.startswith("mlj_s1_") and len(bundle.get("models", {})) != 1)):
        raise ValueError(f"learned/value arm requires linked checkpoint and model_id: {path}")
    training = None
    if arm.startswith(("bc_", "dagger_")):
        model_files = list(bundle.get("models", {}))
        if len(model_files) != 1:
            raise ValueError(f"A2 requires one linked model: {path}")
        ck = P.torch_load(path.parent / model_files[0])
        if not all(x in ck for x in ("train_meta", "train_bank", "extra", "train_fingerprint")):
            raise ValueError(f"A2 checkpoint training provenance missing: {path}")
        training = ck
    candidates = [x for x in files if x == pre + "_bands.csv" or x == pre + ".csv"]
    if len(candidates) != 1:
        raise ValueError(f"expected one band table in {path}")
    df = pd.read_csv(path.parent / candidates[0])
    required = {"seed", "band", "sat_rate", "n_targets", "n_sat", "fingerprint", "attempt_id", "CODE_VERSION", "ORACLE_ID"}
    if not required.issubset(df.columns) or len(df) != 12:
        raise ValueError(f"band table schema/length: {path}")
    for col in ("seed", "n_targets", "n_sat") + (("K",) if "K" in df else ()):
        _int_values(df[col], col, path)
    if set(df.seed.astype(int)) != {seed} or set(df.fingerprint.astype(str)) != {bundle["fingerprint"]}:
        raise ValueError(f"seed/fingerprint mismatch: {path}")
    for name in ("attempt_id", "CODE_VERSION", "ORACLE_ID"):
        if set(df[name].astype(str)) != {str(bundle[name])}:
            raise ValueError(f"{name} mismatch: {path}")
    if expected_targets is not None and set(df.n_targets.astype(int)) != {expected_targets}:
        raise ValueError(f"target count mismatch: {path}")
    if "method" not in df or set(df.method.astype(str)) != {method}:
        raise ValueError(f"arm method mismatch: {arm}, {path}")
    if k is not None and ("K" not in df or set(df.K.astype(int)) != {k}):
        raise ValueError(f"arm K mismatch: {arm}, {path}")
    if score is not None and ("score" not in df or set(df.score.astype(str)) != {score}):
        raise ValueError(f"arm score mismatch: {arm}, {path}")
    if label is not None and (kind != "mlj_s1_a2_eval" or "label" not in df or set(df.label.astype(str)) != {label}):
        raise ValueError(f"A2 treatment mismatch: {arm}, {path}")
    if (df.n_targets.astype(int) <= 0).any() or (df.n_sat.astype(int) < 0).any() or (df.n_sat > df.n_targets).any():
        raise ValueError(f"invalid target counts: {path}")
    if not np.allclose(df.sat_rate.astype(float), 100 * df.n_sat.astype(float) / df.n_targets.astype(float), atol=0.051):
        raise ValueError(f"rate/count disagreement: {path}")
    if method not in ("greedy", "random"):
        _check_model(path, bundle, df, seed, method, kind)       # S1-05 (every learned/value arm)
    targets = pd.read_csv(path.parent / (pre + "_targets.csv"))
    if "target_id" in targets:
        _int_values(targets.target_id, "target_id", path)
    if "seed" in targets:
        _int_values(targets.seed, "target seed", path)
    if len(targets) != expected_targets or not {"target_id", "entry_digest", "g0_sha1"} <= set(targets):
        raise ValueError(f"target provenance missing or count mismatch: {path}")
    if (set(targets.target_id.astype(int)) != set(range(expected_targets)) or
            targets.target_id.duplicated().any() or not targets.seed.astype(int).eq(seed).all() or
            targets.entry_digest.isna().any() or targets.g0_sha1.isna().any()):
        raise ValueError(f"target identity mismatch: {path}")
    identity = {int(r.target_id): (str(r.entry_digest), str(r.g0_sha1)) for r in targets.itertuples()}
    time_col = "eval_T" if "eval_T" in df else "T"
    _int_values(df[time_col], time_col, path)
    context = (int(df[time_col].iloc[0]), str(df.eps_profile.iloc[0]),
               str(df.conn.iloc[0]), str(df.rng.iloc[0]))
    for col, val in zip((time_col, "eps_profile", "conn", "rng"), context):
        if len(set(df[col].astype(str))) != 1:
            raise ValueError(f"mixed evaluation {col}: {path}")
    return ([(seed, row.band, 100.0 * row.n_sat / row.n_targets) for row in df.itertuples()],
            pd.read_csv(path.parent / (pre + "_timing.csv")), identity, context, training)


def _check_a2_pair(current: dict, tight: dict) -> None:
    if current["train_meta"].get("stop_band") != 1.0 or tight["train_meta"].get("stop_band") != 0.1:
        raise ValueError("A2 stop bands must be current 1.0 and tight 0.1")
    for key in ("train_bank", "cfg"):
        if current.get(key) != tight.get(key):
            raise ValueError(f"A2 unmatched {key}")
    for key in set(current["train_meta"]) | set(tight["train_meta"]):
        if key not in ("stop_band", "data_id") and current["train_meta"].get(key) != tight["train_meta"].get(key):
            raise ValueError(f"A2 unmatched training setting: {key}")
    for key in ("teacher_calls", "teacher_budget", "unused_teacher_budget", "per_target_calls",
                "quota", "quota_unit", "updates", "batch_size", "optimizer_exposure"):
        if key not in current["extra"] or current["extra"].get(key) != tight["extra"].get(key):
            raise ValueError(f"A2 unmatched actual teacher/optimizer budget: {key}")


def registry_bundle_paths(registry_path: Path, registry: dict) -> list[Path]:
    return [p if p.is_absolute() else Path(registry_path).parent / p
            for arm in sorted(registry["arms"]) for seed in registry["expected_seeds"]
            for p in [Path(registry["arms"][arm][str(seed)])]]


def load_registry(path: Path) -> tuple[dict, dict, dict]:
    registry = json.loads(Path(path).read_text())
    seeds = registry.get("expected_seeds")
    if not isinstance(seeds, list) or len(seeds) < 2 or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) for s in seeds):
        raise ValueError("registry needs explicit unique expected_seeds")
    bands = registry.get("expected_bands", P.BANDS)
    if list(bands) != list(P.BANDS):
        raise ValueError("expected_bands must be the fixed Stage-0 12-band grid")
    scope = registry.get("scope", "full")
    if scope not in SCOPES:
        raise ValueError(f"unknown registry scope {scope!r}")
    if scope == "full":
        arm_ids = {x for c in PRIMARY_CONTRASTS for x in (c["a"], c["b"])}
    else:
        arm_ids = {x for c in PRIMARY_CONTRASTS if c["id"] in SCOPES[scope] for x in (c["a"], c["b"])} | set(P1_EXTRA_ARMS)
    arms = registry.get("arms")
    if not isinstance(arms, dict) or set(arms) != arm_ids:
        raise ValueError(f"registry arms must be exactly {sorted(arm_ids)}")
    n_targets = registry.get("expected_targets")
    if not isinstance(n_targets, int) or isinstance(n_targets, bool) or n_targets < 1:
        raise ValueError("registry requires expected_targets")
    for arm in sorted(arm_ids):
        mapping = arms[arm]
        if not isinstance(mapping, dict) or set(mapping) != {str(s) for s in seeds}:
            raise ValueError(f"arm {arm}: explicit bundle for every expected seed required")
    # S1-06: the evaluation condition is DECLARED in the registry and every bundle (all seeds, all arms) must match it.
    decl = registry.get("evaluation")
    if not isinstance(decl, dict) or set(decl) != set(EVAL_CONTEXT_KEYS) or not isinstance(decl.get("eval_T"), int) \
            or isinstance(decl.get("eval_T"), bool) or decl["eval_T"] < 1 or \
            not all(isinstance(decl[k], str) and decl[k] for k in ("eps_profile", "conn", "rng")):
        raise ValueError(f"registry must declare evaluation {{{', '.join(EVAL_CONTEXT_KEYS)}}}")
    declared = tuple(decl[k] for k in EVAL_CONTEXT_KEYS)
    matrices, timings, identities, contexts, training = {}, {}, {}, {}, {}
    for arm in sorted(arm_ids):
        mapping = arms[arm]
        rows, tlist = [], []
        for seed in seeds:
            bp = Path(mapping[str(seed)])
            if not bp.is_absolute():
                bp = Path(path).parent / bp
            band_rows, timing, identity, context, ck = _bundle_table(bp, seed, n_targets, arm)
            rows.extend(band_rows)
            tlist.append(timing)
            if seed in identities and identities[seed] != identity:
                raise ValueError(f"paired target/G0 mismatch for seed {seed}, arm {arm}")
            identities[seed] = identity
            if context != declared:
                raise ValueError(f"evaluation setting {context} != registry-declared {declared} (seed {seed}, arm {arm})")
            if seed in contexts and contexts[seed] != context:
                raise ValueError(f"paired evaluation setting mismatch for seed {seed}, arm {arm}")
            contexts[seed] = context
            if ck is not None:
                training[arm, seed] = ck
        matrices[arm] = seed_band_matrix(rows, seeds, P.BANDS)
        timings[arm] = tlist
    if scope == "full":
        for seed in seeds:
            for method in ("bc", "dagger"):
                _check_a2_pair(training[method + "_current", seed], training[method + "_tight", seed])
    registry["_scope"] = scope
    registry["_observed_eval_T"] = {str(seed): contexts[seed][0] for seed in seeds}
    return registry, matrices, timings


def analyze(matrices: dict, *, n_boot: int = 10000, rng_seed: int = 20261110, scope: str = "full") -> list[dict]:
    """scope='p1' evaluates only H1 (alpha unchanged: the pre-registered 0.05/3 family allocation is kept)."""
    out = []
    for i, c in enumerate(PRIMARY_CONTRASTS):
        if SCOPES[scope] is not None and c["id"] not in SCOPES[scope]:
            continue
        alpha = contrast_alpha(c["family"])
        r = paired_bootstrap(matrices[c["a"]], matrices[c["b"]], n_boot=n_boot,
                             rng_seed=rng_seed + i, alpha=alpha)
        degenerate = bool(np.all((matrices[c["a"]] - matrices[c["b"]]).mean(axis=1) == 0))
        decision = classify(r["ci_low_pp"], r["ci_high_pp"])
        out.append({**c, **r, "decision": decision, "degenerate_seed_difference": degenerate,
                    "degenerate_caution": ("Empirical bootstrap has no observed seed-mean variation; "
                                            "the CI does not establish zero population variance") if degenerate else "",
                    "zero_zero_cells": int(np.count_nonzero((matrices[c["a"]] == 0) &
                                                             (matrices[c["b"]] == 0))),
                    "all_success_cells": int(np.count_nonzero((matrices[c["a"]] == 100) &
                                                               (matrices[c["b"]] == 100))),
                    "delta_pp": DELTA_PP, "analysis_type": "confirmatory"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--output-prefix", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261110)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    registry, matrices, _ = load_registry(args.registry)
    if args.smoke and (any(not 9000 <= s <= 9999 for s in registry["expected_seeds"])
                       or registry["expected_targets"] > 3
                       or any(t > 10 for t in registry["_observed_eval_T"].values())
                       or "r_mlj_s1_smoke" not in args.output_prefix.name):
        raise ValueError("analysis smoke requires dev seeds 9000..9999, <=3 targets, T<=10, smoke prefix")
    result = {"registry": str(args.registry), "expected_seeds": registry["expected_seeds"],
              "expected_targets": registry["expected_targets"], "bootstrap": args.bootstrap,
              "scope": registry["_scope"],
              "contrast_results": analyze(matrices, n_boot=args.bootstrap, rng_seed=args.bootstrap_seed,
                                          scope=registry["_scope"])}
    if registry["_scope"] != "full":       # descriptive per-arm 12-band means (no inference)
        result["descriptive"] = {arm: float(m.mean()) for arm, m in sorted(matrices.items())}
    from mlj.stage1 import common as C
    C.write_artifacts(args.output_prefix, "mlj_s1_analysis",
                      {"expected_seeds": registry["expected_seeds"], "expected_targets": registry["expected_targets"],
                       "bootstrap": args.bootstrap, "bootstrap_seed": args.bootstrap_seed, "scope": registry["_scope"],
                       "evaluation": registry["evaluation"]},
                      {"contrasts": pd.DataFrame(result["contrast_results"])},
                      extra_files=[args.registry, *registry_bundle_paths(args.registry, registry)],
                      metadata={"analysis_type": "confirmatory", "source_registry": str(args.registry)})
    return result


if __name__ == "__main__":
    main()
