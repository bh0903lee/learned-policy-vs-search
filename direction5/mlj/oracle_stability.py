"""
mlj/oracle_stability.py — S0-2 / audit B3 (+ code audit M04-M06): stability of the eigsh spectral_gap oracle vs a
dense reference.

Reference ("dense"): numpy.linalg.eigvalsh of nx.normalized_laplacian_matrix(G) (the exact matrix chdgn.metrics.
spectral_gap uses: G's node order, second-smallest eigenvalue, max(0,.)). Measured ("eigsh"): the chdgn eigsh path
(eigsh(L, k=min(3,n-1), which='SM', tol=1e-4)). An exception is recorded explicitly (legacy chdgn returned 0.0; the
legacy-semantics value 0.0 is used in the eigsh columns and flagged), exact 0.0 returns are counted separately.

SAMPLE DESIGN (M04/M05):
  INDEPENDENT set = the warm-start G0 of every bank entry: eval banks seeds --eval-bank-seeds x --n-eval (default
    0-19 x 20 = 400) + train banks --train-bank-seeds x --n-train (default 0-19 x 12 = 240) = 640 graphs. Each comes
    from its own target draw and its own warm start; we TREAT them as i.i.d. (assumption stated in the output). Only
    this set enters the binomial bounds: graph-level x/N with an exact one-sided 95% upper bound (0/600 -> ~0.50%).
    Repeated eigsh calls on one graph (--reps, default 20) are NOT independent samples; per-call rates are descriptive.
  DERIVED set (descriptive only): seeded random-walk states (--rw-steps) and greedy states (--greedy-steps, dense
    oracle) grown from the first --derived-targets eval G0s. Reported separately; never pooled into the bounds.
Per graph: dense lambda_2 (+lambda_3: detects eigsh returning the 3rd eigenvalue), the other 4 metrics ONCE (strict),
--reps eigsh calls, per-call times. Band flips (M06):
  flip_lam_<b>   : lambda-coordinate only  (|lam_e - lam*| <= u eps_lam) != (|lam_d - lam*| <= u eps_lam)
  flip_joint_<b> : full 5-metric joint satisfaction at band b (other 4 metrics fixed at their computed values)
  for the graph's own target; crossing with all bank targets is descriptive (lambda-only).
Candidate-choice change: on --choice-states states, up to --choice-K valid candidates (seeded law, conn reject); full
5-metric residuals with dense vs eigsh lambda_2; does greedy (wl1 / W / l1) pick a different candidate? Reps in which
some candidate's eigsh call RAISED (legacy 0.0) are reported separately from purely numerical differences.
Pre-registered criterion (plan S0-2): u=0.1 flip rate > 0.5% -> author decision. REPORTED ONLY (dense is already the
default oracle since 2026-11-09).
Outputs (results/): mlj_s02_<tag>_{graphs.csv, calls.csv, choice.csv, summary.csv, summary.md, bundle.json},
                    _graphs.pkl.gz (graph-set cache, fingerprinted).
Usage (from direction5/):
  python mlj/oracle_stability.py --tag r_mlj_s02 --eval-bank-seeds 0 ... 19 --train-bank-seeds 0 ... 19 --reps 20
  python mlj/oracle_stability.py --smoke
"""
from __future__ import annotations

import argparse, logging, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlj import protocol as P            # noqa: E402

import numpy as np, pandas as pd, networkx as nx   # noqa: E402
from scipy import stats                  # noqa: E402
import exp30_ablation as base            # noqa: E402
import d4_tightband as TB                # noqa: E402
import chdgn.metrics as CM               # noqa: E402

log = logging.getLogger("mlj.s02")
EXP = "mlj_s02"
I_LAM = P.KEYS.index("spectral_gap")
EPS_LAM = float(base.TOL["spectral_gap"])
IID_NOTE = ("Bounds are CONDITIONAL on the bank's generation design (protocol.BANK_RNG_DESIGN = mixed-v1): every entry "
            "has its own SeedSequence-derived target-draw seed and warm-start seed (all distinct — checked here); "
            "Stages 2-6 of the warm start draw from OS entropy (unseeded RNG constructors), streams ASSUMED independent "
            "across entries under normal OS entropy. What the entries SHARE is the target sampler law (WS p~U(0.02,0.5), N=200, <k>=6) and the "
            "warm-start algorithm; the bound is for G0s drawn from that generator, treated as i.i.d. Repeated calls on "
            "one graph and derived rollout states are NOT independent samples (call-level rates are descriptive). The "
            "graph-level event is 'ANY of the reps on that G0 shows the event' — a different quantity from a per-call rate.")


# ── oracle calls ──
def lam_dense(G):
    t0 = time.perf_counter()
    L = nx.normalized_laplacian_matrix(G).toarray().astype(float)
    v = np.linalg.eigvalsh(L)
    return float(max(0.0, v[1])), float(v[2]) if len(v) > 2 else float("nan"), time.perf_counter() - t0


def lam_eigsh(G):
    """One eigsh call through the strict replica of chdgn.metrics.spectral_gap. Returns (legacy_value, exc, dt):
    legacy_value is what chdgn would return (0.0 on exception)."""
    t0 = time.perf_counter()
    try:
        v = P.spectral_gap_eigsh_strict(G); exc = ""
    except P.OracleError as e:
        v = 0.0; exc = str(e)[:120]
    return v, exc, time.perf_counter() - t0


def other4(G):
    return {"clustering": CM.clustering_coefficient(G), "avg_path_length": CM.avg_path_length(G),
            "modularity": P.modularity_strict(G), "assortativity": P.assortativity_strict(G)}


def resid(m4, lam, tgt):
    m = dict(m4); m["spectral_gap"] = lam
    return np.array([(m[k] - tgt[k]) / base.TOL[k] for k in P.KEYS], np.float32)


def ub95(x, n):
    """Exact (Clopper-Pearson) one-sided 95% upper bound for x events in n i.i.d. trials. Requires 0 <= x <= n;
    x == n -> 1.0; n == 0 -> nan (no information)."""
    x, n = int(x), int(n)
    if n < 0 or x < 0 or x > n:
        raise ValueError(f"ub95: need 0 <= x <= n, got x={x}, n={n}")
    if n == 0:
        return float("nan")
    if x == n:
        return 1.0
    return float(stats.beta.ppf(0.95, x + 1, n - x))


# ── graph set ──
def random_walk(entry, steps, seed):
    """Connectivity-preserving seeded random swaps from G0; snapshots at each step in `steps` (no oracle)."""
    G = P.graph_from_record(entry["graph"]); n = G.number_of_nodes()
    law = P.CandidateLaw("seeded", seed, entry["target_id"], base.Ablation("s02", k_pe=6, frac_bridge=0.5))
    snaps = {}; mx = max(steps)
    for t in range(mx):
        cands, _pe, _nb = law.pool(G, n, t, stream="aux")
        was = nx.is_connected(G); ncc0 = 1 if was else nx.number_connected_components(G)
        for i in law.order(len(cands), t, stream="aux"):
            sw = cands[i]; base.apply_swap(G, sw)
            if P._valid_after(G, was, ncc0):
                break
            base.apply_swap(G, P._revert(sw))
        if t + 1 in steps:
            snaps[t + 1] = G.copy()
    return snaps


def greedy_state(entry, steps, seed):
    rc = P.RolloutCfg("greedy", T=steps, K=8, conn="reject", rng="seeded", seed=seed, score="wl1")
    rows, _ = P.rollout(entry, rc)
    G = P.graph_from_record(entry["graph"])
    for r in rows[1:]:
        if not r["noop"]:
            base.apply_swap(G, (r["a"], r["b"], r["c"], r["d"]))
    return G


def build_graph_set(indep_entries, derived_entries, rw_steps, greedy_graphs, greedy_steps):
    graphs, seen = [], set()

    def add(G, src, e, step, indep):
        h = P.edge_sha1(G)
        if h in seen:
            return
        seen.add(h)
        graphs.append({"graph_id": len(graphs), "source": src, "independent": int(indep), "seed": e["seed"],
                       "entry_digest": e["entry_digest"],
                       "split": e["split"], "target_id": e["target_id"], "step": step, "sha1": h,
                       "target": dict(e["target"]), "rec": P.graph_to_record(G)})

    for e in indep_entries:
        add(P.graph_from_record(e["graph"]), f"g0_{e['split']}", e, 0, True)
    for e in derived_entries:
        for L, G in sorted(random_walk(e, rw_steps, e["seed"]).items()):
            add(G, "random_walk", e, L, False)
    for e in derived_entries[:greedy_graphs]:
        add(greedy_state(e, greedy_steps, e["seed"]), "greedy", e, greedy_steps, False)
    return graphs


# ── choice change ──
def choice_rows(gi, G, tgt, seed, tid, K, reps):
    n = G.number_of_nodes()
    law = P.CandidateLaw("seeded", seed, tid, base.Ablation("s02c", k_pe=6, frac_bridge=0.5))
    cands, _pe, _nb = law.pool(G, n, 10_000 + gi, stream="aux")
    was = nx.is_connected(G); ncc0 = 1 if was else nx.number_connected_components(G)
    recs = []
    for i in law.order(len(cands), 10_000 + gi, stream="aux"):
        if len(recs) >= K:
            break
        sw = cands[i]; base.apply_swap(G, sw)
        if not P._valid_after(G, was, ncc0):
            base.apply_swap(G, P._revert(sw)); continue
        m4 = other4(G); ld, _l3, _ = lam_dense(G)
        le = [lam_eigsh(G) for _ in range(reps)]
        base.apply_swap(G, P._revert(sw))
        recs.append((m4, ld, le))
    out = []
    if len(recs) < 2:
        return out
    for sc in ("wl1", "W", "l1"):
        sd = np.array([P.score_res(sc, resid(m4, ld, tgt)) for m4, ld, _ in recs])
        cd = int(np.argmin(sd))
        for r in range(reps):
            se = np.array([P.score_res(sc, resid(m4, le[r][0], tgt)) for m4, _, le in recs])
            exc = int(any(bool(le[r][1]) for _, _, le in recs))
            ce = int(np.argmin(se))
            out.append({"graph_id": gi, "score": sc, "rep": r, "n_cands": len(recs), "choice_dense": cd,
                        "choice_eigsh": ce, "changed": int(ce != cd), "exc_in_rep": exc,
                        "regret_dense": float(sd[ce] - sd[cd])})
    return out


def quarantine(path, why):
    bad = path.with_name(f"{path.name}.corrupt.{time.strftime('%Y%m%d-%H%M%S')}")
    os.replace(path, bad); log.error(f"[s02] {path.name}: {why}; moved to {bad.name}")


def verify_cache(graphs, indep):
    """'' if every cached graph matches the validated bank: independent G0s = the entry's G0 hash, target values and
    entry digest; derived states = a bank entry's digest + target, and the stored record hashes to its sha1."""
    if not isinstance(graphs, list) or not graphs:
        return "empty/invalid graph list"
    by = {e["entry_digest"]: e for e in indep}
    for g in graphs:
        e = by.get(g.get("entry_digest"))
        if e is None:
            return f"graph {g.get('graph_id')}: unknown entry digest"
        if g.get("target") != e["target"] or (g.get("seed"), g.get("split"), g.get("target_id")) != \
                (e["seed"], e["split"], e["target_id"]):
            return f"graph {g.get('graph_id')}: target/source differs from the bank"
        if P.edge_sha1(P.graph_from_record(g["rec"])) != g.get("sha1"):
            return f"graph {g.get('graph_id')}: record does not hash to its sha1"
        if g.get("independent") and g["sha1"] != e["g0_sha1"]:
            return f"graph {g.get('graph_id')}: independent graph is not the bank G0"
    return ""


def config_fp(a, indep, derived):
    cfg = {k: getattr(a, k) for k in ("eval_bank_seeds", "train_bank_seeds", "n_eval", "n_train", "derived_targets",
                                      "rw_steps", "greedy_graphs", "greedy_steps")}
    return P.fingerprint(graph_set=cfg, code=P.code_version(), oracle_id=P.oracle_id(),
                         banks=P.bank_digests(indep) + P.bank_digests(derived))


def run(a):
    P.set_oracle(a.bank_oracle)
    indep = []
    for s in a.eval_bank_seeds:
        indep += P.load_bank(s, "eval", a.n_eval, a.bank_dir, build_if_missing=a.build_bank)
    for s in a.train_bank_seeds:
        indep += P.load_bank(s, "train", a.n_train, a.bank_dir, build_if_missing=a.build_bank)
    derived_src = [e for e in indep if e["split"] == "eval"][:a.derived_targets]
    pre = P.RES / f"{EXP}_{a.tag}"
    # R2-M04: the independent set must come from distinct derived seeds (design mixed-v1)
    ws = [e["warm_seed"] for e in indep]; ts = [e["target_seed_derived"] for e in indep]
    if len(set(ws)) != len(ws) or len(set(ts)) != len(ts) or set(ws) & set(ts):
        raise SystemExit("derived warm/target seeds are not all distinct in the independent set")
    gfp = config_fp(a, indep, derived_src)
    rfp = run_fp(a, gfp)
    bundle = Path(str(pre) + "_bundle.json")
    gpk = Path(str(pre) + "_graphs.pkl.gz")
    req = P.rel_names(bundle, P.required_files(EXP, pre))
    # R4-M04: the run-fingerprint conflict check comes FIRST, regardless of the cache state: another fingerprint under
    # this name is refused without --force (a new tag is required); with the same fingerprint, completion is decided
    # by the bundle (a changed cache makes it incomplete, so the run is regenerated).
    if P.completion_gate(bundle, rfp, force=(a.force or a.rebuild_cache), what=a.tag, kind=EXP, required=req):
        return None
    st, prev = P.bundle_status(bundle, None, EXP, req)
    # R3-M03: INPUT-cache integrity is checked separately from result completeness. A cache whose hash differs from
    # the one recorded in the previous bundle is quarantined and rebuilt (never re-blessed); a cache that fails the
    # check against the validated bank is quarantined and rebuilt as well.
    cache_broken = ""
    if gpk.exists() and isinstance(prev, dict) and isinstance(prev.get("files"), dict):
        rec_h = prev["files"].get(os.path.relpath(gpk, bundle.parent))
        if rec_h and P.file_sha256(gpk) != rec_h:
            cache_broken = "hash differs from the previous bundle"
    mp = P.write_manifest(EXP, a.tag, "-".join(map(str, a.eval_bank_seeds)), "oracle", vars(a), fp=rfp)
    if cache_broken:
        quarantine(gpk, f"input cache integrity broken ({cache_broken}) -> rebuild")
    blob = None if a.rebuild_cache else P.load_or_quarantine(gpk, P.gz_pickle_load)
    if blob is not None and blob.get("fingerprint") != gfp:
        log.warning(f"[s02] graph cache fingerprint differs ({blob.get('fingerprint', '')[:12]} vs {gfp[:12]}) -> rebuild")
        blob = None
    if blob is not None:
        why = verify_cache(blob.get("graphs"), indep)
        if why:
            quarantine(gpk, f"input cache integrity broken ({why}) -> rebuild"); blob = None
        else:
            log.info("[s02] graph cache verified against the validated bank; result regeneration only")
    if blob is None:
        t0 = time.time()
        graphs = build_graph_set(indep, derived_src, a.rw_steps, a.greedy_graphs, a.greedy_steps)
        P.atomic_pickle_gz({"fingerprint": gfp, "graphs": graphs}, gpk)
        log.info(f"[s02] built {len(graphs)} graphs ({time.time()-t0:.0f}s)")
    else:
        graphs = blob["graphs"]; log.info(f"[s02] loaded {len(graphs)} graphs (fingerprint ok)")
    n_ind = sum(g["independent"] for g in graphs)
    n_planned = len(indep); n_dup_dropped = n_planned - n_ind
    assert len({g["sha1"] for g in graphs}) == len(graphs), "graph set not distinct"
    if n_ind < a.n_min_independent:
        raise SystemExit(f"only {n_ind} distinct independent G0s (< --n-min-independent {a.n_min_independent})")
    all_targets = np.array([e["target"]["spectral_gap"] for e in indep])
    us = np.array([P.get_band(b)[0][I_LAM] for b in P.BANDS], np.float64)
    calls, grows, crows = [], [], []
    cross = {0: np.zeros(len(us)), 1: np.zeros(len(us))}; cross_den = {0: 0, 1: 0}
    choice_ids = set(np.linspace(0, len(graphs) - 1, min(a.choice_states, len(graphs))).astype(int).tolist())
    for g in graphs:
        G = P.graph_from_record(g["rec"]); tgt = g["target"]; lt = tgt["spectral_gap"]
        ld, l3, td = lam_dense(G); m4 = other4(G)
        rd = resid(m4, ld, tgt)
        in_d = np.abs(ld - lt) <= us * EPS_LAM
        jd = np.array([TB.sat_band(rd, P.get_band(b)) for b in P.BANDS])
        cin_d = np.abs(ld - all_targets)[None, :] <= (us * EPS_LAM)[:, None]
        errs = []
        for r in range(a.reps):
            le, exc, te = lam_eigsh(G)
            in_e = np.abs(le - lt) <= us * EPS_LAM
            re_ = resid(m4, le, tgt); je = np.array([TB.sat_band(re_, P.get_band(b)) for b in P.BANDS])
            cin_e = np.abs(le - all_targets)[None, :] <= (us * EPS_LAM)[:, None]
            cross[g["independent"]] += (cin_e != cin_d).sum(axis=1); cross_den[g["independent"]] += len(all_targets)
            d = {"graph_id": g["graph_id"], "independent": g["independent"], "rep": r, "lam_dense": ld, "lam3_dense": l3,
                 "lam_eigsh": le, "abs_err": abs(le - ld), "exception": int(bool(exc)), "exc_msg": exc,
                 "zero_return_no_exception": int(le == 0.0 and not exc), "zero_from_exception": int(bool(exc)),
                 "skipped_lam2": int(abs(le - ld) > 1e-6 and abs(le - l3) <= 1e-6),
                 "t_dense_s": td, "t_eigsh_s": te}
            for bi, b in enumerate(P.BANDS):
                d[f"flip_lam_{b}"] = int(in_e[bi] != in_d[bi]); d[f"flip_joint_{b}"] = int(je[bi] != jd[bi])
            calls.append(d); errs.append(abs(le - ld))
        grows.append({k: v for k, v in g.items() if k not in ("rec", "target")} |
                     {"lam_star": lt, "lam_dense": ld, "lam3_dense": l3, "gap23": l3 - ld, "max_abs_err": max(errs),
                      "dist_to_target_lam": abs(ld - lt), "joint_sat_dense_u1.0": int(jd[0])})
        if g["graph_id"] in choice_ids:
            for row in choice_rows(g["graph_id"], G, tgt, g["seed"], g["target_id"], a.choice_K, a.choice_reps):
                crows.append({**row, "independent": g["independent"]})
        if g["graph_id"] % 100 == 0:
            log.info(f"[s02] graph {g['graph_id']}/{len(graphs)}")
    C, Gd, Ch = pd.DataFrame(calls), pd.DataFrame(grows), pd.DataFrame(crows)
    meta = {"CODE_VERSION": P.code_version(), "bank_oracle": a.bank_oracle, "ORACLE_ID": P.oracle_id(),
            "fingerprint": run_fp(a, gfp)}
    files = [gpk]
    for nm, df in (("graphs", Gd), ("calls", C), ("choice", Ch)):
        for k, v in meta.items():
            df[k] = v
        P.atomic_to_csv(P.stamp(df, rfp), str(pre) + f"_{nm}.csv"); files.append(Path(str(pre) + f"_{nm}.csv"))
    summ = {"iid_note": IID_NOTE, "n_entries_planned_independent": n_planned,
            "n_graphs_independent": n_ind, "n_duplicate_G0_dropped": n_dup_dropped,
            "n_by_split_independent": Gd[Gd.independent == 1].split.value_counts().to_dict(),
            "n_graphs_derived": len(graphs) - n_ind,
            "reps_per_graph": a.reps, "by_source": Gd.source.value_counts().to_dict()}
    for ind, nm in ((1, "indep"), (0, "derived")):
        c = C[C.independent == ind]; gg = Gd[Gd.independent == ind]
        if not len(c):
            continue
        q = c.abs_err.quantile([0.5, 0.9, 0.99, 1.0]).values
        N = int(gg.shape[0])
        summ.update({f"{nm}_abs_err_median": q[0], f"{nm}_abs_err_p90": q[1], f"{nm}_abs_err_p99": q[2],
                     f"{nm}_abs_err_max": q[3], f"{nm}_callrate_err_gt_1e-6": float((c.abs_err > 1e-6).mean()),
                     f"{nm}_graph_anyevent_err_gt_1e-6": float((gg.max_abs_err > 1e-6).mean()),
                     f"{nm}_exception_callrate": float(c.exception.mean()),
                     f"{nm}_zero_return_no_exception_callrate": float(c.zero_return_no_exception.mean()),
                     f"{nm}_zero_from_exception_callrate": float(c.zero_from_exception.mean()),
                     f"{nm}_skipped_lam2_callrate": float(c.skipped_lam2.mean())})
        for bi, b in enumerate(P.BANDS):
            summ[f"{nm}_flip_lam_callrate_{b}"] = float(c[f"flip_lam_{b}"].mean())
            summ[f"{nm}_flip_joint_callrate_{b}"] = float(c[f"flip_joint_{b}"].mean())
            summ[f"{nm}_flip_lam_cross_callrate_{b}"] = float(cross[ind][bi] / max(cross_den[ind], 1))
        for kind in ("lam", "joint"):
            x = int(c.groupby("graph_id")[f"flip_{kind}_u0.1"].max().sum())
            summ[f"{nm}_graph_anyevent_flip_{kind}_u0.1"] = f"{x}/{N}"
            if ind == 1:
                summ[f"indep_ub95_graph_anyevent_flip_{kind}_u0.1"] = ub95(x, N)
        xe = int(c.groupby("graph_id")["exception"].max().sum())
        summ[f"{nm}_graph_anyevent_exception"] = f"{xe}/{N}"
        if ind == 1:
            summ["indep_ub95_graph_anyevent_exception"] = ub95(xe, N)
    summ.update({"t_dense_median_ms": 1e3 * float(C.t_dense_s.median()), "t_eigsh_median_ms": 1e3 * float(C.t_eigsh_s.median()),
                 "t_dense_mean_ms": 1e3 * float(C.t_dense_s.mean()), "t_eigsh_mean_ms": 1e3 * float(C.t_eigsh_s.mean()),
                 "preregistered_threshold_u0.1": 0.005,
                 "exceeds_threshold_indep_lam_callrate_u0.1": bool(summ.get("indep_flip_lam_callrate_u0.1", 0) > 0.005),
                 "exceeds_threshold_indep_joint_callrate_u0.1": bool(summ.get("indep_flip_joint_callrate_u0.1", 0) > 0.005)})
    if len(Ch):
        for ind, nm in ((1, "indep"), (0, "derived")):
            for sc in ("wl1", "W", "l1"):
                x = Ch[(Ch.score == sc) & (Ch.independent == ind)]
                if not len(x):
                    continue
                xn, xe = x[x.exc_in_rep == 0], x[x.exc_in_rep == 1]
                summ[f"{nm}_choice_change_rate_{sc}_numeric"] = float(xn.changed.mean()) if len(xn) else float("nan")
                summ[f"{nm}_choice_change_rate_{sc}_with_exception"] = float(xe.changed.mean()) if len(xe) else float("nan")
                summ[f"{nm}_choice_reps_with_exception_{sc}"] = int(len(xe))
                summ[f"{nm}_choice_states_any_change_{sc}"] = float(x.groupby("graph_id").changed.max().mean())
                summ[f"{nm}_choice_regret_mean_{sc}"] = float(x.regret_dense.mean())
            summ[f"{nm}_choice_states"] = int(Ch[Ch.independent == ind].graph_id.nunique())
    S = pd.DataFrame([{"key": k, "value": v} for k, v in summ.items()] + [{"key": k, "value": v} for k, v in meta.items()])
    P.atomic_to_csv(P.stamp(S, rfp), str(pre) + "_summary.csv"); files.append(Path(str(pre) + "_summary.csv"))
    md = [f"# S0-2 oracle stability ({a.tag})", "",
          f"- bank oracle {a.bank_oracle}; eval seeds {a.eval_bank_seeds} x {a.n_eval}; train seeds {a.train_bank_seeds} x "
          f"{a.n_train}; reps {a.reps}; CODE_VERSION {P.code_version()}; env {P.env_versions()}",
          f"- {IID_NOTE} Bounds (ub95 = exact one-sided 95% Clopper-Pearson) use ONLY the independent set at graph level.",
          "- eigsh = chdgn.metrics.spectral_gap path (k=min(3,n-1), SM, tol=1e-4, rng=None); dense = eigvalsh of the same matrix",
          "- flip_lam = lambda coordinate only; flip_joint = full 5-metric joint satisfaction (other 4 metrics fixed)",
          "- pre-registered criterion: u=0.1 flip rate > 0.5% -> author decision (REPORTED ONLY; dense is the default "
          "oracle since 2026-11-09)", "", S.to_markdown(index=False)]
    md.insert(1, f"- fingerprint {rfp} · attempt {P.ATTEMPT_ID}")
    P.atomic_write_text(str(pre) + "_summary.md", "\n".join(md) + "\n"); files.append(Path(str(pre) + "_summary.md"))
    P.write_bundle(bundle, rfp, files, kind=EXP, manifest=mp)            # LAST = done marker
    log.info(f"[s02] indep N={n_ind}: lam-flip u0.1 calls={summ.get('indep_flip_lam_callrate_u0.1')} joint={summ.get('indep_flip_joint_callrate_u0.1')} "
             f"graphs any lam-flip={summ.get('indep_graph_anyevent_flip_lam_u0.1')} exc={summ.get('indep_graph_anyevent_exception')}")
    return summ


def run_fp(a, gfp):
    return P.fingerprint(graph_fp=gfp, reps=a.reps, choice=[a.choice_states, a.choice_K, a.choice_reps],
                         code=P.code_version(), oracle_id=P.oracle_id())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", type=str, default="r_mlj_s02")
    ap.add_argument("--eval-bank-seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--train-bank-seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--n-eval", type=int, default=20); ap.add_argument("--n-train", type=int, default=12)
    ap.add_argument("--n-min-independent", type=int, default=600)
    ap.add_argument("--bank-oracle", type=str, default="dense", choices=P.ORACLE_CHOICES)
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--build-bank", action="store_true", help="build missing bank entries (default: require them)")
    ap.add_argument("--derived-targets", type=int, default=100)
    ap.add_argument("--rw-steps", type=int, nargs="+", default=[15, 30])
    ap.add_argument("--greedy-graphs", type=int, default=50)
    ap.add_argument("--greedy-steps", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--choice-states", type=int, default=150)
    ap.add_argument("--choice-K", type=int, default=8)
    ap.add_argument("--choice-reps", type=int, default=3)
    ap.add_argument("--rebuild-cache", action="store_true", help="rebuild the graph-set cache even if it matches")
    ap.add_argument("--force", action="store_true", help="re-measure and overwrite outputs (cache reused if it matches)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.tag, a.eval_bank_seeds, a.train_bank_seeds, a.n_eval, a.n_train = "r_mlj_smoke_s02", [9000], [9000], 2, 2
        a.n_min_independent, a.derived_targets, a.rw_steps = 4, 2, [3, 6]
        a.greedy_graphs, a.greedy_steps, a.reps, a.choice_states, a.choice_K, a.choice_reps = 1, 2, 3, 3, 3, 2
        a.bank_dir = a.bank_dir or str(P.RES / "g0bank_r_mlj_smoke"); a.build_bank = True
    P.check_tag(a.tag, smoke=a.smoke)
    P.setup_logging(P.LOGS / f"{EXP}_{a.tag}.log")
    s = run(a)
    if s is None:
        return
    if a.smoke:
        assert s["n_graphs_independent"] == 4 and "indep_flip_joint_callrate_u0.1" in s
        assert "indep_ub95_graph_anyevent_flip_lam_u0.1" in s and s["n_entries_planned_independent"] == 4
        assert ub95(3, 3) == 1.0 and abs(ub95(0, 640) - (1 - 0.05 ** (1 / 640))) < 1e-9 and np.isnan(ub95(0, 0))
        try:
            ub95(4, 3); raise AssertionError("ub95 input check")
        except ValueError:
            pass
        assert run(a) is None, "identical rerun must skip"
        a.rebuild_cache = True
        assert run(a) is not None, "R2-M02: --rebuild-cache must not be skipped"
        # Codex R3-M03 injection: tamper the cached target (valid gzip), rerun WITHOUT flags -> the cache must be
        # quarantined and rebuilt from the validated bank, never re-blessed; also with the bundle removed.
        pk = P.RES / f"{EXP}_{a.tag}_graphs.pkl.gz"
        bank_lam = {g["graph_id"]: g["target"]["spectral_gap"] for g in P.gz_pickle_load(pk)["graphs"]}
        for drop_bundle in (False, True):
            blob = P.gz_pickle_load(pk); blob["graphs"][0]["target"]["spectral_gap"] += 0.125
            P.atomic_pickle_gz(blob, pk)
            if drop_bundle:
                (P.RES / f"{EXP}_{a.tag}_bundle.json").unlink()
            a.rebuild_cache = False; a.force = False
            assert run(a) is not None, "tampered cache was not regenerated"
            g = pd.read_csv(P.RES / f"{EXP}_{a.tag}_graphs.csv")
            assert abs(float(g.loc[g.graph_id == 0, "lam_star"].iloc[0]) - bank_lam[0]) < 1e-15, "tampered target used"
        # Codex R4-M04 injection: complete run (reps as set), tamper the cache, change reps -> refused (new tag needed)
        blob = P.gz_pickle_load(pk); blob["graphs"][0]["target"]["spectral_gap"] += 0.125; P.atomic_pickle_gz(blob, pk)
        a.reps += 1
        try:
            run(a); raise AssertionError("different fingerprint with a broken cache was not refused")
        except SystemExit as e:
            assert "fingerprint" in str(e), str(e)
        a.reps -= 1
        assert run(a) is not None          # same fingerprint + broken cache -> quarantine + rebuild automatically
        nq = len(list(P.RES.glob(f"{EXP}_{a.tag}_graphs.pkl.gz.corrupt.*")))
        assert nq >= 1, "tampered cache not quarantined"
        for f in P.RES.glob(f"{EXP}_{a.tag}_graphs.pkl.gz.corrupt.*"):
            f.unlink()
        log.info("SMOKE OK (ub95 edges, skip, rebuild-cache, bundle, tampered-cache quarantine x2)")


if __name__ == "__main__":
    main()
