"""Search for graphs that satisfy a target with calibrated annealing."""
import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

sys.path.insert(0, ".")
import networkx as nx
import numpy as np
import pandas as pd
from mlj import protocol as P

P.set_oracle("dense")
from mlj.cert_recompute import cert_rows
from mlj.stage1.witness import proposal, replay
from mlj.stage1.common import write_artifacts, preflight, validate_bundle, fingerprint

WRAPPER = "mlj_ops/witness_v2.py"
WRAPPER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
KIND = "mlj_s1_witness2"
KIND_RESCORE = "mlj_s1_witness2_rescore"
REQUIRED_TABLES = {KIND: {"registry", "runs", "bands", "greedy_cmp", "strata", "timing"},
                   KIND_RESCORE: {"rescore", "timing"}}
POP_SALT = 929
RUNS = (("SA", 0), ("SA", 1), ("SA", 2))
CHAIN_SALT = {"SA": 933, "MH": 934}
ACC_T0, ACC_END, ACC_MH = 0.15, 1e-3, 0.05
UP_EPS = 1e-12
PILOT_UP_MIN, PILOT_MAX = 50, 500
FALLBACK_DW = 0.07
WINDOW_FRAC = 0.05
TRACE_FRAC = 0.05
N_SEG = 10
RECAL_WINDOW = 500
RECAL_MIN = 20
BAND_U = {b: float(b[1:]) for b in P.BANDS}
U_MIN = min(BAND_U.values())
POPULATION_RULE = ("eval bank targets 0..n-1 with connected stored G0 (bank 'connected' == nx.is_connected); "
                   f"sample_count drawn uniformly without replacement by default_rng(P._ss_int(seed,{POP_SALT})); "
                   "inclusion_probability = sample_count / n_connected")
SCHEDULE_RULE = (f"pilot from G0 until >={PILOT_UP_MIN} uphill (dW>{UP_EPS}) or {PILOT_MAX} evaluations (in budget); "
                 f"T solves mean exp(-dW/T) = {ACC_T0} (SA T0), {ACC_END} (SA T_end), {ACC_MH} (MH T_mh) by "
                 f"log-bisection; fallback (<{PILOT_UP_MIN} uphill) T={FALLBACK_DW}/ln(1/acc); SA geometric T0->T_end over "
                 f"post-pilot calls, at the {N_SEG - 1} interior deciles restart from best-so-far and "
                 f"T_end <- min(T_end, T_now, solve({ACC_END}) over last <={RECAL_WINDOW} chain uphill dW if >={RECAL_MIN}), "
                 f"T non-increasing; runs = 3 independent SA chains (no MH); energy W; budget = 1 + pilot + post-pilot "
                 f"valid proposals; inline rescore calls outside the budget")


class RunAborted(Exception):
    def __init__(self, partial, cause):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.partial = partial; self.cause = cause


def solve_T(dws, target_acc):
    d = np.asarray(dws, float)
    f = lambda T: float(np.mean(np.exp(-d / T))) - target_acc
    lo, hi = 1e-12, 1e6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
        if hi / lo < 1 + 1e-10: break
    return math.sqrt(lo * hi)


def calibrate(dws):
    up = [x for x in dws if x > UP_EPS]
    stats = dict(pilot_valid=len(dws), pilot_uphill=len(up), pilot_neutral=int(sum(abs(x) <= UP_EPS for x in dws)),
                 pilot_downhill=int(sum(x < -UP_EPS for x in dws)))
    if len(up) >= PILOT_UP_MIN:
        T0, Te, Tm = solve_T(up, ACC_T0), solve_T(up, ACC_END), solve_T(up, ACC_MH)
        q = np.quantile(up, [.1, .5, .9])
        stats.update(calibration_fallback=0, up_dW_q10=float(q[0]), up_dW_median=float(q[1]), up_dW_q90=float(q[2]))
        pred = lambda T: float(np.mean(np.exp(-np.asarray(up) / T)))
        stats.update(pred_acc_T0=pred(T0), pred_acc_Tend=pred(Te), pred_acc_Tmh=pred(Tm))
    else:
        T0, Te, Tm = (FALLBACK_DW / math.log(1 / a) for a in (ACC_T0, ACC_END, ACC_MH))
        stats.update(calibration_fallback=1, up_dW_q10=float("nan"), up_dW_median=float("nan"),
                     up_dW_q90=float("nan"), pred_acc_T0=float("nan"), pred_acc_Tend=float("nan"),
                     pred_acc_Tmh=float("nan"))
    return T0, Te, Tm, stats


def chain_seed(seed, target_id, solver, restart):
    return P._ss_int(seed, target_id, restart, CHAIN_SALT[solver])


def edge_list(G):
    return sorted([int(min(u, v)), int(max(u, v))] for u, v in G.edges())


def search_run(entry, solver, restart, seed, budget):
    P.validate_entry(entry)
    if solver not in ("SA", "MH") or budget < PILOT_MAX + 2:
        raise ValueError("invalid solver/budget (budget must exceed the pilot cap + 1)")
    cs = chain_seed(seed, entry["target_id"], solver, restart)
    rng = np.random.default_rng(cs)
    G = P.graph_from_record(entry["graph"]); env = P.BankEnv(entry)
    if not nx.is_connected(G): raise ValueError("witness_v2 population requires a connected G0")
    S = dict(calls=0, proposals=0, valid=0, accepted=0, pilot_calls=0, n_up=0, n_up_acc=0, n_down=0, n_neutral=0,
             early_up=0, early_acc=0, late_up=0, late_acc=0, win=0, T0=float("nan"), Te=float("nan"),
             Tm=float("nan"), Te_pilot=float("nan"), cal={}, main_budget=0)
    hits = {b: None for b in P.BANDS}; hit_graphs = {}
    trace, restarts, recals = [], [], []
    st = {}

    def record(stop, error=None):
        best, best_r = st["best"], st["best_r"]
        rate = lambda a, n: (a / n) if n else float("nan")
        main_valid = S["valid"] - max(0, S["pilot_calls"] - 1)
        return dict(solver=solver, restart=restart, seed=seed, chain_seed=cs, target_id=entry["target_id"],
                    parent_digest=entry["entry_digest"], g0_sha1=entry["g0_sha1"], budget=budget,
                    pilot_up_min=PILOT_UP_MIN, pilot_max=PILOT_MAX,
                    oracle_calls=S["calls"], pilot_calls=S["pilot_calls"], proposals=S["proposals"],
                    valid_proposals=S["valid"], accepted_main=S["accepted"], uphill_main=S["n_up"],
                    uphill_accepted_main=S["n_up_acc"], downhill_main=S["n_down"], neutral_main=S["n_neutral"],
                    acc_rate_main=rate(S["accepted"], main_valid), uphill_acc_rate_main=rate(S["n_up_acc"], S["n_up"]),
                    uphill_acc_rate_first5pct=rate(S["early_acc"], S["early_up"]), uphill_n_first5pct=S["early_up"],
                    uphill_acc_rate_last5pct=rate(S["late_acc"], S["late_up"]), uphill_n_last5pct=S["late_up"],
                    window_calls=S["win"], T0=S["T0"], T_end=S["Te"], T_end_pilot=S["Te_pilot"], T_mh=S["Tm"],
                    schedule=("geometric_nonincreasing_restart_to_best_at_deciles" if solver == "SA"
                              else "constant_T_mh_calibrated_at_G0"),
                    calibration=S["cal"], restarts=restarts, recalibrations=recals, trace=trace, energy="W",
                    proposal_law="stage1.witness.proposal (symmetric uniform oriented edge pair, self-loops on "
                                 "invalid/disconnecting)", stop_reason=stop, error=error,
                    graph=P.graph_to_record(best), edge_list=edge_list(best), g_sha1=P.edge_sha1(best),
                    degree_seq=[best.degree(u) for u in entry["graph"]["nodes"]], connected=nx.is_connected(best),
                    residual=best_r.tolist(), W=P.score_res("W", best_r), best_path=st["best_path"],
                    first_hit=hits, hit_graphs=hit_graphs)

    def best_W(): return P.score_res("W", st["best_r"])

    def mark(H, rr, prop_idx, cand_path, phase):
        w = P.score_res("W", rr)
        for b in P.BANDS:
            if hits[b] is None and w <= BAND_U[b]:
                hits[b] = {"oracle_call": S["calls"], "proposal": prop_idx, "path_length": len(cand_path),
                           "phase": phase}
                hit_graphs[b] = {"graph": P.graph_to_record(H), "residual": rr.tolist(),
                                 "path": [list(map(int, s)) for s in cand_path]}

    def evaluate(H, phase):
        with P.ORACLE.phase(phase): rr = env.residuals(H)
        S["calls"] += 1
        return rr

    st.update(best=G.copy(), best_r=None, best_path=[])
    try:
        r = evaluate(G, "witness2_search")
        W = P.score_res("W", r); st["best_r"] = r.copy(); path = []
        mark(G, r, 0, [], "g0")
        limit = 100 * budget
        pilot = []
        while (sum(x > UP_EPS for x in pilot) < PILOT_UP_MIN and len(pilot) < PILOT_MAX and S["calls"] < budget
               and S["proposals"] < limit and best_W() > U_MIN):
            S["proposals"] += 1; item = proposal(G, rng)
            if item is None: continue
            sw, H = item; S["valid"] += 1
            rr = evaluate(H, "witness2_pilot"); W2 = P.score_res("W", rr); pilot.append(W2 - W)
            mark(H, rr, S["proposals"], [sw], "pilot")
            if W2 < best_W(): st.update(best=H.copy(), best_r=rr.copy(), best_path=[list(map(int, sw))])
        T0, Te, Tm, cal = calibrate(pilot)
        S.update(T0=T0, Te=Te, Te_pilot=Te, Tm=Tm, cal=cal, pilot_calls=S["calls"])
        main_budget = budget - S["pilot_calls"]; S["main_budget"] = main_budget
        win = max(1, int(round(WINDOW_FRAC * main_budget))); S["win"] = win
        trace_every = max(1, int(round(TRACE_FRAC * main_budget)))
        seg_at = sorted({j * main_budget // N_SEG for j in range(1, N_SEG)} - {0})
        seg = dict(k=0, T=T0)
        recent_up = []
        sa_T = lambda k: seg["T"] * (S["Te"] / seg["T"]) ** ((k - seg["k"]) / max(1, main_budget - 1 - seg["k"]))
        trace.append(dict(k=0, oracle_call=S["calls"], T=T0 if solver == "SA" else Tm, W=W, best_W=best_W()))
        nxt = 0
        while S["calls"] < budget and best_W() > U_MIN and S["proposals"] < limit:
            k = S["calls"] - S["pilot_calls"]
            if solver == "SA" and nxt < len(seg_at) and k >= seg_at[nxt]:
                nxt += 1
                T_now = sa_T(k)
                ev = dict(k=k, oracle_call=S["calls"], T_now=T_now, T_end_old=S["Te"], n_recent_up=len(recent_up))
                cand = solve_T(recent_up, ACC_END) if len(recent_up) >= RECAL_MIN else float("inf")
                S["Te"] = min(S["Te"], T_now, cand); ev["T_end_new"] = S["Te"]; recals.append(ev)
                seg.update(k=k, T=T_now)
                if P.score_res("W", r) > best_W() or path != st["best_path"]:
                    restarts.append(dict(k=k, oracle_call=S["calls"], W_from=float(W), W_to=best_W(),
                                         path_len_to=len(st["best_path"])))
                    G = st["best"].copy(); r = st["best_r"].copy(); W = best_W(); path = list(st["best_path"])
            S["proposals"] += 1; item = proposal(G, rng)
            if item is None: continue
            sw, H = item; S["valid"] += 1
            rr = evaluate(H, "witness2_search"); W2 = P.score_res("W", rr)
            cand_path = path + [list(map(int, sw))]
            mark(H, rr, S["proposals"], cand_path, "chain")
            if W2 < best_W(): st.update(best=H.copy(), best_r=rr.copy(), best_path=list(cand_path))
            T = Tm if solver == "MH" else sa_T(k)
            dW = W2 - W
            if dW > UP_EPS:
                acc = math.log(max(float(rng.random()), np.finfo(float).tiny)) < -dW / T
                S["n_up"] += 1; S["n_up_acc"] += int(acc)
                recent_up.append(dW)
                if len(recent_up) > RECAL_WINDOW: del recent_up[0]
                if k < win: S["early_up"] += 1; S["early_acc"] += int(acc)
                if k >= main_budget - win: S["late_up"] += 1; S["late_acc"] += int(acc)
            else:
                acc = True
                if dW < -UP_EPS: S["n_down"] += 1
                else: S["n_neutral"] += 1
            if acc:
                G = H; r = rr; W = W2; path = cand_path; S["accepted"] += 1
            if (k + 1) % trace_every == 0:
                trace.append(dict(k=k + 1, oracle_call=S["calls"], T=T, W=float(W), best_W=best_W()))
        trace.append(dict(k=S["calls"] - S["pilot_calls"], oracle_call=S["calls"], T=float("nan"), W=float(W),
                          best_W=best_W()))
    except Exception as exc:
        if st.get("best_r") is None: raise
        raise RunAborted(record("aborted", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"), exc)
    stop = "tight_hit" if best_W() <= U_MIN else ("oracle_budget" if S["calls"] >= budget else "proposal_limit")
    return record(stop)


def rescore(entry, rec, expected_budget=None):
    P.validate_entry(entry)
    if rec["parent_digest"] != entry["entry_digest"] or rec["g0_sha1"] != entry["g0_sha1"]:
        raise ValueError("parent mismatch")
    if rec["target_id"] != entry["target_id"] or rec["seed"] != entry["seed"]: raise ValueError("attribution mismatch")
    if rec["chain_seed"] != chain_seed(rec["seed"], rec["target_id"], rec["solver"], rec["restart"]):
        raise ValueError("chain seed mismatch")
    B = rec["budget"]
    if expected_budget is not None and B != expected_budget: raise ValueError("budget differs from run config")
    if not (1 <= rec["oracle_calls"] <= B) or rec["oracle_calls"] != rec["valid_proposals"] + 1 \
            or rec["valid_proposals"] > rec["proposals"] or rec["pilot_calls"] > rec["oracle_calls"] \
            or rec["pilot_calls"] > PILOT_MAX + 1:
        raise ValueError("counter inconsistency")
    if rec["stop_reason"] not in ("tight_hit", "oracle_budget", "proposal_limit"): raise ValueError("bad stop reason")
    env = P.BankEnv(entry)
    items = [(rec, rec["best_path"], None)] + [(v, v["path"], b) for b, v in rec["hit_graphs"].items()]
    for item, path, band in items:
        G = P.graph_from_record(item["graph"]); proof = replay(entry, path)
        if P.edge_sha1(G) != P.edge_sha1(proof): raise ValueError("graph/path mismatch")
        if [G.degree(u) for u in entry["graph"]["nodes"]] != entry["degree_seq"]: raise ValueError("degree mismatch")
        if not nx.is_connected(G): raise ValueError("witness disconnected")
        with P.ORACLE.phase("witness2_rescore"): r = env.residuals(G)
        if not np.allclose(r, item["residual"], rtol=0, atol=1e-6): raise ValueError("residual mismatch")
        if band is not None and P.score_res("W", r) > BAND_U[band]: raise ValueError(f"false first hit {band}")
    G = P.graph_from_record(rec["graph"])
    if rec["edge_list"] != edge_list(G) or rec["g_sha1"] != P.edge_sha1(G): raise ValueError("edge list mismatch")
    if abs(rec["W"] - P.score_res("W", rec["residual"])) > 1e-9: raise ValueError("stored W mismatch")
    if set(rec["hit_graphs"]) != {b for b, v in rec["first_hit"].items() if v is not None}:
        raise ValueError("first-hit graph set mismatch")
    for b, h in rec["first_hit"].items():
        if h is None: continue
        if not (1 <= h["oracle_call"] <= rec["oracle_calls"]) or h["path_length"] != len(rec["hit_graphs"][b]["path"]):
            raise ValueError(f"first-hit {b} metadata inconsistent")
    return True


def rescore_counted(entry, rec, budget):
    o0 = P.ORACLE.total
    rescore(entry, rec, budget)
    return P.ORACLE.total - o0


def population(entries, sample_count, seed):
    rows, eligible = [], []
    for i, e in enumerate(entries):
        P.validate_entry(e)
        conn = nx.is_connected(P.graph_from_record(e["graph"]))
        if bool(e["connected"]) != conn: raise ValueError(f"bank 'connected' flag disagrees with G0 (tid {e['target_id']})")
        if conn: eligible.append(i)
        rows.append(dict(seed=seed, target_id=e["target_id"], connected=int(conn), eligible=int(conn),
                         exclusion_reason="" if conn else "disconnected_G0", parent_digest=e["entry_digest"]))
    if not 1 <= sample_count <= len(eligible): raise ValueError("sample_count exceeds connected population")
    rng = np.random.default_rng(P._ss_int(seed, POP_SALT))
    picked = sorted(int(eligible[j]) for j in rng.choice(len(eligible), sample_count, replace=False))
    for i, row in enumerate(rows):
        row.update(selected=int(i in picked), population_n=len(eligible), sample_n=sample_count,
                   inclusion_probability=(sample_count / len(eligible)) if row["eligible"] else 0.0)
    return picked, rows


GREEDY_SOURCES = {"greedyW_K6_matched": "results/mlj_s1_r_mlj_s1_matched_greedy_W_k6_seed{s}_targets.csv",
                  "greedy_wl1_K8_b1": "results/mlj_s1_r_mlj_s1_b1_greedy_seed{s}_targets.csv"}


def greedy_info(seed):
    out, digests = {}, {}
    for arm, fmt in GREEDY_SOURCES.items():
        p = Path(fmt.format(s=seed))
        if not p.exists(): digests[arm] = None; continue
        digests[arm] = {"path": str(p), "sha256": P.file_sha256(p)}
        df = pd.read_csv(p)
        for _, row in df.iterrows():
            hit = [b for b in P.BANDS if f"hit_{b}" in row and int(row[f"hit_{b}"]) >= 0]
            out.setdefault(int(row["target_id"]), {})[arm] = dict(
                W_min=float(row["W_min"]), tightest_u=min((BAND_U[b] for b in hit), default=float("nan")),
                oracle_total=int(row["oracle_total"]), g0_sha1=row["g0_sha1"])
    return out, digests


def tightest(hits):
    return min((BAND_U[b] for b, v in hits.items() if v is not None), default=float("nan"))


def check_schema(bundle_path, kind):
    b = validate_bundle(bundle_path, kind)
    tables = set(json.loads((Path(bundle_path).parent / b["manifest"]).read_text()).get("tables", []))
    if not REQUIRED_TABLES[kind] <= tables:
        raise ValueError(f"{bundle_path}: missing required tables {REQUIRED_TABLES[kind] - tables}")
    return b


def save_failure(prefix, tid, solver, restart, payload):
    p = Path(f"{prefix}_failure_t{tid}_{solver}{restart}.json")
    P.atomic_write_text(p, json.dumps(payload, default=str))
    print(f"[witness2] FAILURE state saved to {p}", flush=True)


def run(entries, seed, prefix, sample_count, budget):
    prefix = Path(prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    picked, reg = population(entries, sample_count, seed)
    config = dict(seed=seed, n_targets=len(entries), sample_count=sample_count, per_run_budget=budget,
                  pilot_up_min=PILOT_UP_MIN, pilot_max=PILOT_MAX,
                  runs=[list(x) for x in RUNS], chain_salts=CHAIN_SALT, population_salt=POP_SALT,
                  acc_targets=dict(T0=ACC_T0, T_end=ACC_END, T_mh=ACC_MH), uphill_eps=UP_EPS, energy="W",
                  sa_segments=dict(segments=N_SEG, restart_to_best=True, recal_window=RECAL_WINDOW,
                                   recal_min=RECAL_MIN, temperature="non-increasing"),
                  chains="3 independent SA (restarts 0,1,2); MH dropped after local re-check",
                  fallback_dW=FALLBACK_DW,
                  budget_definition="1 (G0) + pilot + post-pilot valid proposals; inline rescore outside",
                  population_rule=POPULATION_RULE, schedule_rule=SCHEDULE_RULE, selected_target_ids=
                  [entries[i]["target_id"] for i in picked], wrapper=WRAPPER, wrapper_sha256=WRAPPER_SHA256,
                  bank=P.bank_digests(entries))
    done = preflight(prefix, KIND, config)
    if done:
        check_schema(done, KIND); return done
    ident = fingerprint(kind=KIND, config=config)
    part_path = Path(str(prefix) + "_partial.json")
    partial = {}
    if part_path.exists():
        try:
            pj = json.loads(part_path.read_text())
            if pj.get("fingerprint") == ident: partial = pj.get("runs", {})
        except (OSError, json.JSONDecodeError):
            partial = {}
    tm = P.Timer(); records, run_rows, band_rows, strata = [], [], [], []
    gi, gdig = greedy_info(seed)
    gcmp = []
    sel = {entries[i]["target_id"] for i in picked}
    for i in picked:
        e = entries[i]; runs = []
        for solver, restart in RUNS:
            key = f"{e['target_id']}/{solver}/{restart}"
            rec = partial.get(key)
            if rec is not None:
                try:
                    rec["rescore_oracle_calls_resume"] = rescore_counted(e, rec, budget); rec["resumed"] = 1
                except Exception:
                    rec = None
            if rec is None:
                t = P.Timer()
                try:
                    rec = search_run(e, solver, restart, seed, budget)
                except RunAborted as ab:
                    save_failure(prefix, e["target_id"], solver, restart, {"stage": "search", "record": ab.partial})
                    raise ab.cause
                except Exception as exc:
                    save_failure(prefix, e["target_id"], solver, restart,
                                 {"stage": "search_setup", "error": repr(exc), "traceback": traceback.format_exc()})
                    raise
                rec["timing"] = t.read(); rec["resumed"] = 0
                try:
                    rec["rescore_oracle_calls"] = rescore_counted(e, rec, budget)
                except Exception as exc:
                    save_failure(prefix, e["target_id"], solver, restart,
                                 {"stage": "inline_rescore", "error": repr(exc), "traceback": traceback.format_exc(),
                                  "record": rec})
                    raise
                partial[key] = rec
                P.atomic_write_text(part_path, json.dumps({"fingerprint": ident, "runs": partial}))
            runs.append(rec); records.append(rec)
            c = rec["calibration"]
            tr = rec["trace"]
            def w_at(frac):
                kk = frac * (rec["budget"] - rec["pilot_calls"])
                pts = [x for x in tr if x["k"] <= kk]
                return pts[-1]["W"] if pts else float("nan")
            run_rows.append(dict(seed=seed, target_id=e["target_id"], solver=solver, restart=restart,
                                 oracle_calls=rec["oracle_calls"], pilot_calls=rec["pilot_calls"],
                                 rescore_oracle_calls=rec.get("rescore_oracle_calls", -1),
                                 resumed=rec.get("resumed", 0),
                                 proposals=rec["proposals"], stop_reason=rec["stop_reason"], W_best=rec["W"],
                                 W0=tr[0]["W"], W_chain_25pct=w_at(.25), W_chain_50pct=w_at(.5),
                                 W_chain_final=tr[-1]["W"], tightest_u=tightest(rec["first_hit"]),
                                 best_path_len=len(rec["best_path"]),
                                 best_from_pilot=int(len(rec["best_path"]) <= 1 and rec["W"] < tr[0]["W"]),
                                 n_restarts=len(rec["restarts"]),
                                 T0=rec["T0"], T_end=rec["T_end"], T_end_pilot=rec["T_end_pilot"], T_mh=rec["T_mh"],
                                 acc_rate_main=rec["acc_rate_main"], uphill_acc_rate_main=rec["uphill_acc_rate_main"],
                                 uphill_acc_first5pct=rec["uphill_acc_rate_first5pct"],
                                 uphill_acc_last5pct=rec["uphill_acc_rate_last5pct"], **c,
                                 **{"run_" + k: v for k, v in rec["timing"].items()}))
            print(f"[witness2] seed {seed} tid {e['target_id']} {solver}{restart}: W0={tr[0]['W']:.4f} "
                  f"W_best={rec['W']:.4f} calls={rec['oracle_calls']} stop={rec['stop_reason']} "
                  f"restarts={len(rec['restarts'])} resumed={rec.get('resumed', 0)}", flush=True)
        for b in P.BANDS:
            hit = [rr for rr in runs if rr["first_hit"][b] is not None]
            band_rows.append(dict(seed=seed, target_id=e["target_id"], band=b, u=BAND_U[b], witness=int(bool(hit)),
                                  n_runs_hit=len(hit), min_first_hit_call=min((rr["first_hit"][b]["oracle_call"]
                                                                               for rr in hit), default=-1)))
        for cert in cert_rows(seed, e["target_id"], e["target"], P.TolProfile(), "validated_parent_bank"):
            hit = [rr for rr in runs if rr["first_hit"][cert["band"]] is not None]
            if hit and cert["fire_strong"]:
                save_failure(prefix, e["target_id"], "CERT", 0, {"stage": "certificate_conflict", "cert": cert,
                                                                 "witness_runs": hit})
                raise ValueError("Certificate and witness conflict: integrity failure")
        wt = min((tightest(rr["first_hit"]) for rr in runs), key=lambda x: (math.isnan(x), x))
        g = gi.get(int(e["target_id"]), {})
        row = dict(seed=seed, target_id=e["target_id"], comparison="different-budget context, NOT matched",
                   witness_tightest_u=wt, witness_W_best=min(rr["W"] for rr in runs),
                   witness_oracle_used=sum(rr["oracle_calls"] for rr in runs), witness_oracle_budget=len(RUNS) * budget)
        for arm in GREEDY_SOURCES:
            info = g.get(arm)
            if info and info["g0_sha1"] != e["g0_sha1"]: info = None
            gu = info["tightest_u"] if info else float("nan")
            row.update({f"{arm}_tightest_u": gu, f"{arm}_W_min": info["W_min"] if info else float("nan"),
                        f"{arm}_oracle_used": info["oracle_total"] if info else -1,
                        f"{arm}_vs_witness": ("na" if not info else "neither" if math.isnan(gu) and math.isnan(wt)
                                              else "greedy_tighter" if math.isnan(wt) or (not math.isnan(gu) and gu < wt)
                                              else "equal" if gu == wt else "witness_tighter")})
        gcmp.append(row)
    wit = {(r["target_id"], r["band"]): r["witness"] for r in band_rows}
    for e, rg in zip(entries, reg):
        if not rg["eligible"]: continue
        for cert in cert_rows(seed, e["target_id"], e["target"], P.TolProfile(), "validated_parent_bank"):
            feas = bool(wit.get((e["target_id"], cert["band"]), 0)); inf = bool(cert["fire_strong"])
            strata.append({**cert, "sampled": int(e["target_id"] in sel),
                           "stratum": "CERT-INF" if inf else ("WITNESS-FEAS" if feas else "UNKNOWN"),
                           "population_n": rg["population_n"], "sample_n": sample_count,
                           "inclusion_probability": rg["inclusion_probability"]})
    data = Path(str(prefix) + "_witness.json")
    P.atomic_write_text(data, json.dumps(records))
    bp = write_artifacts(prefix, KIND, config,
                         {"registry": pd.DataFrame(reg), "runs": pd.DataFrame(run_rows),
                          "bands": pd.DataFrame(band_rows), "greedy_cmp": pd.DataFrame(gcmp),
                          "strata": pd.DataFrame(strata),
                          "timing": pd.DataFrame([dict(phase="witness2_search_and_inline_rescore", **tm.read())])},
                         extra_files=[data],
                         metadata={"bank": P.bank_digests(entries), "greedy_sources": gdig,
                                   "greedy_cmp_scope": "different-budget context (greedy 421-541 calls at T=60 vs "
                                                       "witness up to 3 x per_run_budget); not a matched comparison",
                                   "wrapper": WRAPPER, "wrapper_sha256": WRAPPER_SHA256,
                                   "scope": "existence in the connectivity-preserving swap space from stored G0; "
                                            "not a T=60 reachability claim; witness strata conditional on sampled "
                                            "solver coverage of the connected-G0 population"})
    check_schema(bp, KIND)
    if part_path.exists(): part_path.unlink()
    return bp


def rescore_file(path, entries, prefix):
    src = Path(path)
    wb = Path(str(src)[:-len("_witness.json")] + "_bundle.json")
    b = check_schema(wb, KIND)
    cfg = json.loads((wb.parent / b["manifest"]).read_text())["config"]
    records = json.loads(src.read_text()); parents = {e["entry_digest"]: e for e in entries}
    expected = {(t, s, r) for t in cfg["selected_target_ids"] for s, r in cfg["runs"]}
    got = {(r["target_id"], r["solver"], r["restart"]) for r in records}
    if got != expected or len(records) != len(expected): raise ValueError("witness records do not match the run plan")
    tm = P.Timer(); rows = []
    for r in records:
        if r["parent_digest"] not in parents: raise ValueError("rescore parent absent")
        n = rescore_counted(parents[r["parent_digest"]], r, cfg["per_run_budget"])
        rows.append(dict(target_id=r["target_id"], solver=r["solver"], restart=r["restart"], W=r["W"],
                         n_first_hits=len(r["hit_graphs"]), rescore_oracle_calls=n, verified_graph_residual=1,
                         metadata_consistent=1, first_hit_replay_proven=0, parent_digest=r["parent_digest"]))
    config = {"source_sha256": P.file_sha256(src), "source_bundle_sha256": P.file_sha256(wb),
              "wrapper": WRAPPER, "wrapper_sha256": WRAPPER_SHA256}
    done = preflight(prefix, KIND_RESCORE, config)
    if done:
        check_schema(done, KIND_RESCORE); return done
    bp = write_artifacts(prefix, KIND_RESCORE, config,
                         {"rescore": pd.DataFrame(rows), "timing": pd.DataFrame([dict(phase="witness2_rescore",
                                                                                      **tm.read())])},
                         extra_files=[src, wb], metadata={"bank": P.bank_digests(entries)})
    check_schema(bp, KIND_RESCORE)
    return bp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--sample-count", type=int, default=5); ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--bank-dir", required=True); ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--rescore-file")
    a = ap.parse_args()
    name = Path(a.out_prefix).name
    if "_r_" not in name or not ("witness2" in name or "smoke" in name):
        ap.error("out-prefix must contain '_r_' and 'witness2' (or 'smoke')")
    entries = P.load_bank(a.seed, "eval", a.n_targets, a.bank_dir, build_if_missing=False)
    if a.rescore_file:
        rescore_file(a.rescore_file, entries, a.out_prefix)
    else:
        run(entries, a.seed, a.out_prefix, a.sample_count, a.budget)


if __name__ == "__main__":
    main()
