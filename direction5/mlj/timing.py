"""
mlj/timing.py — S0-5 cost measurement (plan §3 S0-5): run unified methods on ONE dev seed (9000) through
run_unified.run_one and collect per-phase (warm start = bank load/build, train, eval) wall time, process CPU time
and oracle calls. The per-(seed,method) runs write their own *_timing.csv; this script launches them (one method
per job for parallel queueing) and aggregates. Default budget = full unified setting (300 ep, 12 train / 20 eval
targets, T=60); --tiny for a quick check. Only the --smoke / --tiny paths were exercised during Stage-0 coding.

Outputs: results/mlj_uni_<tag>_seed9000_<label>{,_targets,_traj,_timing}.csv (per method, via run_unified)
         results/mlj_s05_<tag>_timing_table.csv + _timing_missing.csv + _timing_table.md + _timing_bundle.json
         (--aggregate; aggregate fingerprint + attempt id on every row; status COMPLETE / PARTIAL; exit 1
         when no method succeeded). Per phase: warm_build (shared, from bank metadata, counted once), bank_load,
         train_original (immutable checkpoint metadata), checkpoint_load, eval — "this run" and "method total" columns.
Usage (from direction5/):
  python mlj/timing.py --method greedy --tag r_mlj_s05          # one job per method
  python mlj/timing.py --aggregate --tag r_mlj_s05
  python mlj/timing.py --smoke
"""
from __future__ import annotations

import argparse, glob, json, logging, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlj import protocol as P            # noqa: E402
from mlj import run_unified as RU        # noqa: E402

import pandas as pd                      # noqa: E402

log = logging.getLogger("mlj.s05")
DEV_SEED = 9000
TINY = dict(T=5, episodes=3, train_targets=2, eval_targets=2, value_depth=1, value_b=2, value_kexpand=3,
            value_rollouts=2, value_rollout_len=2)


def make_args(method, tag, tiny, oracle, bank_dir=None, force=False):
    b = RU.build_parser().parse_args([])
    kv = {"seed": DEV_SEED, "method": method, "tag": tag, "oracle": oracle, "bank_dir": bank_dir, "force_eval": force,
          "smoke": tag.startswith(P.TAG_PREFIX + "smoke")}
    if tiny:
        kv.update(TINY)
        if method == "beam":
            kv["K"] = 3
    for k, v in kv.items():
        setattr(b, k, v)
    return RU.finalize_args(b)


def run_method(method, tag, tiny, oracle, bank_dir=None, force=False):
    return RU.run_one(make_args(method, tag, tiny, oracle, bank_dir, force))


def aggregate(tag, expected=None, oracle="dense", bank_dir=None, tiny=False):
    """R2-M01: the expected set is EXACT (label, run fingerprint) pairs recomputed from the configuration that the
    timing jobs use (same tiny/full setting). A label counts only if its completion bundle is complete with that
    fingerprint AND its timing/final rows carry the same fingerprint, the current CODE_VERSION and ORACLE_ID.
    Anything else is listed with a reason. The shared bank cost comes from validated entries (load_bank), counted
    once per entry digest. Status: COMPLETE / PARTIAL / EMPTY (EMPTY -> caller exits 1)."""
    expected = list(expected or RU.METHODS)
    ok_rows, bad, bank, inputs = [], [], {}, []
    for m in expected:
        a = make_args(m, tag, tiny, oracle, bank_dir); a.no_build = True
        try:
            pl = RU.plan_run(a)
        except Exception as e:
            bad.append({"method": m, "label": "", "reason": f"cannot plan run (bank?): {e!r}"[:200]}); continue
        for e in pl["eval_entries"] + pl["train_entries"]:
            bank[e["entry_digest"]] = e
        st, _b = P.bundle_status(pl["bundle"], pl["rfp"], RU.EXP, RU.required_for(a, pl))   # same required set (R4-M01)
        inputs.append([m, pl["label"], pl["rfp"], st, P.file_sha256(pl["bundle"]) if pl["bundle"].exists() else ""])
        if st != "complete":
            bad.append({"method": m, "label": pl["label"], "run_fingerprint": pl["rfp"], "reason": f"bundle {st}"}); continue
        tdf = pd.read_csv(pl["timing"]); fdf = pd.read_csv(pl["final"])
        why = []
        for nm, df in (("timing", tdf), ("final", fdf)):
            if set(df["fingerprint"].astype(str)) != {pl["rfp"]}:
                why.append(f"{nm} fingerprint mismatch")
            if set(df["CODE_VERSION"].astype(str)) != {P.code_version()}:
                why.append(f"{nm} CODE_VERSION mismatch")
            if set(df["ORACLE_ID"].astype(str)) != {P.oracle_id()}:
                why.append(f"{nm} ORACLE_ID mismatch")
        if why:
            bad.append({"method": m, "label": pl["label"], "run_fingerprint": pl["rfp"], "reason": "; ".join(why)})
            continue
        r = {"label": pl["label"], "method": m, "fingerprint": pl["rfp"]}
        for ph, x in tdf[tdf.shared == 0].set_index("phase").iterrows():
            for c in ("wall_s", "cpu_s", "oracle_calls"):
                r[f"{ph}_{c}_this_run"] = x[f"{c}_this_run"]; r[f"{ph}_{c}_method_total"] = x[f"{c}_method_total"]
        g = tdf[tdf.shared == 0]
        r["method_total_wall_s"] = float(g["wall_s_method_total"].sum())
        r["method_total_cpu_s"] = float(g["cpu_s_method_total"].sum())
        r["method_total_oracle_calls"] = int(g["oracle_calls_method_total"].sum())
        ok_rows.append(r)
    piv = pd.DataFrame(ok_rows); badf = pd.DataFrame(bad)
    done = {r["method"] for r in ok_rows}
    status = "EMPTY" if not done else ("COMPLETE" if not bad else "PARTIAL")
    wb = RU.warm_build_cost(list(bank.values()))
    sessions = []
    for split in ("eval", "train"):
        p = P.bank_file(DEV_SEED, split, bank_dir)
        if p.exists():
            sessions += json.loads(p.read_text()).get("meta", {}).get("build_sessions", [])
    head = (f"# S0-5 timing ({tag}, dev seed {DEV_SEED}) — status **{status}**\n\n"
            f"- expected ({len(expected)}): exact (label, fingerprint) pairs of {expected} ({'tiny' if tiny else 'full'} config)\n"
            f"- succeeded ({len(done)}): {sorted(done)}\n- missing / mismatched ({len(bad)}): see table below\n"
            f"- shared G0-bank build (counted ONCE over {len(bank)} validated entries; warm start + G0 metrics + target "
            f"draw): {wb}\n- bank build sessions (incl. retries; operational, not per-entry cost): {sessions}\n"
            f"- method_total = train_original + eval (bank_load / checkpoint_load are this-run overheads)\n"
            f"- CODE_VERSION {P.code_version()} · ORACLE_ID {P.oracle_id()}\n\n")
    # R3-N01: the aggregate itself has a fingerprint (expected pairs + input bundle ids + status), an attempt id and
    # a completion bundle; every row (incl. missing rows) is stamped.
    afp = P.fingerprint(expected=inputs, tiny=tiny, code=P.code_version(), oracle_id=P.oracle_id(), status=status)
    head = head.replace("\n\n", f"\n- aggregate fingerprint {afp} · attempt {P.ATTEMPT_ID}\n\n", 1)
    out = piv.assign(status=status) if len(piv) else pd.DataFrame([{"status": status}])
    f_tab, f_mis, f_md = (P.RES / f"mlj_s05_{tag}_timing_table.csv", P.RES / f"mlj_s05_{tag}_timing_missing.csv",
                          P.RES / f"mlj_s05_{tag}_timing_table.md")
    P.atomic_to_csv(P.stamp(out, afp), f_tab)
    P.atomic_to_csv(P.stamp(badf if len(badf) else pd.DataFrame(columns=["method", "label", "run_fingerprint", "reason"]),
                            afp), f_mis)
    P.atomic_write_text(f_md, head + (piv.to_markdown(index=False) if len(piv) else "(no results)")
                        + "\n\n## missing / mismatched\n\n" + (badf.to_markdown(index=False) if len(badf) else "(none)") + "\n")
    P.write_bundle(P.RES / f"mlj_s05_{tag}_timing_bundle.json", afp, [f_tab, f_mis, f_md],
                   {"status": status, "inputs": inputs}, kind="mlj_s05")
    print(head); print(piv.to_string(index=False) if len(piv) else "(no results)")
    if len(badf):
        print(badf.to_string(index=False))
    return piv, status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", type=str, default=None, choices=RU.METHODS)
    ap.add_argument("--methods", type=str, nargs="+", default=None)
    ap.add_argument("--tag", type=str, default="r_mlj_s05")
    ap.add_argument("--oracle", type=str, default="dense", choices=P.ORACLE_CHOICES)
    ap.add_argument("--tiny", action="store_true"); ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--expected", type=str, nargs="+", default=None, help="methods expected by --aggregate (default all)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    P.setup_logging()
    if a.smoke:
        a.tag, a.tiny = "r_mlj_smoke_s05", True
        a.bank_dir = a.bank_dir or str(P.RES / "g0bank_r_mlj_smoke")
        a.methods = a.methods or ["random", "greedy", "beam", "bc", "value_none"]
    P.check_tag(a.tag, smoke=a.smoke)
    if a.aggregate and not a.smoke:
        _piv, status = aggregate(a.tag, a.expected, a.oracle, a.bank_dir, a.tiny)
        sys.exit(1 if status == "EMPTY" else 0)
    methods = [a.method] if a.method else (a.methods or RU.METHODS)
    for m in methods:
        run_method(m, a.tag, a.tiny, a.oracle, a.bank_dir, a.force)
    if a.smoke:
        piv, status = aggregate(a.tag, methods, a.oracle, a.bank_dir, True)
        assert status == "COMPLETE" and len(piv) == len(methods) and "train_original_cpu_s_method_total" in piv.columns
        _p2, st2 = aggregate(a.tag, methods + ["scst"], a.oracle, a.bank_dir, True)
        assert st2 == "PARTIAL", st2
        _p3, st3 = aggregate("r_mlj_smoke_none", None, a.oracle, a.bank_dir, True)
        assert st3 == "EMPTY", st3
        # R2-M01: a timing file whose fingerprint differs from its final/bundle is NOT counted
        pl = RU.plan_run(make_args("random", a.tag, True, a.oracle, a.bank_dir))
        t = pd.read_csv(pl["timing"]); t["fingerprint"] = "other"; P.atomic_to_csv(t, pl["timing"])
        _p4, st4 = aggregate(a.tag, methods, a.oracle, a.bank_dir, True)
        assert st4 == "PARTIAL" and "random" not in set(_p4["method"]), st4
        # Codex R4-M01 injection: trim an input bundle's map to timing+final and delete traj -> not COMPLETE
        pl2 = RU.plan_run(make_args("greedy", a.tag, True, a.oracle, a.bank_dir))
        bj = json.loads(pl2["bundle"].read_text())
        keep = {k: v for k, v in bj["files"].items() if k.endswith(("_timing.csv", "reject.csv"))}
        bj["files"] = keep; pl2["bundle"].write_text(json.dumps(bj)); Path(str(pl2["pre"]) + "_traj.csv").unlink()
        _p5, st5 = aggregate(a.tag, methods, a.oracle, a.bank_dir, True)
        assert st5 != "COMPLETE" and "greedy" not in set(_p5["method"]), st5
        log.info("SMOKE OK (COMPLETE / PARTIAL / EMPTY / fingerprint-mismatch / trimmed-map verified)")


if __name__ == "__main__":
    main()
