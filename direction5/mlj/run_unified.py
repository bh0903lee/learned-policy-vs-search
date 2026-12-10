"""
mlj/run_unified.py — run ONE (seed, method) of the unified method set on the S0-1 harness (plan §3 S0-1, §4 B1/A1).

Granularity: one process = one (seed, method-label) so jobs parallelise. Completion = a COMPLETE bundle
(<prefix>_bundle.json: kind, schema, required files with sha256, same run fingerprint, same selected model id); only
then is the run skipped. Another fingerprint is refused; --force-eval re-evaluates, --retrain retrains. Training reuses the LEGACY trainers unchanged (exp_d5_13 settings), started from the banked
train G0s (--train-g0 bank) and with explicit seeding before every trainer (--trainer-seeding fixed). Evaluation
uses protocol.rollout on the banked eval G0s with the chosen connectivity rule / candidate law / score / K.

Methods: random, greedy, beam, bc, dagger, value_none, value_fiedler, scst, ppo, reinforce
Label   : <method>[-<score>][-K<K>]-<conn>[-rng<rng>][-eps<name>]   (score for greedy/beam; K for greedy/value/beam)

Outputs (direction5/results/, tag must start with r_mlj_):
  mlj_uni_<tag>_seed<S>_<label>.csv          per-band sat rate (completion is the bundle, not this file)
  mlj_uni_<tag>_seed<S>_<label>_bundle.json  completion bundle (written last)
  mlj_uni_<tag>_seed<S>_<label>_targets.csv  per-target: G0 hash, first-hit step per band, oracle calls, rejections, wall/CPU
  mlj_uni_<tag>_seed<S>_<label>_traj.csv     per-step: chosen swap, 5 metrics, 5 residuals, W, oracle calls, rejections
  mlj_uni_<tag>_seed<S>_<label>_timing.csv   per phase (warm/train/eval): wall, CPU, oracle calls
  manifests/mlj_uni_<tag>_seed<S>_<label>.json   (never overwritten)
  checkpoints/mlj_uni_<ckpt-tag>_seed<S>_<method>.pt (learned methods; reused when meta matches)

Examples (from direction5/):
  python mlj/run_unified.py --seed 0 --method greedy --score W --K 6 --conn reject --tag r_mlj_b1
  python mlj/run_unified.py --seed 0 --method value_fiedler --K 8 --ckpt-tag r_mlj_b1 --tag r_mlj_a1   # frozen model, K=8
  python mlj/run_unified.py --smoke
"""
from __future__ import annotations

import argparse, contextlib, dataclasses, json, logging, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlj import protocol as P            # noqa: E402  (sets sys.path for legacy modules)

import numpy as np, pandas as pd, torch  # noqa: E402
import d0_common as d0                   # noqa: E402
import d4_tightband as TB                # noqa: E402
import exp_d5_4_value_policy as VAL      # noqa: E402
import exp_d5_7_scst_policy as SCST      # noqa: E402
import exp_d4_1_dagger as DAG            # noqa: E402
import exp_d5_13_unified_benchmark as U  # noqa: E402

log = logging.getLogger("mlj.uni")
EXP = "mlj_uni"
METHODS = ["random", "greedy", "beam", "bc", "dagger", "value_none", "value_fiedler", "scst", "ppo", "reinforce"]
LEARNED = ("bc", "dagger", "scst", "ppo", "reinforce")
VALUE = ("value_none", "value_fiedler")
DEFAULT_K = {"greedy": 8, "value_none": 6, "value_fiedler": 6, "beam": 6}   # unified: greedy_k=8, value_k=6, k_expand=6


def make_label(a):
    m = a.method
    lab = m
    if m in ("greedy", "beam"):
        lab += f"-{a.score}"
    if m in DEFAULT_K:
        lab += f"-K{a.K}"
    lab += f"-{a.conn}"
    if a.rng != ("legacy" if a.conn == "legacy" else "seeded"):
        lab += f"-rng{a.rng}"
    if a.eps:   # name + hash of the actual vector (two unnamed profiles never share a file name)
        lab += f"-eps{P.TolProfile.parse(a.eps_name, a.eps).short_id}"
    if a.oracle != "dense":
        lab += f"-or{a.oracle}"
    return lab


def train_meta(a):
    """Everything that determines a trained model (checkpoint reuse requires equality of train_fingerprint)."""
    return dict(method=a.method, episodes=a.episodes, train_targets=a.train_targets, T=a.T, expert_k=a.expert_k,
                train_band=P.TRAIN_BAND, train_g0=a.train_g0, trainer_seeding=a.trainer_seeding,
                value_depth=a.value_depth, value_b=a.value_b, value_kexpand=a.value_kexpand,
                value_rollouts=a.value_rollouts, value_rollout_len=a.value_rollout_len,
                value_collect_k=a.value_collect_k, oracle=a.oracle, seed=a.seed)


def train_fingerprint(a, cfg, train_entries):
    return P.fingerprint(train_meta=train_meta(a), model_cfg=dataclasses.asdict(cfg), code=P.code_version(),
                         oracle_id=P.oracle_id(), train_bank=P.bank_digests(train_entries))


NON_SEMANTIC = {"force", "force_eval", "retrain", "smoke", "bank_dir", "ckpt_tag", "tag", "no_build"}


def run_fingerprint(a, label, eval_entries, train_fp):
    cfg = {k: v for k, v in sorted(vars(a).items()) if k not in NON_SEMANTIC}
    return P.fingerprint(run_config=cfg, label=label, code=P.code_version(), oracle_id=P.oracle_id(),
                         eval_bank=P.bank_digests(eval_entries), train_fp=train_fp)


def model_cfg(method, T):
    if method in LEARNED:
        cfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True)
    elif method in VALUE:
        cfg = d0.D0Config(encoder="gcn", pe=("fiedler" if method == "value_fiedler" else "none"))
    else:
        cfg = d0.D0Config(encoder="gcn", pe="none")
    cfg.T = T
    if method in ("ppo", "reinforce"):
        cfg.rl = method
    return cfg


def new_model(method, cfg):
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    if method in VALUE:
        return VAL.ValueNet(in_dim, cfg).to(P.DEV)
    return d0.D0Policy(in_dim, cfg).to(P.DEV)


def ckpt_file(ckpt_tag, seed, method):
    return P.CKPT / f"{EXP}_{ckpt_tag}_seed{seed}_{method}.pt"


def train(method, cfg, seed, train_entries, a):
    """Legacy trainers, exp_d5_13 arguments. Returns (model, extra_meta).
    G0 choice (bank | legacy warm start) is independent of instrumentation: both paths use the strict, counted oracle
    (BankEnv / InstrumentedSwapEnv). Oracle errors inside a trainer ABORT the job (failing graph dumped first)."""
    band = P.get_band(P.TRAIN_BAND)
    ttargets = [e["target"] for e in train_entries]
    ctx = P.bank_patched_swapenv(train_entries) if a.train_g0 == "bank" else P.instrumented_swapenv()
    fixed = a.trainer_seeding == "fixed"
    extra = {}
    with ctx, P.ORACLE.phase("train"):
        if method == "bc":
            if fixed: P.seed_everything(100 + seed)
            model = U.train_bc_offline(cfg, ttargets, a.episodes, 100 + seed, a.expert_k, a.T)
        elif method == "dagger":
            if fixed: P.seed_everything(100 + seed)
            model = DAG.train_dagger(cfg, ttargets, a.episodes, seed0=100 + seed, greedy_k=a.expert_k)
        elif method == "scst":
            if fixed: P.seed_everything(seed)
            model = SCST.train_scst(cfg, ttargets, band, a.episodes, seed)
        elif method in ("ppo", "reinforce"):
            if fixed: P.seed_everything(100 + seed)
            model = TB.train_band(cfg, ttargets, a.episodes, 100 + seed, band)
        elif method in VALUE:
            if fixed: P.seed_everything(seed)
            with P.ORACLE.phase("collect"):
                data = VAL.collect(band, ttargets, seed, cfg, depth=a.value_depth, b=a.value_b, k_expand=a.value_kexpand,
                                   rollouts=a.value_rollouts, rollout_len=a.value_rollout_len, value_k=a.value_collect_k)
            extra["pairs"] = len(data)
            extra["label_sat_frac_ge3"] = float(np.mean([d[2] >= 3.0 for d in data])) if data else float("nan")
            if fixed: P.seed_everything(seed)
            model = VAL.train_value(cfg, data, max(a.episodes * 4, 400), seed)
        else:
            raise ValueError(method)
    return model, extra


def get_model(method, cfg, seed, train_entries, a, tag):
    """Returns (model, info). info['train_cost'] = ORIGINAL training cost (immutable checkpoint metadata, audit B03);
    info['ckpt_load'] = this run's load cost when reused."""
    ck_tag = a.ckpt_tag or tag
    p = ckpt_file(ck_tag, seed, method)
    tfp = train_fingerprint(a, cfg, train_entries)
    if not a.retrain:
        tm = P.Timer()
        ck = P.load_or_quarantine(p, P.torch_load)
        if ck is not None:
            if ck.get("train_fingerprint") != tfp:
                raise SystemExit(f"checkpoint {p.name} has train_fingerprint {ck.get('train_fingerprint')} != {tfp} "
                                 f"(different training config / code / oracle / train bank). Use a new --tag or --retrain.\n"
                                 f"stored meta: {ck.get('train_meta')}\ncurrent meta: {train_meta(a)}")
            model = new_model(method, cfg); model.load_state_dict(ck["state_dict"]); model.eval()
            log.info(f"[ckpt] loaded {p.name}")
            return model, {"ckpt": p.name, "ckpt_path": str(p), "ckpt_loaded": True, "train_fingerprint": tfp,
                           "train_cost": ck["train_cost"], "ckpt_load": tm.read(), **ck.get("extra", {})}
    if a.ckpt_tag and a.ckpt_tag != tag:
        raise SystemExit(f"--ckpt-tag {a.ckpt_tag}: {p.name} not found / unusable")
    tm = P.Timer(); ph0 = dict(P.ORACLE.by_phase)
    model, extra = train(method, cfg, seed, train_entries, a)
    model.eval()
    cost = {**tm.read(), "oracle_by_phase": {k: v - ph0.get(k, 0) for k, v in P.ORACLE.by_phase.items()
                                             if v - ph0.get(k, 0)},
            "host": P.env_versions()["host"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    P.atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "method": method,
                         "cfg": dataclasses.asdict(cfg), "train_meta": train_meta(a), "train_fingerprint": tfp,
                         "train_cost": cost, "extra": extra, "seed": seed, "tag": ck_tag,
                         "CODE_VERSION": P.code_version(), "ORACLE_ID": P.oracle_id(),
                         "train_bank": P.bank_digests(train_entries), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, p)
    log.info(f"[ckpt] saved {p.name}")
    return model, {"ckpt": p.name, "ckpt_path": str(p), "ckpt_loaded": False, "train_fingerprint": tfp,
                   "train_cost": cost, **extra}


def warm_build_cost(entries):
    """One-time G0-bank build cost of the entries (bank metadata; SHARED across methods): warm start + G0 metric
    evaluation (build_*) + the entry's own target draw (target_cost.sample_*)."""
    tc = lambda e, k: e.get("target_cost", {}).get(k, e.get("target_cost", {}).get(k + "_share", 0))
    w = sum((e.get("build_wall_s") or 0) + tc(e, "sample_wall_s") for e in entries)
    c = sum((e.get("build_cpu_s") or 0) + tc(e, "sample_cpu_s") for e in entries)
    o = sum(e.get("build_oracle_calls", 0) + e.get("target_cost", {}).get("sample_oracle_calls", 0) for e in entries)
    return dict(wall_s=round(w, 3), cpu_s=round(c, 3), oracle_calls=int(o))


def _trow(phase, this=None, total=None, shared=False, **x):
    z = dict(wall_s=0.0, cpu_s=0.0, oracle_calls=0)
    this = {**z, **(this or {})}; total = {**z, **(total or {})}
    return {"phase": phase, "shared": int(shared),
            "wall_s_this_run": this["wall_s"], "cpu_s_this_run": this["cpu_s"], "oracle_calls_this_run": this["oracle_calls"],
            "wall_s_method_total": total["wall_s"], "cpu_s_method_total": total["cpu_s"],
            "oracle_calls_method_total": total["oracle_calls"], **x}


def plan_run(a):
    """Everything needed to identify a run WITHOUT running it: label, paths, validated bank entries, model cfg, train
    and run fingerprints. Used by run_one and by the timing aggregator (exact label + fingerprint, R2-M01)."""
    P.check_tag(a.tag, smoke=a.smoke)
    if a.K is None:
        a.K = DEFAULT_K.get(a.method)
    label = make_label(a)
    pre = P.out_prefix(EXP, a.tag, a.seed, label)
    P.set_oracle(a.oracle)
    prof = P.TolProfile.parse(a.eps_name, a.eps)
    tm = P.Timer(); o_bank0 = P.ORACLE.by_phase.get("bank", 0)
    bi = not getattr(a, "no_build", False)
    eval_entries = P.load_bank(a.seed, "eval", a.eval_targets, a.bank_dir, build_if_missing=bi)
    train_entries = (P.load_bank(a.seed, "train", a.train_targets, a.bank_dir, build_if_missing=bi)
                     if a.method in LEARNED + VALUE else [])
    t_bank = tm.read(); built_now = P.ORACLE.by_phase.get("bank", 0) - o_bank0
    cfg = model_cfg(a.method, a.T)
    tfp = train_fingerprint(a, cfg, train_entries) if a.method in LEARNED + VALUE else ""
    rfp = run_fingerprint(a, label, eval_entries, tfp)
    return dict(label=label, pre=pre, final=Path(str(pre) + ".csv"), bundle=Path(str(pre) + "_bundle.json"),
                timing=Path(str(pre) + "_timing.csv"), eval_entries=eval_entries, train_entries=train_entries,
                cfg=cfg, tfp=tfp, rfp=rfp, prof=prof, t_bank=t_bank, built_now=built_now)


def selected_ckpt(a):
    return ckpt_file(a.ckpt_tag or a.tag, a.seed, a.method) if a.method in LEARNED + VALUE else None


def required_for(a, pl):
    """Bundle-relative required files of this run (protocol.required_files, kind mlj_uni) — shared with timing.py."""
    return P.rel_names(pl["bundle"], P.required_files(EXP, pl["pre"], beam=(a.method == "beam"), ckpt=selected_ckpt(a)))


def run_one(a):
    """Idempotent per (seed, label): skips ONLY when the completion bundle is complete with the SAME run fingerprint
    (config + code + ORACLE_ID + bank digests + train fingerprint). Another fingerprint is refused; an incomplete
    bundle is regenerated. --force-eval and --retrain both bypass the skip (--retrain also retrains)."""
    P.setup_logging(P.LOGS / f"{EXP}_{a.tag}_seed{a.seed}_{make_label(finalize_k(a))}.log")
    pl = plan_run(a)
    label, pre, final, rfp, tfp, cfg, prof = pl["label"], pl["pre"], pl["final"], pl["rfp"], pl["tfp"], pl["cfg"], pl["prof"]
    eval_entries, train_entries = pl["eval_entries"], pl["train_entries"]
    # R3-M04: the selected checkpoint is part of completion: existence + train fingerprint + content sha256 (model id)
    model_id, ck_sel = "", None
    if a.method in LEARNED + VALUE:
        ck_sel = ckpt_file(a.ckpt_tag or a.tag, a.seed, a.method)
        if ck_sel.exists() and not a.retrain:
            blob = P.load_or_quarantine(ck_sel, P.torch_load)
            if blob is not None:
                if blob.get("train_fingerprint") != tfp:
                    raise SystemExit(f"selected checkpoint {ck_sel.name} has train_fingerprint "
                                     f"{blob.get('train_fingerprint')} != {tfp}: new --tag or --retrain")
                model_id = P.file_sha256(ck_sel)
        if a.ckpt_tag and a.ckpt_tag != a.tag and not model_id:
            raise SystemExit(f"--ckpt-tag {a.ckpt_tag}: selected checkpoint {ck_sel.name} is absent / unusable")
    req = required_for(a, pl)

    def same_model(b):
        if ck_sel is None:
            return True
        if not model_id:
            return "selected checkpoint absent (will train)"
        return True if b.get("model_id") == model_id else f"model id {str(b.get('model_id'))[:12]} != {model_id[:12]}"
    if P.completion_gate(pl["bundle"], rfp, force=(a.force_eval or a.retrain), what=label, kind=EXP, required=req,
                         extra_ok=same_model):
        return final
    params = {**vars(a), "label": label, "bands": P.BANDS, "profile_eps": list(prof.eps), "train_fingerprint": tfp}
    mp = P.write_manifest(EXP, a.tag, a.seed, label, params, fp=rfp)
    log.info(f"[{label}] seed{a.seed} tag={a.tag} fp={rfp[:12]} attempt={P.ATTEMPT_ID} manifest={mp.name}")
    timing = [_trow("warm_build", None, warm_build_cost(eval_entries + train_entries), shared=True,
                    n_entries=len(eval_entries) + len(train_entries), bank_entries_built_this_run=pl["built_now"]),
              _trow("bank_load", pl["t_bank"], None)]
    # ---- phase: train (original cost from immutable checkpoint metadata) / checkpoint load ----
    model, extra = None, {}
    if a.method in LEARNED + VALUE:
        model, extra = get_model(a.method, cfg, a.seed, train_entries, a, a.tag)
        tc = {k: extra["train_cost"][k] for k in ("wall_s", "cpu_s", "oracle_calls")}
        timing.append(_trow("train_original", None if extra["ckpt_loaded"] else tc, tc,
                            ckpt=extra["ckpt"], ckpt_loaded=int(extra["ckpt_loaded"]),
                            x_oracle_by_phase=json.dumps(extra["train_cost"].get("oracle_by_phase", {})),
                            x_pairs=extra.get("pairs", ""), x_label_sat_frac_ge3=extra.get("label_sat_frac_ge3", "")))
        timing.append(_trow("checkpoint_load", extra.get("ckpt_load"), None, ckpt_loaded=int(extra["ckpt_loaded"])))
    # ---- phase: eval ----
    tm = P.Timer()
    kind = ("learned" if a.method in LEARNED else "value" if a.method in VALUE else a.method)
    rc = P.RolloutCfg(kind, T=a.T, K=a.K, conn=a.conn, rng=a.rng, seed=a.seed, score=a.score,
                      beam_b=a.beam_b, profile=prof)
    traj, summs, bnodes = [], [], []; err0 = P.ORACLE.errors
    with P.ORACLE.phase("eval"):
        for e in eval_entries:
            kw = {}
            if kind == "learned":
                kw = dict(policy=model, d0cfg=cfg)
            elif kind == "value":
                kw = dict(net=model, value_cfg=cfg)
            rows, s = P.rollout(e, rc, **kw)
            for nd in s.pop("beam_nodes", []) or []:
                bnodes.append({"seed": a.seed, "label": label, "target_id": e["target_id"], **nd})
            for r in rows:
                r.update(seed=a.seed, method=a.method, label=label)
            traj += rows; summs.append({"seed": a.seed, "method": a.method, "label": label, **s})
            log.info(f"[{label}] t{e['target_id']}: W_min={s['W_min']:.3f} hit_u0.3={s['hit_u0.3']} "
                     f"rej={s['n_rejected']} noop={s['n_noop']} oracle={s['oracle_total']} ({s['wall_s']:.1f}s)")
    te = tm.read()
    timing.append(_trow("eval", te, te, oracle_errors=P.ORACLE.errors - err0))
    meta = dict(exp=EXP, tag=a.tag, seed=a.seed, method=a.method, label=label, family=U.FAMILY[a.method],
                conn=a.conn, rng=a.rng, score=a.score if a.method in ("greedy", "beam") else "",
                K=a.K if a.K is not None else -1, T=a.T, episodes=a.episodes, train_targets=a.train_targets,
                eval_targets=a.eval_targets, train_band=P.TRAIN_BAND, train_g0=a.train_g0,
                trainer_seeding=a.trainer_seeding, eps_profile=prof.short_id, oracle=a.oracle,
                ORACLE_ID=P.oracle_id(), CODE_VERSION=P.code_version(), train_fingerprint=tfp)
    files = [Path(str(pre) + "_traj.csv"), Path(str(pre) + "_targets.csv"), pl["timing"], final, mp]
    P.atomic_to_csv(P.stamp(pd.DataFrame(traj), rfp), files[0])
    if bnodes:
        files.append(Path(str(pre) + "_beamnodes.csv"))
        P.atomic_to_csv(P.stamp(pd.DataFrame(bnodes), rfp), files[-1])
    P.atomic_to_csv(P.stamp(pd.DataFrame([{**meta, **s} for s in summs]), rfp), files[1])
    P.atomic_to_csv(P.stamp(pd.DataFrame([{**meta, **t} for t in timing]), rfp), files[2])
    bands = pd.DataFrame(P.band_rows_from_summaries(summs, meta))
    P.atomic_to_csv(P.stamp(bands, rfp), final)
    if extra.get("ckpt_path"):
        files.append(Path(extra["ckpt_path"]))
    mid = P.file_sha256(extra["ckpt_path"]) if extra.get("ckpt_path") else ""
    P.write_bundle(pl["bundle"], rfp, [f for f in files if f != mp], {"label": label, "train_fingerprint": tfp, "model_id": mid},
                   manifest=mp,
                   kind=EXP)                                                       # LAST = done marker
    log.info(f"[{label}] done: " + " ".join(f"{r.band}={r.sat_rate}" for r in bands.itertuples()) +
             f" | timing " + " ".join(f"{t['phase']}={t['wall_s_this_run']}s" for t in timing))
    return final


def finalize_k(a):
    if a.K is None:
        a.K = DEFAULT_K.get(a.method)
    return a


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--method", type=str, default=None, choices=METHODS)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--conn", type=str, default="reject", choices=["reject", "legacy"])
    ap.add_argument("--rng", type=str, default=None, choices=["seeded", "legacy"],
                    help="candidate law RNG; default seeded for conn=reject, legacy for conn=legacy")
    ap.add_argument("--score", type=str, default=None, choices=["wl1", "W", "l1"],
                    help="greedy score (default wl1) / beam rank score (default W)")
    ap.add_argument("--K", type=int, default=None, help="greedy K / value inference K / beam k_expand")
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=20)
    ap.add_argument("--expert-k", type=int, default=8, help="greedy expert K for bc/dagger (unified greedy_k)")
    ap.add_argument("--beam-b", type=int, default=4)
    ap.add_argument("--value-depth", type=int, default=3); ap.add_argument("--value-b", type=int, default=4)
    ap.add_argument("--value-kexpand", type=int, default=6); ap.add_argument("--value-rollouts", type=int, default=2)
    ap.add_argument("--value-rollout-len", type=int, default=10); ap.add_argument("--value-collect-k", type=int, default=6)
    ap.add_argument("--train-g0", type=str, default="bank", choices=["bank", "legacy"])
    ap.add_argument("--trainer-seeding", type=str, default="fixed", choices=["fixed", "legacy"])
    ap.add_argument("--eps", type=str, default="", help="comma list of 5 eps in KEYS order (default TOL)")
    ap.add_argument("--eps-name", type=str, default="")
    ap.add_argument("--oracle", type=str, default="dense", choices=P.ORACLE_CHOICES,
                    help="true-metric oracle for bank targets, all residuals, training labels and checks (default dense)")
    ap.add_argument("--ckpt-tag", type=str, default="", help="load the model trained under this tag (frozen-model eval)")
    ap.add_argument("--retrain", action="store_true",
                    help="ignore an existing checkpoint: retrain and atomically replace it")
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--force-eval", action="store_true",
                    help="re-run evaluation and overwrite outputs even if the final CSV exists (reuses a matching ckpt)")
    ap.add_argument("--force", dest="force_eval", action="store_true", help="deprecated alias of --force-eval")
    ap.add_argument("--smoke", action="store_true")
    return ap


def finalize_args(a):
    if a.rng is None:
        a.rng = "legacy" if a.conn == "legacy" else "seeded"
    if a.score is None:
        a.score = "W" if a.method == "beam" else "wl1"
    return a


SMOKE_KW = dict(seed=9000, T=5, episodes=3, train_targets=2, eval_targets=2, value_depth=1, value_b=2,
                value_kexpand=3, value_rollouts=2, value_rollout_len=2)


def smoke(a):
    """Tiny end-to-end run of every method on dev seed 9000 (smoke bank dir, tag r_mlj_smoke_uni)."""
    bd = a.bank_dir or str(P.RES / "g0bank_r_mlj_smoke")
    ok = []
    for m, extra in [("random", {}), ("greedy", {"score": "wl1"}), ("greedy", {"score": "W"}), ("greedy", {"score": "l1"}),
                     ("greedy", {"score": "wl1", "conn": "legacy"}), ("greedy", {"score": "wl1", "oracle": "eigsh"}),
                     ("beam", {"K": 3}), ("bc", {}), ("dagger", {}),
                     ("value_none", {}), ("value_fiedler", {}), ("scst", {}), ("ppo", {}), ("reinforce", {})]:
        b = build_parser().parse_args([])
        for k, v in {**SMOKE_KW, "method": m, "tag": "r_mlj_smoke_uni", "bank_dir": bd, "smoke": True, **extra}.items():
            setattr(b, k, v)
        finalize_args(b)
        f = run_one(b)
        df = pd.read_csv(f); tg = pd.read_csv(str(f)[:-4] + "_targets.csv")
        assert set(df.band) == set(P.BANDS) and len(tg) == b.eval_targets and (tg.g0_hash_ok == 1).all()
        ok.append(f.name)
    # frozen-model reuse at another K (checkpoint path) — B03: the reuse run must report the SAME original train cost
    def args_for(**kw):
        b = build_parser().parse_args([])
        for k, v in {**SMOKE_KW, "tag": "r_mlj_smoke_uni", "bank_dir": bd, "smoke": True, **kw}.items():
            setattr(b, k, v)
        return finalize_args(b)
    f2 = run_one(args_for(method="value_none", K=8)); ok.append(f2.name)
    t1 = pd.read_csv(str(P.out_prefix(EXP, "r_mlj_smoke_uni", 9000, "value_none-K6-reject")) + "_timing.csv").set_index("phase")
    t2 = pd.read_csv(str(f2)[:-4] + "_timing.csv").set_index("phase")
    for c in ("wall_s_method_total", "cpu_s_method_total", "oracle_calls_method_total"):
        assert t1.loc["train_original", c] == t2.loc["train_original", c], f"B03: train_original {c} differs"
    assert t2.loc["train_original", "wall_s_this_run"] == 0 and t2.loc["checkpoint_load", "ckpt_loaded"] == 1
    assert t1.loc["train_original", "wall_s_this_run"] == t1.loc["train_original", "wall_s_method_total"] > 0
    log.info("[smoke] B03: fresh and checkpoint-reuse runs report the same original train cost")
    # M02: same label + same fingerprint -> skip; different fingerprint (T changed) -> refused
    assert run_one(args_for(method="random")).exists()
    try:
        run_one(args_for(method="random", T=4)); raise AssertionError("fingerprint mismatch not refused")
    except SystemExit as e:
        log.info(f"[smoke] M02: mismatching fingerprint refused ({str(e)[:60]}...)")
    # R2-M02: --retrain on a COMPLETED run must retrain (not skip)
    f4 = run_one(args_for(method="value_none", retrain=True))
    t4 = pd.read_csv(str(f4)[:-4] + "_timing.csv").set_index("phase")
    assert t4.loc["train_original", "wall_s_this_run"] > 0, "R2-M02: --retrain was skipped"
    # R2-M03: a tampered bundle member makes the bundle incomplete -> regenerated (not skipped)
    pr = P.out_prefix(EXP, "r_mlj_smoke_uni", 9000, "random-reject")
    with open(str(pr) + "_traj.csv", "a") as fh:
        fh.write("tampered\n")
    st, _ = P.bundle_status(str(pr) + "_bundle.json")
    assert st.startswith("incomplete"), st
    run_one(args_for(method="random"))
    assert P.bundle_status(str(pr) + "_bundle.json")[0] == "complete"
    tr = pd.read_csv(str(pr) + "_traj.csv")
    assert tr["fingerprint"].nunique() == 1 and tr["attempt_id"].nunique() == 1
    log.info("[smoke] R2-M02 retrain honoured; R2-M03 tampered bundle regenerated, outputs stamped")
    # Codex R3-M03 injection: bundle with the same fingerprint but files={} and a deleted trajectory -> NOT complete
    bpath = Path(str(pr) + "_bundle.json"); bj = json.loads(bpath.read_text()); bj["files"] = {}
    bpath.write_text(json.dumps(bj)); Path(str(pr) + "_traj.csv").unlink()
    assert P.bundle_status(bpath, bj["fingerprint"], EXP)[0].startswith("incomplete"), "empty file map accepted"
    run_one(args_for(method="random"))
    assert Path(str(pr) + "_traj.csv").exists() and P.bundle_status(bpath)[0] == "complete"
    # Codex R3-M04 injection: complete bundle + absent --ckpt-tag checkpoint -> clear error, not a skip
    try:
        run_one(args_for(method="value_none", K=8, ckpt_tag="r_mlj_smoke_absent_ckpt"))
        raise AssertionError("absent selected checkpoint not refused")
    except SystemExit as e:
        assert "absent" in str(e), str(e)
    # R3-M04: a DIFFERENT model (same train fingerprint, other weights) invalidates the skip
    ckp = ckpt_file("r_mlj_smoke_uni", 9000, "value_none"); blob = P.torch_load(ckp)
    k0 = next(iter(blob["state_dict"])); blob["state_dict"][k0] = blob["state_dict"][k0] + 0.5
    P.atomic_torch_save(blob, ckp)
    b8 = Path(str(P.out_prefix(EXP, "r_mlj_smoke_uni", 9000, "value_none-K8-reject")) + "_bundle.json")
    mid_before = json.loads(b8.read_text())["model_id"]
    run_one(args_for(method="value_none", K=8))
    b8j = json.loads(b8.read_text())
    assert b8j["model_id"] != mid_before and b8j["model_id"] == P.file_sha256(ckp), "changed model was skipped"
    # Codex R4-M01 injection: manifest removed from the map AND from disk -> not complete, not skipped
    bj = json.loads(bpath.read_text()); mf = bj["manifest"]; bj["files"].pop(mf); bpath.write_text(json.dumps(bj))
    (bpath.parent / mf).unlink()
    st_m = P.bundle_status(bpath, bj["fingerprint"], EXP, P.rel_names(bpath, P.required_files(EXP, pr)))[0]
    assert st_m.startswith("incomplete"), st_m
    run_one(args_for(method="random"))
    assert P.bundle_status(bpath)[0] == "complete" and (bpath.parent / json.loads(bpath.read_text())["manifest"]).exists()
    log.info("[smoke] R3-M03 empty file map regenerated; R4-M01 unlinked manifest regenerated; "
             "R3-M04 absent ckpt refused, changed model re-evaluated")
    # M02: a checkpoint trained under another config is refused
    try:
        run_one(args_for(method="value_none", K=8, episodes=4, force_eval=True)); raise AssertionError("ckpt reuse not refused")
    except SystemExit as e:
        log.info(f"[smoke] M02: checkpoint with another train fingerprint refused ({str(e)[:60]}...)")
    # M08: legacy warm start for training is still strict + counted
    f3 = run_one(args_for(method="bc", train_g0="legacy", tag="r_mlj_smoke_uni_lg"))
    t3 = pd.read_csv(str(f3)[:-4] + "_timing.csv").set_index("phase")
    assert t3.loc["train_original", "oracle_calls_method_total"] > 0, "M08: legacy-G0 training oracle calls not counted"
    # M10: beam node table + witness paths
    bn = pd.read_csv(str(P.out_prefix(EXP, "r_mlj_smoke_uni", 9000, "beam-W-K3-reject")) + "_beamnodes.csv")
    tg = pd.read_csv(str(P.out_prefix(EXP, "r_mlj_smoke_uni", 9000, "beam-W-K3-reject")) + "_targets.csv")
    assert {"node_id", "parent_id", "g_sha1"} <= set(bn.columns) and "witness_u1.0" in tg.columns
    log.info(f"SMOKE OK ({len(ok)} runs): {ok}")


def main():
    ap = build_parser(); a = ap.parse_args()
    if a.smoke:
        P.setup_logging(); smoke(a); return
    if a.seed is None or a.method is None or a.tag is None:
        ap.error("--seed, --method and --tag are required")
    finalize_args(a)
    run_one(a)


if __name__ == "__main__":
    main()
