"""
mlj/cert_recompute.py — S0-3 certificate recomputation on the unified eval targets (plan §3 S0-3; audit A3).

For every eval target of the G0 bank (default seeds 0-9 x 20 targets) and every band u of the 12-band grid:
  weak   (exp_d5_51 cert_margin, appendix Cor. cert-app unconditional form):
           margin_w = [lam* - 2(1 - Q*)]_+ / (eps_lam + 2 eps_Q)          fires at u  iff  margin_w > u
           (equivalently W_Qlam >= [lam* - 2(1-Q*)]_+ / (u (eps_lam + 2 eps_Q)) > 1)
  strong (appendix Cor. cert-app, sharper 1-Q form):
           applicable at u iff Q* - u eps_Q > 0   (every satisfying graph then has Q > 0 => lam2 <= 1 - Q)
           margin_s = [lam* - (1 - Q*)]_+ / (eps_lam + eps_Q)              fires at u  iff  applicable and margin_s > u
Denominators are written per row (den_weak_u = u(eps_lam+2eps_Q), den_strong_u = u(eps_lam+eps_Q)), and the summary
gives counts with their population sizes (all targets; strong-applicable targets). The eps vector is a TolProfile
(default TOL). Targets come from the bank (source=bank, canonical) or are re-sampled (source=sample; eigsh jitter).
Unified eval targets are read off real WS graphs, so ANY firing is first investigated as a numerical issue
(flag column `investigate`).

Outputs: results/mlj_s03_<tag>_cert.csv, results/mlj_s03_<tag>_summary.csv, results/mlj_s03_<tag>_summary.md
Usage (from direction5/):
  python mlj/cert_recompute.py --seeds 0 1 2 3 4 5 6 7 8 9 --n-targets 20 --tag r_mlj_s03
  python mlj/cert_recompute.py --smoke
"""
from __future__ import annotations

import argparse, logging, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlj import protocol as P            # noqa: E402

import numpy as np, pandas as pd         # noqa: E402
import exp37_random300_learned_vs_fixed as e37   # noqa: E402

log = logging.getLogger("mlj.s03")
EXP = "mlj_s03"


def band_u(b):
    return float(b[1:])


def cert_rows(seed, tid, t, prof, source):
    i_q, i_l = P.KEYS.index("modularity"), P.KEYS.index("spectral_gap")
    eq, el = prof.eps[i_q], prof.eps[i_l]
    Q, lam = float(t["modularity"]), float(t["spectral_gap"])
    mw = max(lam - 2 * (1 - Q), 0.0) / (el + 2 * eq)
    ms = max(lam - (1 - Q), 0.0) / (el + eq)
    out = []
    for b in P.BANDS:
        u = band_u(b)
        app = (Q - u * eq) > 0
        fw = mw > u; fs = bool(app and ms > u)
        out.append({"seed": seed, "target_id": tid, "source": source, "band": b, "u": u,
                    "Q_star": Q, "lam_star": lam, "slack_1mQ_minus_lam": 1 - Q - lam,
                    "eps_Q": eq, "eps_lam": el, "eps_profile": prof.name,
                    "margin_weak": mw, "den_weak_u": u * (el + 2 * eq), "fire_weak": int(fw),
                    "strong_applicable": int(app), "margin_strong": ms, "den_strong_u": u * (el + eq),
                    "fire_strong": int(fs), "investigate": int(fw or fs)})
    return out


def run(seeds, n_targets, tag, source, prof, bank_dir=None, force=False):
    targets, digests = [], []
    for s in seeds:
        if source == "bank":
            ents = P.load_bank(s, "eval", n_targets, bank_dir, build_if_missing=False)   # validated entries
            targets += [(s, e["target_id"], e["target"]) for e in ents]; digests += P.bank_digests(ents)
        else:
            tg = [P.sample_target_ss("eval", s, i)[0] for i in range(n_targets)]   # same design as the bank
            targets += [(s, i, t) for i, t in enumerate(tg)]; digests += [P.sha256_json(t) for t in tg]
    fp = P.fingerprint(seeds=list(seeds), n=n_targets, source=source, eps=list(prof.eps), code=P.code_version(),
                       oracle_id=P.oracle_id(), targets=digests)
    pre = P.RES / f"{EXP}_{tag}"
    bundle = Path(str(pre) + "_bundle.json")
    req = P.rel_names(bundle, P.required_files(EXP, pre))
    if P.completion_gate(bundle, fp, force=force, what=tag, kind=EXP, required=req):
        return None, None
    mp = P.write_manifest(EXP, tag, "-".join(map(str, seeds)), "cert",
                          dict(seeds=list(seeds), n_targets=n_targets, source=source, eps=list(prof.eps)), fp=fp)
    rows = []
    for s, tid, t in targets:
        if not all(np.isfinite(float(t[k])) for k in ("modularity", "spectral_gap")):
            raise SystemExit(f"non-finite target seed{s} t{tid}: {t}")
        rows += cert_rows(s, tid, t, prof, source)
    df = pd.DataFrame(rows)
    df["CODE_VERSION"] = P.code_version(); df["oracle"] = P.ORACLE_MODE; df["ORACLE_ID"] = P.oracle_id()
    summ = []
    for b in P.BANDS:
        g = df[df.band == b]
        n = len(g); na = int(g.strong_applicable.sum())
        summ.append({"band": b, "n_targets": n, "weak_fires": int(g.fire_weak.sum()),
                     "weak_rate": g.fire_weak.mean() if n else np.nan,
                     "strong_applicable": na, "strong_fires": int(g.fire_strong.sum()),
                     "strong_rate_of_applicable": (g.fire_strong.sum() / na) if na else np.nan,
                     "strong_rate_of_all": g.fire_strong.mean() if n else np.nan,
                     "min_slack_1mQ_minus_lam": float(g.slack_1mQ_minus_lam.min()) if n else np.nan,
                     "max_margin_strong": float(g.margin_strong.max()) if n else np.nan,
                     "max_margin_weak": float(g.margin_weak.max()) if n else np.nan})
    sm = pd.DataFrame(summ)
    P.atomic_to_csv(P.stamp(df, fp), str(pre) + "_cert.csv")
    P.atomic_to_csv(P.stamp(sm, fp), str(pre) + "_summary.csv")
    inv = df[df.investigate == 1][["seed", "target_id", "band", "Q_star", "lam_star", "margin_weak", "margin_strong"]]
    md = [f"# S0-3 certificate recomputation ({tag})", "",
          f"- oracle={P.ORACLE_MODE}, source={source}, seeds={list(seeds)}, targets/seed={n_targets}, eps profile={prof.name} {list(prof.eps)}",
          f"- weak: [lam*-2(1-Q*)]_+/(eps_lam+2eps_Q) > u; strong: Q*-u*eps_Q>0 and [lam*-(1-Q*)]_+/(eps_lam+eps_Q) > u",
          f"- CODE_VERSION {P.code_version()} · ORACLE_ID {P.oracle_id()} · fingerprint {fp} · attempt {P.ATTEMPT_ID}",
          "", sm.to_markdown(index=False), "",
          f"Rows flagged `investigate` (any firing on a WS-read target): {len(inv)}"]
    if len(inv):
        md += ["", inv.head(50).to_markdown(index=False)]
    P.atomic_write_text(str(pre) + "_summary.md", "\n".join(md) + "\n")
    P.write_bundle(bundle, fp, P.required_files(EXP, pre), kind=EXP, manifest=mp)
    log.info(f"[s03] {len(df)} rows; weak fires={int(df.fire_weak.sum())}, strong fires={int(df.fire_strong.sum())}, "
             f"strong-applicable rows={int(df.strong_applicable.sum())}/{len(df)}")
    return df, sm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--seed", type=int, default=None, help="single seed (alias for --seeds S)")
    ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--tag", type=str, default="r_mlj_s03")
    ap.add_argument("--source", type=str, default="bank", choices=["bank", "sample"])
    ap.add_argument("--eps", type=str, default=""); ap.add_argument("--eps-name", type=str, default="")
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--oracle", type=str, default="dense", choices=P.ORACLE_CHOICES,
                    help="oracle of the bank (targets) / of re-sampling")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    P.set_oracle(a.oracle)
    if a.smoke:
        a.seeds, a.n_targets, a.tag, a.source = [9000], 3, "r_mlj_smoke_s03", "sample"
    elif a.seed is not None:
        a.seeds = [a.seed]
    P.check_tag(a.tag, smoke=a.smoke)
    if a.oracle != "dense":
        a.tag = f"{a.tag}_or{a.oracle}"
    P.setup_logging(P.LOGS / f"{EXP}_{a.tag}.log")
    df, sm = run(a.seeds, a.n_targets, a.tag, a.source, P.TolProfile.parse(a.eps_name, a.eps), a.bank_dir, a.force)
    if df is None:
        return
    if a.smoke:
        assert len(df) == 3 * len(P.BANDS) and {"fire_weak", "fire_strong", "strong_applicable"} <= set(df.columns)
        # sanity: hand-check the formula on a synthetic certificate-firing target
        r = cert_rows(0, 0, {"modularity": 0.8, "spectral_gap": 0.5}, P.TolProfile(), "synthetic")
        r1 = [x for x in r if x["band"] == "u1.0"][0]
        assert abs(r1["margin_strong"] - (0.5 - 0.2) / 0.08) < 1e-12 and r1["fire_strong"] == 1
        assert abs(r1["margin_weak"] - (0.5 - 0.4) / 0.13) < 1e-12 and r1["fire_weak"] == 0
        log.info("SMOKE OK")


if __name__ == "__main__":
    main()
