"""`tdim` (plan §2.6): effective dimension of the target distributions. No rollout.

Input: the target vectors of the `fam` banks (construction `own`; splits s4feval and s4ftrain only — the first 8 and
the first 2 eligible slots per family and seed, about 200 targets per family; s4fa2train is filtered by W(G0) and is
not used). Per family and for the pooled seven families: the 5 x 5 correlation matrix, mean and max |rho| over the
ten metric pairs, participation ratio (sum lambda)^2 / sum lambda^2 and the 90% variance dimension, computed with
the imported ``exp_d5_14_target_sampling.eff_dim``.
Family choice rule for a reduced design (fixed in the plan): WS + the four non-WS families with the highest
participation ratio, subject to every class (heavy-tail: Holme-Kim, extended BA; community: SBM, gaussian partition,
relaxed caveman; spatial: soft-RGG) being present; a missing class replaces the lowest-ranked chosen family by that
class's highest-ranked family. The rule's output is a column of the `tdim` table (rank, chosen).
Self-test (``selftest``; also run by the job when the stored file exists): the stored raw table
results/exp_d5_14_div_raw.csv put through the same function reproduces the stored summary
results/exp_d5_14_div_summary.csv (participation ratio and 90% dimension per generator).

CLI (from direction5):
  python -m mlj_stage4.tdim --out-prefix results/mlj_s4_r_mlj_s4_tdim --seed-registry R
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import exp_d5_14_target_sampling as E14
from mlj_stage4 import common as C
from mlj_stage4 import fam_bank as FB
from mlj_stage4 import families as FAM
from mlj_stage4 import registry as REG

P = C.P
ORACLE_MODE = 'dense-csrell'
N_EVAL, N_TRAIN = FB.N_EVAL, FB.N_TRAIN
RAW = 'exp_d5_14_div_raw.csv'
SUMMARY = 'exp_d5_14_div_summary.csv'


def frame(vectors):
    """Target vectors (KEYS order) -> DataFrame with the E14 short metric names."""
    return pd.DataFrame(np.asarray(vectors, float), columns=E14.METS)


def stats(df):
    n90, _ev, pr = E14.eff_dim(df)
    corr = np.nan_to_num(df[E14.METS].corr().to_numpy(float), nan=0.0)
    iu = np.triu_indices(5, 1)
    a = np.abs(corr[iu])
    return {'n': len(df), 'eff_dim_90': n90, 'participation_ratio': pr, 'mean_abs_corr': float(a.mean()),
            'max_abs_corr': float(a.max())}, corr


def choose_families(pr):
    """pr: {family: participation ratio} -> (ordered chosen list of 5 incl. 'ws', rank dict of the non-WS)."""
    non = sorted((f for f in pr if f != 'ws'), key=lambda f: (-pr[f], FAM.INDEX[f]))
    rank = {f: i + 1 for i, f in enumerate(non)}
    chosen = non[:4]
    for cls in ('heavy_tail', 'community', 'spatial'):
        cands = [f for f in non if FAM.CLASS[f] == cls]
        if cands and not any(FAM.CLASS[f] == cls for f in chosen):
            # replace the lowest-ranked chosen family whose own class stays represented (so no class is uncovered)
            for victim in reversed(chosen):
                rest = [f for f in chosen if f != victim]
                if any(FAM.CLASS[g] == FAM.CLASS[victim] for g in rest):
                    chosen = rest + [cands[0]]; break
            else:
                chosen = chosen[:-1] + [cands[0]]
    return ['ws'] + sorted(chosen, key=lambda f: rank[f]), rank


def selftest(results_dir):
    """Stored raw table through eff_dim == stored summary. Returns rows; raises on a mismatch."""
    raw = Path(results_dir) / RAW; summ = Path(results_dir) / SUMMARY
    if not raw.exists() or not summ.exists():
        return None
    d = pd.read_csv(raw); s = pd.read_csv(summ).set_index('set')
    rows = []
    for g, x in d.groupby('generator'):
        if g not in s.index:
            continue
        n90, _ev, pr = E14.eff_dim(x)
        ok = abs(pr - float(s.loc[g, 'participation_ratio'])) < 5e-3 and int(n90) == int(s.loc[g, 'eff_dim_90'])
        rows.append({'generator': g, 'n': len(x), 'participation_ratio': pr, 'stored': float(s.loc[g, 'participation_ratio']),
                     'eff_dim_90': n90, 'ok': int(ok)})
    if not rows or not all(r['ok'] for r in rows):
        raise RuntimeError(f'tdim self-test failed: {rows}')
    return rows


def collect(seeds, bank_root, suffix='', start='own'):
    rows = []
    for s in seeds:
        for split, n in (('s4feval', N_EVAL), ('s4ftrain', N_TRAIN)):
            ents, _ = FB.load(start, split, s, bank_root, suffix)
            for fam, es in ents.items():
                for e in es[:n]:
                    rows.append({'family': fam, 'seed': s, 'split': split, 'target_id': e['target_id'],
                                 'entry_digest': e['entry_digest'], **{m: e['target'][k] for m, k in zip(E14.METS, P.KEYS)}})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--bank-root', default=C.BANK_ROOT)
    ap.add_argument('--suffix', default=''); ap.add_argument('--seeds', type=int, nargs='+', default=list(REG.FAM_SEEDS))
    ap.add_argument('--results-dir', default=str(P.RES)); ap.add_argument('--seed-registry')
    ap.add_argument('--start', default='own', help='construction whose bank holds the targets (dev runs only)')
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    C.guard(a.seeds, a.out_prefix)
    C.fixed(a.out_prefix, seeds=(a.seeds, list(REG.FAM_SEEDS)), suffix=(a.suffix, ''), start=(a.start, 'own'))
    t = collect(a.seeds, a.bank_root, a.suffix, a.start)
    config = {'seeds': a.seeds, 'n_targets': len(t), 'targets_digest': P.sha256_json(sorted(t.entry_digest)),
              'tdim_py_sha256': C.file_digest(__file__), 'eff_dim_source': 'exp_d5_14_target_sampling.eff_dim'}
    if C.preflight(a.out_prefix, 'mlj_s4_tdim', config):
        return
    st = selftest(a.results_dir)
    rows, corr_rows, pr = [], [], {}
    for name, df in [(f, g) for f, g in t.groupby('family', sort=False)] + [('pooled7', t)]:
        s, corr = stats(df)
        rows.append({'set': name, 'class': FAM.CLASS.get(name, 'pooled'), **s})
        if name != 'pooled7':
            pr[name] = s['participation_ratio']
        for i, mi in enumerate(E14.METS):
            for j, mj in enumerate(E14.METS):
                corr_rows.append({'set': name, 'metric_a': mi, 'metric_b': mj, 'rho': float(corr[i, j])})
    chosen, rank = choose_families(pr) if 'ws' in pr and len(pr) >= 5 else (sorted(pr), {})
    for r in rows:
        r['pr_rank_nonws'] = rank.get(r['set'], 0); r['chosen_5'] = int(r['set'] in chosen)
    tables = {'tdim': pd.DataFrame(rows), 'corr': pd.DataFrame(corr_rows), 'targets': t}
    if st:
        tables['selftest'] = pd.DataFrame(st)
    C.write_artifacts(a.out_prefix, 'mlj_s4_tdim', config, tables,
                      extra_files=[Path(a.seed_registry)] if a.seed_registry else [],
                      metadata={'chosen_5': chosen, 'selftest': 'passed' if st else 'stored inputs absent (skipped)'})
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
