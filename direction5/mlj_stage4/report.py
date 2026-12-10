"""Stage 4 report (plan §5 '분석·보고 사슬'): one markdown file under results/ from the analysis bundles that exist.
Experiments without a complete analysis bundle are listed as missing. Flags (GEN_ORDER_DISCREPANCY,
PROTO_A_ORACLE_SENSITIVE, ORACLE_AFFECTED) go to the top. Nothing outside results/ is written; the manuscript and
paper_autofill are never touched. Numbers are effect sizes with nominal 95% CIs and seed counts (no verdict labels).

CLI (from direction5):  python -m mlj_stage4.report --out results/mlj_s4_r_mlj_s4_report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from mlj_stage4 import common as C

P = C.P
EXPERIMENTS = ('gen', 'orc', 'bud', 'lab', 'fam', 'cost', 'head', 'tdim', 'rean')
SHOW = {'contrasts': ['id', 'family', 'pairs', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi', 'n', 'n_pos',
                      'multiplicity'],
        'cells': None, 'aggregate': None, 'cost_frontier': None, 'breakeven': None, 'audit': None, 'ledger': None}


def md_table(df, cols=None, max_rows=200):
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df = df.drop(columns=[c for c in ('CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'fingerprint', 'attempt_id', 'gen')
                          if c in df.columns]).head(max_rows)
    fmt = lambda v: f'{v:.2f}' if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True); ap.add_argument('--root', default='.')
    a = ap.parse_args(argv)
    if 'r_mlj_s4_' not in Path(a.out).name or Path(a.out).suffix != '.md':
        raise SystemExit('the report is written as results/..r_mlj_s4_...md')
    C.init('dense', 'one')
    flags, missing, body = [], [], []
    for exp in EXPERIMENTS:
        pre = Path(a.root) / f'{C.ROOT}_{exp}_analysis'
        bp = Path(str(pre) + '_bundle.json')
        try:
            C.validate_bundle(bp, 'mlj_s4_analysis', links=False)
        except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError) as e:
            missing.append(f'{exp}: {str(e)[:120]}'); continue
        b, man = C.read_manifest(bp)
        md = man.get('metadata', {})
        flags += [f'{exp}: {f}' for f in md.get('flags', [])]
        body.append(f'\n## {exp}\n\n- bundles read: {md.get("n_entries")}; excluded by rule: {md.get("n_excluded")}; '
                    f'missing: {len(md.get("missing", []))}; failed jobs (definitive): {len(md.get("failed_jobs", []))}; '
                    f'analysis self-test: {md.get("selftest", {}).get("status")}')
        if md.get('failed_jobs'):
            flags.append(f'{exp}: computed on the completed subset; {len(md["failed_jobs"])} failed job(s) missing')
            body.append('- **failed jobs (the numbers below exclude them):** ' +
                        ', '.join(f['id'] for f in md['failed_jobs']))
        for k in ('verdict', 'notes', 'limitation', 'label'):
            if md.get(k):
                body.append(f'- {k}: {md[k]}')
        for t in man['tables']:
            if t in SHOW:
                df = pd.read_csv(f'{pre}_{t}.csv')
                body.append(f'\n### {exp} / {t}\n\n' + md_table(df, SHOW[t]))
            else:
                body.append(f'\n- table `{pre.name}_{t}.csv`')
    head = [f'# Stage 4 report (generated {time.strftime("%Y-%m-%d %H:%M")})', '',
            f'- CODE_VERSION {P.code_version()}; Stage 4 producer digest {C.source_digest()[:16]}; report.py sha256 '
            f'{C.file_digest(__file__)[:16]}',
            '- effects: mean over seeds, seed-level paired percentile bootstrap 95% CI (ci_lo, ci_hi), paired-t 95% CI '
            '(t_lo, t_hi), Bonferroni paired-t interval where a family is defined (bonf_lo, bonf_hi), n seeds, n positive',
            '', '## Flags', ''] + ([f'- **{f}**' for f in flags] or ['- none']) + \
           ['', '## Experiments without a complete analysis', ''] + ([f'- {m}' for m in missing] or ['- none'])
    P.atomic_write_text(a.out, '\n'.join(head + body) + '\n')
    print(f'{a.out}: {len(EXPERIMENTS) - len(missing)} experiment(s) reported, {len(missing)} missing, {len(flags)} flag(s)')


if __name__ == '__main__':
    main()
