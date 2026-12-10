"""Stage 5 report: one markdown file under results/ from the analysis bundles that exist (plan §5, §10-5 'power
table first'). Experiments without a complete analysis bundle are listed as missing. Numbers are copied from the
analysis tables (no hand-typed values); verdict columns are the pre-registered rule outputs (saturation, per-cell
decisions). Nothing outside results/ is written.

CLI (from direction5):  python -m mlj_stage5.report --out results/mlj_s5_r_mlj_s5_report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from mlj_stage4 import report as R4
from mlj_stage5 import common as C

EXPERIMENTS = ('sat', 'famb', 'srch', 'diag', 'gridb', 'realb')
FIRST = {'sat': ('power', 'saturation'), 'gridb': ('decision_counts', 'decisions'), 'realb': ('decision_counts', 'pooled')}
SHOW = {'contrasts': ['id', 'family', 'pairs', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi', 'n', 'n_pos',
                      'multiplicity'],
        'power': None, 'saturation': None, 'breakeven': None, 'cpu': None, 'cells': None, 'counts': None,
        'family_means': None, 'crossover': None, 'reading': None, 'precheck': None, 'kequiv': None, 'replay': None,
        'decision_counts': None, 'decisions': None, 'pooled': None, 'floor': None}
STAMP = ('stage5_source',)


def table(pre, t):
    df = pd.read_csv(f'{pre}_{t}.csv')
    return R4.md_table(df.drop(columns=[c for c in STAMP if c in df.columns]), SHOW.get(t))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True); ap.add_argument('--root', default='.')
    a = ap.parse_args(argv)
    if 'r_mlj_s5_' not in Path(a.out).name or Path(a.out).suffix != '.md':
        raise SystemExit('the report is written as results/..r_mlj_s5_...md')
    C.init('dense', 'one')
    missing, body, flags = [], [], []
    for exp in EXPERIMENTS:
        pre = Path(a.root) / f'{C.ROOT}_{exp}_analysis'; bp = Path(str(pre) + '_bundle.json')
        try:
            C.validate_bundle(bp, 'mlj_s5_analysis', links=False)
        except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError) as e:
            missing.append(f'{exp}: {str(e)[:120]}'); continue
        _, man = C.read_manifest(bp); md = man.get('metadata', {})
        body.append(f'\n## {exp}\n\n- bundles read: {md.get("n_entries")}; excluded: {md.get("n_excluded")}; '
                    f'failed (definitive): {len(md.get("failed_jobs", []))}; missing: {len(md.get("missing", []))}')
        if md.get('subset'):
            flags.append(f'{exp}: computed on the completed subset')
        deps = man.get('config', {}).get('analysis_deps_sha256') or {}
        if deps:                                          # audit 11-27 M8
            body.append('- analysis modules: ' + ', '.join(f'{k} {v[:12]}' for k, v in sorted(deps.items())))
        for k in ('label', 'notes', 'claim_scope', 'note', 'family_m', 'family', 'n_missing_contrasts'):
            if md.get(k):
                body.append(f'- {k}: {md[k]}')
        order = list(FIRST.get(exp, ())) + [t for t in man['tables'] if t not in FIRST.get(exp, ())]
        for t in order:
            if t in man['tables'] and t in SHOW:
                body.append(f'\n### {exp} / {t}\n\n' + table(pre, t))
            elif t in man['tables']:
                body.append(f'\n- table `{pre.name}_{t}.csv`')
    head = [f'# Stage 5 report (generated {time.strftime("%Y-%m-%d %H:%M")})', '',
            f'- CODE_VERSION {C.P.code_version()}; Stage 5 producer digest {C.source_digest()[:16]}; Stage 4 producer '
            f'digest {C.C4.source_digest()[:16]}; report.py sha256 {C.file_digest(__file__)[:16]}; mlj_stage4/report.py sha256 '
            f'{C.file_digest(R4.__file__)[:16]} (audit 11-27 M8)',
            '- effects: mean over seeds (realb pooled: networks), percentile bootstrap 95% CI (ci_lo, ci_hi), paired-t '
            '(t_lo, t_hi), Bonferroni paired-t where a family is defined (bonf_lo, bonf_hi); saturation by TOST '
            '(90% CI within +-3 pp), interim when fewer than 20 seeds', '', '## Flags', ''] + \
           ([f'- **{f}**' for f in flags] or ['- none']) + ['', '## Experiments without a complete analysis', ''] + \
           ([f'- {m}' for m in missing] or ['- none'])
    C.P.atomic_write_text(a.out, '\n'.join(head + body) + '\n')
    print(f'{a.out}: {len(EXPERIMENTS) - len(missing)} reported, {len(missing)} missing')


if __name__ == '__main__':
    main()
