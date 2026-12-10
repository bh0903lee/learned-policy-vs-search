"""Stage 5x report: results/mlj_s5x_r_mlj_s5x_report.md from the Stage 5x analysis bundles that exist (power and
verdict tables first). Outside the producer digest.

CLI (from direction5):  python -m mlj_stage5x.report --out results/mlj_s5x_r_mlj_s5x_report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from mlj_stage4 import report as R4
from mlj_stage5x import common as C

EXPS = ('fresh', 'rob', 'svb', 'bandre', 'cost61')
FIRST = {'fresh': ('power', 'verdict'), 'rob': ('decisions', 'selfcheck')}
SHOW = {'contrasts': ['id', 'family', 'pairs', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi', 'n', 'n_pos',
                      'multiplicity'], 'power': None, 'verdict': None, 'decisions': None, 'selfcheck': None, 'breakeven': None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', required=True); ap.add_argument('--root', default='.')
    a = ap.parse_args(argv)
    if 'r_mlj_s5x_' not in Path(a.out).name or Path(a.out).suffix != '.md':
        raise SystemExit('the report is written as results/..r_mlj_s5x_...md')
    C.init('dense', 'one')
    body, missing = [], []
    for exp in EXPS:
        pre = Path(a.root) / f'{C.ROOT}_{exp}_analysis'; bp = Path(str(pre) + '_bundle.json')
        try:
            C.validate_bundle(bp, 'mlj_s5x_analysis', links=False)
        except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError) as e:
            missing.append(f'{exp}: {str(e)[:120]}'); continue
        _, man = C.read_manifest(bp); md = man.get('metadata', {})
        body.append(f'\n## {exp}\n\n- bundles read: {md.get("n_entries")}; failed: {len(md.get("failed_jobs", []))}; '
                    f'missing: {len(md.get("missing", []))}' + (f'\n- note: {md["note"]}' if md.get('note') else ''))
        if md.get('subset'):                              # audit 11-27 M6: bandre inherits the sat subset state
            body.append(f'- **computed on the completed subset** (failed / missing jobs above)')
        if md.get('source_registry'):
            body.append(f'- inherited registry: {md["source_registry"]} (sha256 {str(md.get("source_registry_sha256"))[:16]})')
        deps = man.get('config', {}).get('analysis_deps_sha256') or {}
        if deps:                                          # audit 11-27 M8
            body.append('- analysis modules: ' + ', '.join(f'{k} {v[:12]}' for k, v in sorted(deps.items())))
        order = list(FIRST.get(exp, ())) + [t for t in man['tables'] if t not in FIRST.get(exp, ())]
        for t in order:
            if t in man['tables'] and t in SHOW:
                df = pd.read_csv(f'{pre}_{t}.csv')
                df = df.drop(columns=[c for c in ('stage5x_source', 'stage5_source') if c in df.columns])
                body.append(f'\n### {exp} / {t}\n\n' + R4.md_table(df, SHOW[t]))
            elif t in man['tables']:
                body.append(f'\n- table `{pre.name}_{t}.csv`')
    head = [f'# Stage 5x report (generated {time.strftime("%Y-%m-%d %H:%M")})', '',
            f'- Stage 5x producer digest {C.source_digest()[:16]}; Stage 5 {C.C5.source_digest()[:16]}; CODE_VERSION {C.P.code_version()}; '
            f'report.py sha256 {C.file_digest(__file__)[:16]}; mlj_stage4/report.py sha256 {C.file_digest(R4.__file__)[:16]}',
            '', '## Experiments without a complete analysis', ''] + ([f'- {m}' for m in missing] or ['- none'])
    C.P.atomic_write_text(a.out, '\n'.join(head + body) + '\n')
    print(f'{a.out}: {len(EXPS) - len(missing)} reported, {len(missing)} missing')


if __name__ == '__main__':
    main()
