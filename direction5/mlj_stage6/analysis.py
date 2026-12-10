"""Stage 6 analyses (plan §5, pre-registered). Outside the producer digest. Bootstrap 10,000 (default_rng(20261119)),
paired-t 95% CI, Bonferroni within a family; the Stage 4 helpers (Arm, control, contrast, effect, levels) are imported.
Unit: per-seed twelve-band mean satisfaction (percent) over the CONNECTED evaluation targets (380 over seeds 0-19);
every contrast also has the remaining-pairs version (pairs not satisfied at step 0; ``__rest`` rows).

A  primary (m = 1): D4_sigma - Wgreedy K6_sigma on the same evaluation targets (the training-target selection does not
   touch them). Verdict: t_lo > 0 'D4 ahead', CI contains 0 'no difference detected', t_hi < 0 'reversed'.
   Descriptive: full sigma protocol (units + sigma-rule training targets) D4 - frozen D4 under sigma (Stage 5x rob),
   D4_sigma - random_sigma,
   D4_sigma - teacher_sigma, difference in differences (D4_sigma - K6_sigma) - (D4 - K6) at the default profile, band-wise
   D4_sigma - K6_sigma.
B  primary (m = 2, Bonferroni over u in {0.2, 0.4}): W-greedy K6 - value_PE(u). Verdict per u: bonf_lo > 0 'gap persists',
   else 'gap not established'. Sensitivity (m = 2): value_PE(u) - value_PE(0.3) (stored Stage 4 U1). Descriptive: the same
   two contrasts and learner - random for value_none, REINFORCE (PPO form), multi-epoch PPO; band-wise value_PE(u) - value_PE(0.3).
C  primary (m = 1): D4_uniform - Wgreedy K6_uniform (verdict as A). Pool effect (m = 3): X_uniform - X_bridge for random,
   W-greedy K6, tight D4 (stored Stage 1 / Stage 4 bundles). Descriptive: DiD vs the default pool, D4_uniform - teacher_uniform.
Verdicts are WITHHELD ('withheld: equivalence not established') unless the equivalence check of the experiment passed
(results/mlj_s6_r_mlj_s6_pilot_<rtx|g2>_equivcheck.json ok under the current producer digest; plan §6).

CLI (from direction5):  python -m mlj_stage6.analysis <A|B|C> --registry R --out-prefix P ;  ... report --out results/mlj_s6_r_mlj_s6_report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4
from mlj_stage5 import analysis as AN5

BANDS, HIT = AN4.BANDS, AN4.HIT
S1, S2, S4, S5X = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s2_r_mlj_s2', 'results/mlj_s4_r_mlj_s4', 'results/mlj_s5x_r_mlj_s5x'
SEEDS = list(range(20))
effect, contrast, Arm, control = AN4.effect, AN4.contrast, AN4.Arm, AN4.control
DEFAULT = {'random': S1 + '_b1_random_seed{s}', 'wgreedy_K6': S1 + '_matched_greedy_W_k6_seed{s}',
           'dagger_tight_D4': S4 + '_bud_dagger_tight_D4_seed{s}'}
B_REF = {'value_fiedler': S4 + '_bud_value_fiedler_U1_seed{s}', 'value_none': S1 + '_b1_value_none_seed{s}',
         'reinforce_pf': S1 + '_b1_ppo_seed{s}', 'ppo_me': S2 + '_a5final_seed{s}'}
ROB_D4 = S5X + '_rob_dagger_tight_D4_seed{s}'
# equivalence evidence per experiment (review S3): (server, pilot item) pairs, all must be ok under the current digest.
# A: the real-seed D4 run is the C (pool bridge) one; the tolerance wrapper's training path is covered by the rtx
# tightpair (A eps = TOL vs frozen bud_run) and its s4a2train selection path by the rtx selection item (seeds 0-19).
FULL_PROTOCOL_NOTE = ('D4 under the full sigma protocol (sigma residual units AND the sigma-rule training-target selection: '
                      '18-30 of the 48 Stage 4 D4 targets kept, selection_check.py) minus the frozen default-protocol D4 '
                      'evaluated under sigma; the difference is not attributable to the residual units alone')
EQUIV_ITEMS = {'A': (('rtx', 'equivcheck'), ('rtx', 'tightpair'), ('rtx', 'selection')),
               'B': (('g2', 'equivcheck'), ('g2', 'valuepair')),
               'C': (('rtx', 'equivcheck'), ('rtx', 'tightpair'))}


def verdict3(e):
    lo, hi = e.get('t_lo', np.nan), e.get('t_hi', np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'insufficient_data'
    return 'D4 ahead' if lo > 0 else ('reversed' if hi < 0 else 'no difference detected')


def equivalence(exp, root):
    """All equivalence items of `exp` present, ok and written under the current Stage 6 producer digest. A failed or
    missing item never stops the analysis: the verdicts are then printed as 'withheld' (review S5)."""
    from mlj_stage6 import common as C
    items = {}
    for srv, it in EQUIV_ITEMS[exp]:
        p = Path(root) / f'results/mlj_s6_r_mlj_s6_pilot_{srv}_{it}.json'
        if not p.exists():
            items[f'{srv}_{it}'] = {'ok': False, 'reason': f'{p.name} absent'}; continue
        d = json.loads(p.read_text())
        items[f'{srv}_{it}'] = {'ok': bool(d.get('ok')) and d.get('producer_digest') == C.source_digest(),
                                'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    return {'ok': all(v['ok'] for v in items.values()), 'items': items}


def load(reg, root):
    arms = {}
    for e in reg['entries']:
        key = e['arm'] if e.get('band') in (None, '') else f'{e["arm"]}@{e["band"]}'
        arms.setdefault(key, Arm(key)).add(e['seed'], AN4.read_targets(e['prefix'], root))
    return arms


def band_effects(a, b, seeds, cid):
    """Per band: mean over seeds of (rate_a - rate_b) on connected targets, bootstrap / paired-t CI (descriptive)."""
    rows = []
    for j, band in enumerate(BANDS):
        v = []
        for s in seeds:
            if s in a.t and s in b.t:
                da, db = (d[d.g0_connected == 1] if 'g0_connected' in d else d for d in (a.t[s], b.t[s]))
                v.append(100.0 * (da[HIT[j]] >= 0).mean() - 100.0 * (db[HIT[j]] >= 0).mean())
        rows.append(effect(v, None, id=cid, band=band, family='bandwise'))
    return rows


def rob_sigma(conn, root):
    """Frozen tight D4 under the sigma profile (Stage 5x rob; first hits recomputed there with the float32 band test)."""
    a = Arm('dagger_tight_D4_frozen_sigma')
    for s in SEEDS:
        f = Path(root) / (ROB_D4.format(s=s) + '_profile_targets.csv')
        if f.exists():
            d = pd.read_csv(f); d = d[d.profile == 'sigma']
            if 'W_min' not in d:                     # the rob profile table stores first hits only
                d = d.assign(W_min=np.nan)
            a.add(s, d.assign(g0_connected=d.target_id.isin(conn.get(s, set())).astype(int)))
    return a


def paired(a, b):
    return sorted(set(a.t) & set(b.t))


def an_A(reg, root, eq):
    conn = AN5.connected(root); arms = load(reg, root)
    rows, ver, bands = [], [], []
    d4, k6 = arms.get('dagger_tight_D4'), arms.get('wgreedy_K6')
    if d4 and k6:
        r = contrast(d4, k6, paired(d4, k6), 1, 'A_D4sigma_minus_K6sigma', 'A_main'); rows += r
        ver.append({**r[0], 'verdict': verdict3(r[0]) if eq['ok'] else 'withheld: equivalence not established',
                    'statistic': 'paired-t 95% (m = 1); bootstrap secondary'})
        bands += band_effects(d4, k6, paired(d4, k6), 'A_D4sigma_minus_K6sigma')
        dd, dk = control('D4', DEFAULT['dagger_tight_D4'], SEEDS, root, conn), control('K6', DEFAULT['wgreedy_K6'], SEEDS, root, conn)
        ss = sorted(set(paired(d4, k6)) & set(dd.t) & set(dk.t))
        did = (d4.series(ss) - k6.series(ss)) - (dd.series(ss) - dk.series(ss))
        rows.append(effect(did, None, id='A_DiD_sigma_minus_default', family='A_descriptive', a='D4-K6 @sigma', b='D4-K6 @default'))
    else:
        ver.append({'id': 'A_D4sigma_minus_K6sigma', 'verdict': 'insufficient_data'})
    fro = rob_sigma(conn, root)
    if d4 and fro.t:
        rows += contrast(d4, fro, paired(d4, fro), None, 'A_D4sigma_fullprotocol_minus_frozen', 'A_descriptive',
                         note=FULL_PROTOCOL_NOTE)
    for other in ('random', 'teacher_K8'):
        if d4 and other in arms:
            rows += contrast(d4, arms[other], paired(d4, arms[other]), None, f'A_D4sigma_minus_{other}', 'A_descriptive')
    lv = AN4.levels({**arms, fro.name: fro}, SEEDS)
    return {'verdict': pd.DataFrame(ver), 'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'levels': lv,
            'bands': pd.DataFrame(bands or [{'id': ''}])}


def an_B(reg, root, eq):
    conn = AN5.connected(root); arms = load(reg, root)
    k6 = control('wgreedy_K6', DEFAULT['wgreedy_K6'], SEEDS, root, conn)
    rnd = control('random', DEFAULT['random'], SEEDS, root, conn)
    rows, ver, bands = [], [], []
    for L, ref_pat in B_REF.items():
        ref = control(f'{L}@u0.3', ref_pat, SEEDS, root, conn)
        main = L == 'value_fiedler'
        for u in ('u0.2', 'u0.4'):
            x = arms.get(f'{L}@{u}')
            if x is None:
                if main:
                    ver.append({'id': f'B_K6_minus_{L}_{u}', 'verdict': 'insufficient_data'})
                continue
            r = contrast(k6, x, paired(k6, x), 2 if main else None, f'B_K6_minus_{L}_{u}', 'B_main' if main else 'B_descriptive')
            rows += r
            if main:
                e = r[0]
                v = ('gap persists' if e['bonf_lo'] > 0 else 'gap not established') if np.isfinite(e['bonf_lo']) else 'insufficient_data'
                ver.append({**e, 'verdict': v if eq['ok'] else 'withheld: equivalence not established',
                            'statistic': 'Bonferroni paired-t 95% (m = 2)'})
            if ref.t:
                rs = contrast(x, ref, paired(x, ref), 2 if main else None, f'B_{L}_{u}_minus_u0.3',
                              'B_sensitivity' if main else 'B_descriptive')
                rows += rs
                if main:
                    bands += band_effects(x, ref, paired(x, ref), f'B_{L}_{u}_minus_u0.3')
            rows += contrast(x, rnd, paired(x, rnd), None, f'B_{L}_{u}_minus_random', 'B_descriptive')
    lv = AN4.levels(arms, SEEDS)
    return {'verdict': pd.DataFrame(ver or [{'id': ''}]), 'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'levels': lv,
            'bands': pd.DataFrame(bands or [{'id': ''}])}


def an_C(reg, root, eq):
    conn = AN5.connected(root); arms = load(reg, root)
    rows, ver, bands = [], [], []
    d4, k6 = arms.get('dagger_tight_D4'), arms.get('wgreedy_K6')
    if d4 and k6:
        r = contrast(d4, k6, paired(d4, k6), 1, 'C_D4uniform_minus_K6uniform', 'C_main'); rows += r
        ver.append({**r[0], 'verdict': verdict3(r[0]) if eq['ok'] else 'withheld: equivalence not established',
                    'statistic': 'paired-t 95% (m = 1); bootstrap secondary'})
        bands += band_effects(d4, k6, paired(d4, k6), 'C_D4uniform_minus_K6uniform')
    else:
        ver.append({'id': 'C_D4uniform_minus_K6uniform', 'verdict': 'insufficient_data'})
    ctl = {k: control(f'{k}_bridge', p, SEEDS, root, conn) for k, p in DEFAULT.items()}
    for k in ('random', 'wgreedy_K6', 'dagger_tight_D4'):
        if k in arms and ctl[k].t:
            rows += contrast(arms[k], ctl[k], paired(arms[k], ctl[k]), 3, f'C_pool_effect_{k}', 'C_pool')
    if d4 and k6 and ctl['dagger_tight_D4'].t and ctl['wgreedy_K6'].t:
        ss = sorted(set(paired(d4, k6)) & set(ctl['dagger_tight_D4'].t) & set(ctl['wgreedy_K6'].t))
        did = (d4.series(ss) - k6.series(ss)) - (ctl['dagger_tight_D4'].series(ss) - ctl['wgreedy_K6'].series(ss))
        rows.append(effect(did, None, id='C_DiD_uniform_minus_bridge', family='C_descriptive', a='D4-K6 @uniform',
                           b='D4-K6 @bridge'))
    if d4 and 'teacher_K8' in arms:
        rows += contrast(d4, arms['teacher_K8'], paired(d4, arms['teacher_K8']), None, 'C_D4uniform_minus_teacher', 'C_descriptive')
    lv = AN4.levels(arms, SEEDS)
    return {'verdict': pd.DataFrame(ver), 'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'levels': lv,
            'bands': pd.DataFrame(bands or [{'id': ''}])}


def run(exp, registry, out_prefix, root='.'):
    from mlj_stage6 import common as C
    reg = json.loads(Path(registry).read_text())
    if reg.get('experiment') != exp:
        raise ValueError(f'registry of experiment {reg.get("experiment")}, not {exp}')
    for e in reg['entries']:                                   # inputs re-validated (Stage 6 validator)
        C.validate_bundle(Path(root) / (e['prefix'] + '_bundle.json'), 'mlj_s6_arm')
    eq = equivalence(exp, root)
    tables = {'A': an_A, 'B': an_B, 'C': an_C}[exp](reg, root, eq)
    seeds_used = sorted({e['seed'] for e in reg['entries']})
    tables['verdict'] = tables['verdict'].assign(        # review N4: scope of every verdict row
        n_seeds_completed=len(seeds_used), n_seeds_planned=len(SEEDS),
        subset=int(bool(reg.get('subset')) or len(seeds_used) < len(SEEDS)),
        equivalence_ok=int(eq['ok']))
    config = {'experiment': exp, 'registry_sha256': hashlib.sha256(Path(registry).read_bytes()).hexdigest(),
              'n_entries': len(reg['entries']), 'subset': reg.get('subset'), 'missing': len(reg.get('missing', [])),
              'excluded': len(reg.get('excluded', [])), 'invalid': len(reg.get('invalid', [])), 'equivalence': eq,
              'analysis_sha256': C.file_digest(__file__),
              'analysis_deps_sha256': {m: C.file_digest(f) for m, f in (('stage4_analysis', AN4.__file__),
                                                                         ('stage5_analysis', AN5.__file__))}}
    if C.preflight(out_prefix, 'mlj_s6_analysis', config):
        return
    C.write_artifacts(out_prefix, 'mlj_s6_analysis', config, tables, metadata={'equivalence': eq})


def report(out, root='.'):
    lines = ['# Stage 6 report (auto)', '']
    for exp in ('A', 'B', 'C'):
        p = Path(root) / f'results/mlj_s6_r_mlj_s6_{exp}_analysis_verdict.csv'
        lines.append(f'## {exp}')
        if not p.exists():
            lines += ['(analysis absent)', '']; continue
        v = pd.read_csv(p)
        cols = [c for c in ('id', 'mean', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi', 'ci_lo', 'ci_hi', 'n', 'verdict') if c in v]
        lines.append(v[cols].to_markdown(index=False, floatfmt='.2f')); lines.append('')
    Path(out).write_text('\n'.join(lines))
    print(f'report -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['A', 'B', 'C', 'report'])
    ap.add_argument('--registry'); ap.add_argument('--out-prefix'); ap.add_argument('--out'); ap.add_argument('--root', default='.')
    a = ap.parse_args(argv)
    if a.what == 'report':
        report(a.out, a.root)
    else:
        run(a.what, a.registry, a.out_prefix, a.root)


if __name__ == '__main__':
    main()
