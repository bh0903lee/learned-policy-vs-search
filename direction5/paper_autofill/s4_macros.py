#!/usr/bin/env python
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
RES = D5 / 'results'
OUT = D5 / 'paper_MLJ' / 'auto' / 'auto_s4.tex'
KEYS = D5 / 'paper_MLJ' / 'auto' / 'auto_s4_keys.csv'
P4 = 'mlj_s4_r_mlj_s4_'
P5 = 'mlj_s5_r_mlj_s5_'
P5X = 'mlj_s5x_r_mlj_s5x_'

GROUPS = {
    'gen': (P4 + 'gen_analysis_contrasts.csv', ['id'], 'contrast'),
    'orc': (P4 + 'orc_analysis_contrasts.csv', ['id'], 'contrast'),
    'orca': (P4 + 'orc_analysis_audit.csv', ['stratum', 'group'],
             {'ng': ('n_graphs', 'd'), 'na': ('n_affected', 'd'), 'rate': ('rate', 'pct0'), 'ub': ('ub95', 'pct0')}),
    'bud': ('mlj_s7_r_mlj_s7_bud20_contrasts.csv', ['id'], 'contrast'),
    'budl': ('mlj_s7_r_mlj_s7_bud20_levels.csv', ['arm'], 'level'),
    'steps': ('mlj_s7_r_mlj_s7_bud20_steps.csv', ['kind', 'id'], 'contrast'),
    'sv': ('mlj_s5_r_mlj_s5_sv_contrasts.csv', ['kind', 'id'], 'contrast'),
    'tr': ('mlj_s5_r_mlj_s5_tretrain_protocolrule.csv', ['kind', 'id'], 'contrast'),
    'trt': ('mlj_s5_r_mlj_s5_tretrain_protocolrule.csv', ['kind', 'id'], {'tci': (('t_lo', 't_hi'), 'ci')}),
    'lab': (P4 + 'lab_analysis_contrasts.csv', ['id'], 'contrast'),
    'fam': (P4 + 'fam_analysis_contrasts.csv', ['id'], 'contrast'),
    'famc': (P4 + 'fam_analysis_cells.csv', ['start', 'family'],
             {'wg': ('wgreedy', '.1f'), 'rnd': ('random', '.1f'), 'dag': ('dagger_tight', '.1f'),
              'val': ('value_fiedler', '.1f'), 'floor': ('floor', 'd'), 'ordn': ('order_nominal', 'd'),
              'ordb': ('order_bonferroni', 'd')}),
    'fama': (P4 + 'fam_analysis_aggregate.csv', ['set'],
             {'cells': ('n_cells', 'd'), 'ordn': ('order_holds_nominal', 'd'), 'ordb': ('order_holds_bonferroni', 'd'),
              'floor': ('n_floor', 'd'), 'ceil': ('n_ceiling', 'd')}),
    'cost': (P4 + 'cost_analysis_contrasts.csv', ['id'], 'contrast'),
    'costf': (P4 + 'cost_analysis_cost_frontier.csv', ['arm'],
              {'m': ('mean', '.1f'), 'ci': (('ci_lo', 'ci_hi'), 'ci'), 'calls': ('calls_mean', ',.0f'),
               'cpu': ('cpu_s_median', '.1f')}),
    'be': (P4 + 'cost_analysis_breakeven.csv', ['version'],
           {'targets': ('break_even_targets', ',.0f'), 'train': ('train_cost', ',.0f'),
            'search': ('search_cost', '.0f'), 'search1': ('search_cost', '.1f')}),
    'becpu': (P4 + 'rean_r4_breakeven.csv', ['version'],
              {'targets': ('break_even_targets', ',.0f'), 'train': ('train_cost', ',.0f')}),
    'head': (P4 + 'head_analysis_contrasts.csv', ['id'], 'contrast'),
    'c61': ('mlj_s5x_r_mlj_s5x_cost61_analysis_contrasts.csv', ['id'], 'contrast'),
    'be61': ('mlj_s5x_r_mlj_s5x_cost61_analysis_breakeven.csv', ['version'],
             {'targets': ('break_even_targets', ',.0f'), 'search1': ('search_cost', '.1f')}),
    'tdim': (P4 + 'tdim_tdim.csv', ['set'],
             {'pr': ('participation_ratio', '.2f'), 'mac': ('mean_abs_corr', '.2f'), 'd90': ('eff_dim_90', 'd')}),
    'tdimst': (P4 + 'tdim_selftest.csv', ['generator'], {'pr': ('participation_ratio', '.2f'), 'n': ('n', 'd')}),
    'presat': (P4 + 'rean_r1_presat.csv', ['band'], {'pct': ('pooled_share_pct', '.1f'), 'n': ('n_presat', 'd')}),
    'r1': (P4 + 'rean_r1_contrasts.csv', ['contrast', 'population'], 'contrast'),
    'r10': (P4 + 'rean_r10_contrasts.csv', ['contrast', 'population'], 'contrast'),
    'r8': (P4 + 'rean_r8_strata.csv', ['stratifier', 'stratum', 'quantity'], 'contrast'),
    'r5': (P4 + 'rean_r5_infer.csv', ['arm'], {'cpu': ('cpu_s_median', '.1f'), 'calls': ('calls_mean', ',.0f')}),
    'tols': ('mlj_s5_r_mlj_s5_tolscale.csv', ['metric'],
             {'sd': ('eps_over_sd', '.2f'), 'iqr': ('eps_over_iqr', '.2f'), 'n': ('n', 'd'),
              'sdmin': ('sd_min', '.2f'), 'sdmax': ('sd_max', '.2f'), 'iqrmin': ('iqr_min', '.2f'),
              'iqrmax': ('iqr_max', '.2f')}),
    'tch': ('mlj_s5_r_mlj_s5_teacher_steps.csv', ['kind', 'id'], 'contrast'),
    'tcur': ('mlj_s7_r_mlj_s7_tightcurrent.csv', ['kind', 'id'], 'contrast'),
    'fin': ('mlj_s5_r_mlj_s5_finalstate.csv', ['kind', 'id'], 'contrast'),
    'ppot': ('mlj_s2_r_mlj_s2_a5tune_spread.csv', ['id'], {'v': ('value', '.1f'), 'd': ('count', 'd')}),
    'consb': ('mlj_s1_r_mlj_s1_constr2_bandlevels.csv', ['L', 'arm', 'band'], {'m': ('mean', '.1f'), 'n': ('n', 'd')}),
    'witc': ('mlj_s1_r_mlj_s1_witness2_confirm.csv', ['band'],
             {k: (k, 'd') for k in ('n_targets', 'greedy_k6', 'wl1_k8', 'witness', 'le60', 'confirmed', 'missed',
                                    'unconfirmed', 'unconf_long', 'unconf_nowit')}),
    'rank': ('mlj_s2_r_mlj_s2_b4_analysis_contrasts.csv', ['id'], {'m': ('estimate', '.1f'), 'n': ('n_seeds', 'd')}),
    'a6': ('mlj_s3_r_mlj_s3_a6_analysis_contrasts.csv', ['id'],
           {'m': ('estimate', '.1f'), 'ms': ('estimate', '+.1f'), 'am': ('estimate', 'abs1'),
            'ci': (('boot95_low', 'boot95_high'), 'ci'), 'n': ('n_seeds', 'd'), 'np': ('n_pos', 'd')}),
    'b2': ('mlj_s2_r_mlj_s2_b2_analysis_contrasts.csv', ['id'],
           {'m': ('estimate', '.1f'), 'ms': ('estimate', '+.1f'), 'am': ('estimate', 'abs1'),
            'ci': (('boot95_low', 'boot95_high'), 'ci'), 'n': ('n_seeds', 'd')}),
    's6a': ('mlj_s6_r_mlj_s6_A_analysis_contrasts.csv', ['id'], 'contrast'),
    's6al': ('mlj_s6_r_mlj_s6_A_analysis_levels.csv', ['arm'], 'level'),
    's6b': ('mlj_s6_r_mlj_s6_B_analysis_contrasts.csv', ['id'], 'contrast'),
    's6x': ('mlj_s6_r_mlj_s6_A_analysis_contrasts.csv', ['id'],
            {'tci': (('t_lo', 't_hi'), 'ci'), 'la': ('level_a', '.1f'), 'lb': ('level_b', '.1f')}),
    's6y': ('mlj_s6_r_mlj_s6_B_analysis_contrasts.csv', ['id'],
            {'tci': (('t_lo', 't_hi'), 'ci'), 'la': ('level_a', '.1f'), 'lb': ('level_b', '.1f')}),
    's6c': ('mlj_s6_r_mlj_s6_C_analysis_contrasts.csv', ['id'], 'contrast'),
    's6cl': ('mlj_s6_r_mlj_s6_C_analysis_levels.csv', ['arm'], 'level'),
    's6z': ('mlj_s6_r_mlj_s6_C_analysis_contrasts.csv', ['id'],
            {'tci': (('t_lo', 't_hi'), 'ci'), 'la': ('level_a', '.1f'), 'lb': ('level_b', '.1f'), 'am': ('mean', 'abs1')}),
    'sat': (P5 + 'sat_analysis_contrasts.csv', ['id'], 'contrast'),
    'satx': (P5 + 'sat_analysis_contrasts.csv', ['id'], {'am': ('mean', 'abs1'), 'tci': (('t_lo', 't_hi'), 'ci')}),
    'satl': (P5 + 'sat_analysis_levels.csv', ['arm'], 'level'),
    'sats': (P5 + 'sat_analysis_saturation.csv', ['learner'],
             {'m': ('mean', '.1f'), 'ms': ('mean', '+.1f'), 'ci90': (('ci90_lo', 'ci90_hi'), 'ci'),
              'ci95': (('ci95_lo', 'ci95_hi'), 'ci'), 'n': ('n', 'd'), 'margin': ('margin_pp', '.0f')}),
    'satc': (P5 + 'sat_analysis_cpu.csv', ['arm'],
             {'calls': ('train_oracle_calls_mean', ',.0f'), 'coll': ('collect_calls_mean', ',.0f'),
              'teach': ('teacher_calls_mean', ',.0f'), 'cpuh': ('train_cpu_h_mean', '.1f'), 'n': ('n', 'd')}),
    'srch': (P5 + 'srch_analysis_contrasts.csv', ['id'], 'contrast'),
    'srchx': (P5 + 'srch_analysis_contrasts.csv', ['id'], {'am': ('mean', 'abs1'), 'tci': (('t_lo', 't_hi'), 'ci')}),
    'srchk': (P5 + 'srch_analysis_crossover.csv', ['learner'], {'k': ('K_star', '.1f'), 'ci': (('ci_lo', 'ci_hi'), 'ci')}),
    'kstar': (P5 + 'kstar_budget.csv', ['arm'], {'k': ('K_star', '.1f'), 'ci': (('ci_lo', 'ci_hi'), 'ci'), 'lev': ('level', '.1f'), 'cihi': ('ci_hi', '.1f'), 'cens': ('censor', 'raw')}),
    'famb': (P5 + 'famb_analysis_contrasts.csv', ['id'], 'contrast'),
    'fambm': (P5 + 'famb_analysis_family_means.csv', ['id'], 'contrast'),
    'fambc': (P5 + 'famb_analysis_cells.csv', ['start', 'family'],
              {'wg': ('wgreedy', '.1f'), 'rnd': ('random', '.1f'), 'd1': ('dagger_tight_1x', '.1f'),
               'd4': ('dagger_tight_D4', '.1f'), 'floor': ('floor', 'd')}),
    'realb': (P5 + 'realb_analysis_pooled.csv', ['learner', 'reference', 'start'],
              {'m': ('mean_of_network_means', '.1f'), 'am': ('mean_of_network_means', 'abs1'),
               'ci': (('two_level_ci_lo', 'two_level_ci_hi'), 'ci'), 'np': ('n_positive', 'd'),
               'nn': ('n_networks', 'd'), 'p': ('sign_flip_p', '.3g')}),
    'realbc': (P5 + 'realb_analysis_contrasts.csv', ['id'], 'contrast'),
    'realbcx': (P5 + 'realb_analysis_contrasts.csv', ['id'], {'am': ('mean', 'abs1'), 'tci': (('t_lo', 't_hi'), 'ci')}),
    'realbl': (P5 + 'realb_analysis_levels.csv', ['network', 'start', 'method'], {'m': ('mean', '.1f'), 'n': ('count', 'd')}),
    'diag': (P5 + 'diag_analysis_contrasts.csv', ['id'],
             {'pp': ('mean', 'pct1'), 'ppci': (('ci_lo', 'ci_hi'), 'cipct'), 'r3': ('mean', '.3f'),
              'r3ci': (('ci_lo', 'ci_hi'), 'ci3'), 'np': ('n_pos', 'd'), 'n': ('n', 'd')}),
    'diagr': (P5 + 'diag_analysis_ranking.csv', ['scorer', 'source', 'metric'],
              {'pct': ('mean', 'pct1'), 'r3': ('mean', '.3f')}),
    'diagk': (P5 + 'diag_analysis_kequiv.csv', ['scorer'], {'k': ('k_equiv', '.1f')}),
    'diagp': (P5 + 'diag_analysis_replay.csv', ['name', 'metric'],
              {'r3': ('mean', '.3f'), 'pct': ('mean', 'pct1'), 'v1': ('mean', '.1f')}),
    'fresh': (P5X + 'fresh_analysis_contrasts.csv', ['id'], 'contrast'),
    'freshx': (P5X + 'fresh_analysis_contrasts.csv', ['id'], {'tci': (('t_lo', 't_hi'), 'ci')}),
    'freshl': (P5X + 'fresh_analysis_levels.csv', ['arm'], 'level'),
    'bandre': (P5X + 'bandre_analysis_contrasts.csv', ['id'], 'contrast'),
    'rob': (P5X + 'rob_analysis_decisions.csv', ['view', 'cell'],
            {'m': ('mean', '.1f'), 'ms': ('mean', '+.1f'), 'am': ('mean', 'abs1'),
             'bci': (('bonf_lo', 'bonf_hi'), 'ci'), 'n': ('n', 'd')}),
    'robl': (P5X + 'rob_analysis_levels.csv', ['view', 'cell', 'arm'], {'m': ('mean', '.1f')}),
    'svs': (P5X + 'svb_sym.csv', ['kind', 'id'], 'contrast'),
    'svsx': (P5X + 'svb_sym.csv', ['kind', 'id'], {'tci': (('t_lo', 't_hi'), 'ci'), 'calls': ('calls_1pkT', ',.0f')}),
    'scr': (P5X + 'screen_vs_search.csv', ['kind', 'id'], 'contrast'),
    'scrx': (P5X + 'screen_vs_search.csv', ['kind', 'id'],
             {'am': ('mean', 'abs1'), 'tci': (('t_lo', 't_hi'), 'ci'), 'calls': ('calls_1pKp1T', ',.0f'),
              'callsrun': ('calls_as_run', ',.0f')}),
    'svf': ('mlj_s7_r_mlj_s7_svfresh_analysis.csv', ['seeds', 'kind', 'id'], 'contrast'),
    'svfx': ('mlj_s7_r_mlj_s7_svfresh_analysis.csv', ['seeds', 'kind', 'id'],
             {'tci': (('t_lo', 't_hi'), 'ci'), 'am': ('mean', 'abs1'), 'calls': ('calls_accounting', ',.0f')}),
    'p40': ('mlj_s7_r_mlj_s7_pooled40.csv', ['set', 'kind', 'id'], 'contrast'),
    'p40x': ('mlj_s7_r_mlj_s7_pooled40.csv', ['set', 'kind', 'id'],
             {'tci': (('t_lo', 't_hi'), 'ci'), 'am': ('mean', 'abs1'), 'targets': ('n_targets', ',.0f'),
              'nz': ('n_tie', 'd'), 'nn': ('n_neg', 'd')}),
    'sctl': ('mlj_s7_r_mlj_s7_screen_ctrl.csv', ['set', 'kind', 'id'], 'contrast'),
    'sctlx': ('mlj_s7_r_mlj_s7_screen_ctrl.csv', ['set', 'kind', 'id'],
              {'tci': (('t_lo', 't_hi'), 'ci'), 'am': ('mean', 'abs1')}),
    'rev2': ('mlj_s7_r_mlj_s7_rev2.csv', ['exp', 'kind', 'id'], 'contrast'),
    'rev2x': ('mlj_s7_r_mlj_s7_rev2.csv', ['exp', 'kind', 'id'],
              {'tci': (('t_lo', 't_hi'), 'ci'), 'am': ('mean', 'abs1'), 'nci': (('ci_lo', 'ci_hi'), 'nci')}),
    'rev2c': ('mlj_s7_r_mlj_s7_rev2.csv', ['exp', 'kind', 'id'],
              {'above': ('n_above', 'd'), 'zero': ('n_zero', 'd'), 'below': ('n_below', 'd'), 'cells': ('n_cells', 'd')}),
    'rev2t': ('mlj_s7_r_mlj_s7_rev2.csv', ['exp', 'kind', 'id'],
              {'cpu': ('mean', '.1f'), 'calls': ('oracle_calls', ',.0f'), 'percall': ('cpu_per_call_s', '.2f')}),
    'rev2l': ('mlj_s7_r_mlj_s7_rev2_localcpu.csv', ['id'],
              {'local': ('cpu_local', '.1f'), 'signed': ('cpu_signed', '.1f'), 'diff': ('cpu_diff', '.1f')}),
    'rev2g': ('mlj_s7_r_mlj_s7_rev2_gridcells.csv', ['cell'],
              dict([('n', ('n_seeds', 'd'))] +
                   [(f'l_{a}', (f'level_{a}', '.1f')) for a in ('D4', 'sv_k2', 'sv_k4', 'K6', 'K12', 'K16', 'K32')] +
                   [(f'{c}', (c, '+.1f')) for c in ('sv_k2-K6', 'sv_k2-K12', 'sv_k4-K12', 'sv_k4-K16', 'sv_k4-K32', 'D4-K6')] +
                   [(f'{c}:a', (c, 'abs1')) for c in ('sv_k2-K6', 'sv_k2-K12', 'sv_k4-K12', 'sv_k4-K16', 'sv_k4-K32', 'D4-K6')] +
                   [(f'{c}:bci', ((f'{c}_bonf_lo', f'{c}_bonf_hi'), 'ci'))
                    for c in ('sv_k2-K6', 'sv_k2-K12', 'sv_k4-K12', 'sv_k4-K16', 'sv_k4-K32', 'D4-K6')])),
    'gspan': ('mlj_s7_r_mlj_s7_gridspan.csv', ['id'],
              {'degmin': ('deg_min', '.1f'), 'degmax': ('deg_max', '.1f'), 'sizemin': ('size_min', '.1f'),
               'sizemax': ('size_max', '.1f'), 'edges': ('edges', 'd'), 'density': ('density', '.2f'),
               'eps': ('edges_per_step', '.0f')}),
    'gridb': (P5 + 'gridb_analysis_contrasts.csv', ['id'], 'contrast'),
    'gridbx': (P5 + 'gridb_analysis_contrasts.csv', ['id'], {'tci': (('t_lo', 't_hi'), 'ci'), 'am': ('mean', 'abs1')}),
    'gridbl': (P5 + 'gridb_analysis_levels.csv', ['cell', 'arm'], 'level'),
    'gridbs': ('mlj_s7_r_mlj_s7_gridb_summary.csv', ['id'],
               {'min': ('min', '+.1f'), 'max': ('max', '+.1f'), 'mina': ('min_abs', '.1f'), 'maxa': ('max_abs', '.1f'),
                'nabove': ('nom_above', 'd'), 'nbelow': ('nom_below', 'd'), 'aabove': ('adj_above', 'd'),
                'abelow': ('adj_below', 'd'), 'cells': ('n_cells', 'd')}),
    'gridbf': ('mlj_s7_r_mlj_s7_gridb_frozen.csv', ['id'],
               {'m': ('frozen_minus_wgreedy_K6', '+.1f'), 'min': ('min', '+.1f'), 'max': ('max', '+.1f'),
                'npos': ('n_pos', 'd'), 'nneg': ('n_neg', 'd'), 'n200abs': ('n200_max_abs_D4_minus_frozen', '.1f')}),
    'chance': ('mlj_s2_r_mlj_s2_b4_top1_chance.csv', ['id'],
               {'m': ('estimate', '.1f'), 'ci': (('boot95_low', 'boot95_high'), 'ci'), 'n': ('n_seeds', 'd'),
                'states': ('n_states_total', ',.0f'), 'tied': ('tied_min_frac', 'pct0')}),
    'c1': ('mlj_s2_r_mlj_s2_c1_analysis_contrasts.csv', ['id'],
           {'m': ('estimate', '.1f'), 'ms': ('estimate', '+.1f'), 'ci': (('boot95_low', 'boot95_high'), 'ci'),
            'np': ('n_pos', 'd'), 'n': ('n_seeds', 'd')}),
    'router': ('exp_d5_30_uni_summary.csv', ['band'],
               {'save': ('save_pct', '.0f'), 'dsat': ('router_minus_greedy_sat', '+.1f'),
                'adsat': ('router_minus_greedy_sat', 'abs1'), 'k': ('greedy_k', '.0f')}),
    'act': ('exp_d5_16_act_summary.csv', ['source', 'action_set'], {'n': ('n', 'd'), 'pct': ('feasible_pct', '.0f')}),
    'b1': ('mlj_s7_r_mlj_s7_b1.csv', ['kind', 'id'],
           {'m': ('mean', '.1f'), 'ms': ('mean', '+.1f'), 'ci': (('ci_lo', 'ci_hi'), 'ci'),
            'sci': (('ci_lo', 'ci_hi'), 'sci'), 'np': ('n_pos', 'd'), 'nz': ('n_tie', 'd'), 'nn': ('n_neg', 'd'),
            'n': ('n', 'd'), 'min': ('min_seed', '.1f'), 'max': ('max_seed', '.1f'), 'mlo': ('mean_lo', '.1f'),
            'mhi': ('mean_hi', '.1f'), 'npmin': ('n_pos_min', 'd')}),
}


def fmt(v, spec):
    v = float(v)
    if math.isnan(v):
        raise ValueError('NaN')
    if spec == 'd':
        if abs(v - round(v)) > 1e-9:
            raise ValueError(f'non-integer {v}')
        return f'{int(round(v))}'
    if spec == 'pct0':
        return f'{100 * v:.0f}'
    if spec == 'pct1':
        return f'{100 * v:.1f}'
    if spec == 'abs1':
        return f'{abs(v):.1f}'
    s = format(v, spec)
    return s.replace(',', '{,}')


def ci(lo, hi):
    return f'[{fmt(lo, ".1f")},{fmt(hi, ".1f")}]'


def rows_of(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def main():
    out, keys, srcs = {}, [], {}
    for g, (fn, kc, kind) in GROUPS.items():
        p = RES / fn
        srcs[fn] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for i, r in enumerate(rows_of(p)):
            rid = '/'.join(r[c] for c in kc)
            def put(field, val):
                k = f'{g}:{rid}:{field}'
                if k in out:
                    raise SystemExit(f'duplicate key {k}')
                out[k] = val; keys.append((k, val, fn, i + 2))
            try:
                if kind == 'contrast' or kind == 'level':
                    m = r['mean']
                    if m in ('', 'nan'):
                        continue
                    put('m', fmt(m, '.1f'))
                    put('ms', ('+' if float(m) > 0 else '') + fmt(m, '.1f'))
                    if r.get('ci_lo', '') not in ('', 'nan'):
                        put('ci', ci(r['ci_lo'], r['ci_hi']))
                    put('n', fmt(r['n'], 'd'))
                    if kind == 'contrast':
                        if r.get('n_pos', '') not in ('', 'nan'):
                            put('np', fmt(r['n_pos'], 'd'))
                        if r.get('bonf_lo', '') not in ('', 'nan'):
                            put('bci', ci(r['bonf_lo'], r['bonf_hi']))
                else:
                    for field, (col, spec) in kind.items():
                        if spec in ('ci', 'cipct', 'ci3', 'nci', 'sci'):
                            if r.get(col[0], '') not in ('', 'nan'):
                                if spec == 'nci':
                                    put(field, ci(-float(r[col[1]]), -float(r[col[0]])))
                                elif spec == 'ci':
                                    put(field, ci(r[col[0]], r[col[1]]))
                                elif spec == 'sci':
                                    put(field, f'[{fmt(r[col[0]], "+.1f")},{fmt(r[col[1]], "+.1f")}]')
                                elif spec == 'cipct':
                                    put(field, f'[{100 * float(r[col[0]]):.1f},{100 * float(r[col[1]]):.1f}]')
                                else:
                                    put(field, f'[{float(r[col[0]]):.3f},{float(r[col[1]]):.3f}]')
                        elif spec == 'raw':
                            put(field, r[col].replace('_', '-'))
                        elif r.get(col, '') not in ('', 'nan'):
                            put(field, fmt(r[col], spec))
            except (ValueError, KeyError) as e:
                raise SystemExit(f'{fn} row {i + 2}: {e}')
    diag = rows_of(RES / (P4 + 'bud_analysis_diagnostics.csv'))
    srcs[P4 + 'bud_analysis_diagnostics.csv'] = hashlib.sha256((RES / (P4 + 'bud_analysis_diagnostics.csv')).read_bytes()).hexdigest()[:16]
    acc = {}
    for r in diag:
        m = float(r['mult']); tag = f"{r['method']}_{r['axis']}{('%g' % m).replace('0.25', 'q')}"
        acc.setdefault(tag, []).append((float(r['train_oracle_calls'] or 'nan'), float(r['train_cpu_s'] or 'nan')))
    for tag, v in sorted(acc.items()):
        calls = [a for a, _ in v if not math.isnan(a)]; cpu = [b for _, b in v if not math.isnan(b)]
        for field, val in (('calls', sum(calls) / len(calls) if calls else None), ('cpuh', sum(cpu) / len(cpu) / 3600 if cpu else None)):
            if val is None:
                continue
            k = f'budtrain:{tag}:{field}'
            out[k] = fmt(val, ',.0f' if field == 'calls' else '.1f'); keys.append((k, out[k], P4 + 'bud_analysis_diagnostics.csv', 0))
    for fn, g in (('mlj_s3_r_mlj_s3_a7xe_analysis_contrasts.csv', 'e1'), ('mlj_s3_r_mlj_s3_a7xe_analysis_levels.csv', 'e1l')):
        p = RES / fn; srcs[fn] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for i, r in enumerate(rows_of(p)):
            if 'N2000' not in r['cell']:
                continue
            if g == 'e1':
                if r['estimator'] != 'primary' or not r['table'].endswith('-E1'):
                    continue
                base = f"e1:{r['cell']}/{r['kind']}"
                vals = {'m': fmt(r['estimate'], '.1f'), 'ms': ('+' if float(r['estimate']) > 0 else '') + fmt(r['estimate'], '.1f'),
                        'ci': ci(r['boot95_low'], r['boot95_high']), 'np': fmt(r['n_pos'], 'd'), 'n': fmt(r['n_seeds'], 'd')}
                if r.get('boot_bonf_low', '') not in ('', 'nan'):
                    vals['bci'] = ci(r['boot_bonf_low'], r['boot_bonf_high'])
            else:
                base = f"e1l:{r['cell']}/{r['arm']}/{r['band']}"
                vals = {'m': fmt(r['mean_sat_pp'], '.1f'), 'n': fmt(r['n_seeds'], 'd')}
            for f, v in vals.items():
                k = f'{base}:{f}'
                if k in out:
                    raise SystemExit(f'duplicate key {k}')
                out[k] = v; keys.append((k, v, fn, i + 2))
    BANDS12 = ['u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1']
    for cell in sorted({k.split(':')[1].split('/')[0] for k in out if k.startswith('e1l:')}):
        vals = [out.get(f'e1l:{cell}/G0_already_satisfied/{b}:m') for b in BANDS12]
        if all(v is not None for v in vals):
            k = f'e1presat:{cell}:mean12'
            out[k] = fmt(sum(float(v) for v in vals) / 12, '.1f'); keys.append((k, out[k], 'mlj_s3_r_mlj_s3_a7xe_analysis_levels.csv (mean of the 12 band rows, arm G0_already_satisfied)', 0))
    gm = json.loads((RES / (P4 + 'gen_analysis_manifest.json')).read_text())
    out['genverdict'] = gm['metadata']['verdict']; keys.append(('genverdict', out['genverdict'], P4 + 'gen_analysis_manifest.json', 0))

    def addk(k, v, fn, row=0):
        if k in out:
            raise SystemExit(f'duplicate key {k}')
        out[k] = v; keys.append((k, v, fn, row))

    def src(fn):
        srcs[fn] = hashlib.sha256((RES / fn).read_bytes()).hexdigest()[:16]
        return rows_of(RES / fn)

    fn = P5 + 'sat_analysis_breakeven.csv'
    for i, r in enumerate(src(fn)):
        acc = {'W-greedy charged 1 + (K+1) T': 'Kp1', 'W-greedy charged 1 + (K) T': 'K'}[r['accounting']]
        if r['status'] == 'defined':
            addk(f"satbe:{r['arm']}/{acc}:targets", fmt(r['break_even_targets'], ',.0f'), fn, i + 2)
            addk(f"satbe:{r['arm']}/{acc}:search1", fmt(r['search_cost'], '.1f'), fn, i + 2)
            addk(f"satbe:{r['arm']}/{acc}:search1r", fmt(r['search_cost'], '.0f'), fn, i + 2)
        addk(f"satbe:{r['arm']}/{acc}:train", fmt(r['train_cost'], ',.0f'), fn, i + 2)
    fn = P5 + 'kstar_budget.csv'; kr = src(fn)
    addk('kstarsum:all:arms', str(len(kr)), fn)
    addk('kstarsum:all:max', fmt(max(float(r['K_star']) for r in kr), '.1f'), fn + ' (max K_star over all rows)')
    addk('kstarsum:all:maxhi', fmt(max(float(r['ci_hi']) for r in kr), '.1f'), fn + ' (max ci_hi over all rows)')
    fn = P5 + 'srch_analysis_curve.csv'; seen = set()
    for i, r in enumerate(src(fn)):
        if r['arm'] not in seen:
            seen.add(r['arm']); addk(f"srchc:{r['arm']}:calls", fmt(r['calls_mean'], ',.0f'), fn, i + 2)
    cells = {(r['start'], r['family']): int(r['floor']) for r in src(P5 + 'famb_analysis_cells.csv')}
    cnt = {}
    fn = P5 + 'famb_analysis_contrasts.csv'
    for r in src(fn):
        if not r['id'].startswith('C1p_') or r['pairs'] != 'all':
            continue
        lo, hi = float(r['bonf_lo']), float(r['bonf_hi'])
        dec = 'wgahead' if lo > 0 else ('dahead' if hi < 0 else 'level')
        fl = 'floor' if cells[(r['start'], r['target_family'])] else 'nofloor'
        for k in (f'{dec}_{fl}', dec, fl, 'cells'):
            cnt[k] = cnt.get(k, 0) + 1
    for k in ('wgahead_floor', 'wgahead_nofloor', 'level_floor', 'level_nofloor', 'dahead_floor', 'dahead_nofloor',
              'wgahead', 'level', 'dahead', 'floor', 'nofloor', 'cells'):
        addk(f'fambn:bonf:{k}', str(cnt.get(k, 0)), fn + ' (C1p rows, Bonferroni m=14, floor from cells.csv)')
    fn = P5 + 'realb_analysis_decisions.csv'; dec = src(fn)
    nets = sorted({r['network'] for r in dec}); allcells = sorted({(r['network'], r['start']) for r in dec})
    fl = {(r['network'], r['start']) for r in src(P5 + 'realb_analysis_floor.csv')}
    addk('realbn:all:networks', str(len(nets)), fn); addk('realbn:all:cells', str(len(allcells)), fn)
    addk('realbn:all:floor', str(len(fl & set(allcells))), P5 + 'realb_analysis_floor.csv')
    addk('realbn:all:nofloor', str(len(set(allcells) - fl)), fn)
    cnt = {}
    for r in dec:
        if (r['network'], r['start']) in fl:
            continue
        k = f"{r['learner']}/{r['reference']}"
        cnt.setdefault(k, {'below': 0, 'indistinguishable': 0, 'above': 0})
        _lab = {'below': 'below', 'indistinguishable': 'indistinguishable', 'exceeds': 'above', 'above': 'above'}
        if r['decision'] not in _lab:
            raise ValueError(f"realb decision label {r['decision']!r} not counted (missing / insufficient_data)")
        d = _lab[r['decision']]
        cnt[k][d] += 1
    for k, v in sorted(cnt.items()):
        for d, n in v.items():
            addk(f'realbn:{k}:{d}', str(n), fn + ' (non-floor cells)')
    fam_m = sorted({r['family_m'] for r in dec}); addk('realbn:all:m', fmt(fam_m[0], 'd'), fn)
    cnt = {}
    for r in dec:
        k = f"{r['learner']}/{r['reference']}"
        cnt.setdefault(k, {'below': 0, 'indistinguishable': 0, 'above': 0})
        _lab = {'below': 'below', 'indistinguishable': 'indistinguishable', 'exceeds': 'above', 'above': 'above'}
        if r['decision'] not in _lab:
            raise ValueError(f"realb decision label {r['decision']!r} not counted (missing / insufficient_data)")
        d = _lab[r['decision']]
        cnt[k][d] += 1
    for k, v in sorted(cnt.items()):
        for d, n in v.items():
            addk(f'realbnall:{k}:{d}', str(n), fn + ' (all cells)')
    fn = P5X + 'bandre_analysis_contrasts.csv'; cnt = {}
    for r in src(fn):
        if r['reference'] != 'wgreedy_K6' or r['id'].endswith('__rest'):
            continue
        c = cnt.setdefault(r['arm'], {'pos': 0, 'neg': 0, 'n': 0}); c['n'] += 1
        c['pos'] += float(r['ci_lo']) > 0; c['neg'] += float(r['ci_hi']) < 0
    for a, c in sorted(cnt.items()):
        for f, n in c.items():
            addk(f'bandren:{a}:{f}', str(int(n)), fn)
    fn = P5X + 'rob_analysis_decisions.csv'; cnt = {}
    for r in src(fn):
        cnt.setdefault(r['view'], {'exceeds': 0, 'indistinguishable': 0, 'below': 0, 'n': 0, 'm': r['family_m']})
        cnt[r['view']][r['decision']] += 1; cnt[r['view']]['n'] += 1
    for v, c in sorted(cnt.items()):
        for d, n in c.items():
            addk(f'robn:{v}:{d}', fmt(n, 'd'), fn)

    def _neg_ci(c):
        lo, hi = c.strip('[]').split(',')
        f = lambda x: ('%+.1f' % (-float(x))).lstrip('+') if abs(float(x)) > 0 else '0.0'
        return '[' + f(hi) + ',' + f(lo) + ']'
    FLIP = {'dagger_tight_D4_minus_wgreedy_K6': 'bud:gap_wgreedy_minus_dagger_tight_D4',
            'S4_D16_minus_wgreedy_K6': 'bud:gap_wgreedy_minus_S4_D16',
            'value_PE_D16_minus_wgreedy_K6': 'bud:gap_wgreedy_minus_value_fiedler_D16',
            'bc_tight_D4_minus_wgreedy_K6': 'bud:gap_wgreedy_minus_bc_tight_D4',
            'ppo_D16_minus_wgreedy_K6': 'bud:gap_wgreedy_minus_ppo_D16',
            'S4_D4_minus_wgreedy_K6': 'steps:step/wgreedy_K6_minus_S4_D4',
            'dagger_tight_D4_minus_expert': 'tch:step/wl1greedy_K8_minus_dagger_tight_D4',
            'fin_dagger_tight_D4_minus_wgreedy_K6': 'fin:step/wgreedy_K6_minus_dagger_tight_D4'}
    src_of = {k: (fn, row) for k, v, fn, row in keys}
    for new, old in FLIP.items():
        fn, row = src_of[old + ':m']
        addk(f'flip:{new}:ms', '%+.1f' % (-float(out[old + ':m'])), fn, row)
        addk(f'flip:{new}:ci', _neg_ci(out[old + ':ci']), fn, row)
        if old + ':bci' in out:
            addk(f'flip:{new}:bci', _neg_ci(out[old + ':bci']), fn, row)

    fx = 'mlj_s7_r_mlj_s7_exactsigns_s5.csv'
    pos = {k: i for i, (k, _, _, _) in enumerate(keys)}
    for xrow, r in enumerate(src(fx), start=2):
        k = f"{r['group']}:{r['rid']}:{r['field']}"
        if k not in out:
            continue
        if out[k] != fmt(r['stored_n_pos'], 'd') or GROUPS[r['group']][0] != r['source']:
            raise SystemExit(f'{fx}: {k} stored count {r["stored_n_pos"]} / source {r["source"]} does not match {out[k]}')
        out[k] = fmt(r['n_pos'], 'd')
        i = pos[k]; keys[i] = (k, out[k], fx + ' (exact ties; ' + r['source'] + ')', xrow)

    fx4 = 'mlj_s7_r_mlj_s7_exactsigns_s4.csv'
    for xrow, r in enumerate(src(fx4), start=2):
        k = f"gen:{r['id']}:np"
        if r['experiment'] != 'gen' or k not in out:
            continue
        if out[k] != fmt(r['stored_n_pos'], 'd'):
            raise SystemExit(f'{fx4}: {k} stored count {r["stored_n_pos"]} does not match {out[k]}')
        out[k] = fmt(r['n_pos'], 'd')
        i = pos[k]; keys[i] = (k, out[k], fx4 + ' (exact ties; ' + GROUPS['gen'][0] + ')', xrow)

    exact = {}
    for r in rows_of(RES / fx4):
        exact[f"{r['experiment']}:{r['id']}:np"] = (r['n_pos'], r['n'])
    for r in rows_of(RES / fx):
        exact[f"{r['group']}:{r['rid']}:{r['field']}"] = (r['n_pos'], r['n'])
    same = {k: v for k, v in exact.items() if k in out and out.get(k[:-2] + 'n', fmt(v[1], 'd')) == fmt(v[1], 'd')}
    bad = [(k, out[k], v[0]) for k, v in same.items() if out[k] != fmt(v[0], 'd')]
    if bad:
        raise SystemExit('np keys differ from exact sign counts: ' + '; '.join(f'{k}={a} (exact {b})' for k, a, b in bad))
    print(f'exact-sign check: {len(same)} np keys match ({sum(k in out for k in exact) - len(same)} with other n skipped)')

    L = ['% GENERATED by paper_autofill/s4_macros.py -- do not edit. Sources (sha256[:16]):']
    L += [f'%   {f}  {h}' for f, h in sorted(srcs.items())]
    L += [r'\makeatletter',
          r'\newcommand{\SfV}[1]{\ifcsname sfv@#1\endcsname\csname sfv@#1\endcsname\else\errmessage{auto_s4: unknown key #1}\fi}']
    for k, v in out.items():
        if any(c in k for c in '\\{}%#'):
            raise SystemExit(f'bad key {k}')
        L.append(r'\expandafter\def\csname sfv@' + k + r'\endcsname{' + v + '}')
    L.append(r'\makeatother')
    OUT.write_text('\n'.join(L) + '\n')
    with open(KEYS, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['key', 'value', 'source', 'source_row']); w.writerows(keys)
    print(f'{OUT}: {len(out)} keys from {len(srcs)} files')


if __name__ == '__main__':
    main()
