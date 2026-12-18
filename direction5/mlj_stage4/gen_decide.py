"""Apply the decision rule for the candidate generator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RULE = ('both iff [CI95(D12) excludes 0 and |D12| >= 3.0 pp] or [CI95(Dtight) excludes 0 and |Dtight| >= 5.0 pp] '
        'or [CI95(Dgap) excludes 0 and |Dgap| >= 3.0 pp]; else one. D12 = W-greedy K6 twelve-band mean (both - one); '
        'Dtight = mean over u in {0.2, 0.15, 0.1}; Dgap = (W-greedy - random) (both - one). Seed-level paired '
        'percentile bootstrap, 10000 resamples, default_rng(20261119), 20 seeds required.')
THRESH = {'D12': 3.0, 'Dtight': 5.0, 'Dgap': 3.0}
TIGHT_BANDS = ('u0.2', 'u0.15', 'u0.1')
BANDS = ('u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1')
SEEDS = tuple(range(20))
BOOT_SEED, N_BOOT = 20261119, 10000
ROOT = 'results/mlj_s4_r_mlj_s4'
S1ROOT = 'results/mlj_s1_r_mlj_s1'
ONE = {'random': S1ROOT + '_b1_random_seed{s}', 'wgreedy': S1ROOT + '_matched_greedy_W_k6_seed{s}'}
BOTH = {'random': ROOT + '_gen_both_random_seed{s}', 'wgreedy': ROOT + '_gen_both_wgreedy_seed{s}'}
GATE_GEN = 'R_GATE_S4_GEN.DONE'
GATE_BOTHX = 'R_GATE_S4_BOTHX.DONE'


def boot_index(n, n_boot=N_BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci(v, idx):
    v = np.asarray(v, float)
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def excludes_zero(lo, hi):
    return bool(lo > 0 or hi < 0)


def decide(stats):
    flags = {k: bool(excludes_zero(stats[k][1], stats[k][2]) and abs(stats[k][0]) >= THRESH[k]) for k in THRESH}
    return ('both' if any(flags.values()) else 'one'), flags


def seed_rates(hit, bands):
    return float(np.mean([100.0 * hit[b].mean() for b in bands]))


def compute(tables, seeds=SEEDS):
    per = {k: [] for k in THRESH}
    for s in seeds:
        r = {(g, a, w): seed_rates(tables[(g, a, s)], bands)
             for g in ('one', 'both') for a in ('random', 'wgreedy')
             for w, bands in (('all', BANDS), ('tight', TIGHT_BANDS))}
        per['D12'].append(r[('both', 'wgreedy', 'all')] - r[('one', 'wgreedy', 'all')])
        per['Dtight'].append(r[('both', 'wgreedy', 'tight')] - r[('one', 'wgreedy', 'tight')])
        per['Dgap'].append((r[('both', 'wgreedy', 'all')] - r[('both', 'random', 'all')])
                           - (r[('one', 'wgreedy', 'all')] - r[('one', 'random', 'all')]))
    idx = boot_index(len(seeds))
    stats = {k: ci(v, idx) for k, v in per.items()}
    verdict, flags = decide(stats)
    return per, stats, verdict, flags


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(seeds=SEEDS, both=BOTH, one=ONE, validate=True):
    if validate:
        from mlj_stage4 import common as C
        C.init('dense', 'one')
    tables, inputs, hits = {}, {}, []
    for s in seeds:
        frames = {}
        for gen, pat in (('both', both), ('one', one)):
            for arm in ('random', 'wgreedy'):
                pre = pat[arm].format(s=s); bp = Path(pre + '_bundle.json')
                if not bp.exists():
                    raise FileNotFoundError(f'{bp}: required input missing (20 seeds are needed to decide)')
                if validate:
                    b = C.validate_any(bp)
                    if gen == 'both' and (b.get('gen') != 'both' or b.get('kind') != 'mlj_s4_arm'):
                        raise ValueError(f'{bp.name}: not a both-generator Stage 4 arm bundle')
                inputs[bp.name] = _sha(bp)
                frames[(gen, arm)] = pd.read_csv(pre + '_targets.csv', low_memory=False)
        ref = frames[('both', 'wgreedy')]
        conn = set(ref.loc[ref.g0_connected == 1, 'target_id'])
        dig = ref.set_index('target_id').entry_digest
        for (gen, arm), df in frames.items():
            d = df.set_index('target_id')
            if set(d.index) != set(dig.index) or not d.entry_digest.reindex(dig.index).eq(dig).all():
                raise ValueError(f'seed {s} {gen}/{arm}: targets or entry digests differ from the both/wgreedy table')
            d = d.loc[sorted(conn)]
            h = pd.DataFrame({b: (d[f'hit_{b}'] >= 0).to_numpy() for b in BANDS}, index=d.index).reset_index()
            tables[(gen, arm, s)] = h
            for _, r in h.iterrows():
                hits.append([s, gen, arm, int(r.target_id)] + [int(r[b]) for b in BANDS])
    import hashlib
    hit_sha = hashlib.sha256(json.dumps(sorted(hits)).encode()).hexdigest()
    return tables, inputs, hit_sha, len(hits) // 4


def run(server, out, results_dir='results', seeds=SEEDS, both=BOTH, one=ONE, validate=True, replica=''):
    out = Path(out)
    if replica:
        both = {k: v.replace('_seed{s}', f'_{replica}_seed{{s}}') for k, v in both.items()}
    tables, inputs, hit_sha, n_pairs = load_inputs(seeds, both, one, validate)
    per, stats, verdict, flags = compute(tables, seeds)
    doc = {'verdict': verdict, 'rule': RULE, 'thresholds_pp': THRESH, 'server': server, 'n_seeds': len(seeds),
           'n_targets': n_pairs, 'stats': {k: {'mean_pp': v[0], 'ci95_low_pp': v[1], 'ci95_high_pp': v[2],
                                               'criterion_met': flags[k], 'per_seed_pp': per[k]}
                                           for k, v in stats.items()},
           'n_boot': N_BOOT, 'boot_seed': BOOT_SEED, 'hit_table_sha256': hit_sha, 'inputs_sha256': inputs,
           'input_digest': _digest(inputs, hit_sha), 'gen_decide_py_sha256': _sha(__file__)}
    text = json.dumps(doc, indent=1, sort_keys=True)
    if out.exists():
        old = json.loads(out.read_text())
        if old.get('input_digest') != doc['input_digest'] or old.get('verdict') != verdict:
            raise SystemExit(f'{out}: an earlier decision with other inputs / verdict exists; refusing to overwrite')
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f'.{out.name}.tmp'); tmp.write_text(text); tmp.replace(out)
    if json.loads(out.read_text()).get('verdict') != verdict:
        raise SystemExit('decision file re-read mismatch')
    opened = []
    if server == 'g2':
        (Path(results_dir) / GATE_GEN).touch(); opened.append(GATE_GEN)
    if verdict == 'both' and server in ('g2', 'rtx'):
        (Path(results_dir) / GATE_BOTHX).touch(); opened.append(GATE_BOTHX)
    print(f'D-GEN [{server}]: verdict {verdict}; ' + '; '.join(
        f'{k} {v[0]:+.2f} pp [{v[1]:+.2f}, {v[2]:+.2f}]{" *" if flags[k] else ""}' for k, v in stats.items())
        + f'; gates opened: {opened or "none"}')
    return doc


def _digest(inputs, hit_sha):
    import hashlib
    return hashlib.sha256(json.dumps({'inputs': inputs, 'hits': hit_sha}, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--server', required=True, choices=['rtx', 'g2', 'none'])
    ap.add_argument('--out', required=True); ap.add_argument('--results-dir', default='results')
    ap.add_argument('--replica', default='', choices=['', 'g2'], help='read the replica bundles of gen-a (g2)')
    a = ap.parse_args(argv)
    if 'gendecide' not in Path(a.out).name or 'r_mlj_s4_' not in Path(a.out).name:
        raise SystemExit('decision file name must contain r_mlj_s4_ and gendecide')
    try:
        run(a.server, a.out, a.results_dir, replica=a.replica)
    except (FileNotFoundError, ValueError) as e:
        print(f'D-GEN not decided: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
