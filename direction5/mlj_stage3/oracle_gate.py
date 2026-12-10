"""Oracle verification gate for the A7 accelerator (plan §4.6 'gates 1-3', §7.3). Outside the producer digest; its
bundles (kind mlj_s3_gate, oracle-free) record ``gate_module_sha256``.

  unittest    gate 1: run the Stage 3 unit tests (incl. the >= 10^4-graph fastell test) in THIS venv; 'compare' lists
              every test with its outcome. Exit status 1 on any failure.
  ab          gate 2: on the SAME machine and venv. (i) small-budget checkpoints of value_fiedler, BC, BC-tight and
              DAgger-tight are trained twice, in a STANDARD-oracle and in an ACCELERATED-oracle subprocess, and their
              state_dict hashes must agree (training paths); (ii) arms random, W-greedy K6, wl1 K8, value_fiedler, BC,
              BC-tight and DAgger-tight are evaluated on a pilot cell bank (seed 19000, 3 targets) in a standard and an
              accelerated subprocess with the SAME checkpoint files; the hashes of the metric / choice / call columns
              of _targets and _traj must agree. Checkpoint sha256 and train fingerprints are recorded.
              (Bank entries are loaded with P.validate_entry only, so the standard-oracle subprocess can read them.)
  states      gate 2b: >= 10^4 graph states (random swaps from pilot bank G0s and random connected WS graphs,
              N 20-800, non-contiguous labels) — the five metrics bitwise equal under both oracles.
  stage1diag  diagnostic (NOT a gate): Stage 1 eval bank seed 0, first 3 connected targets, random / W-greedy K6 /
              B1 value_fiedler re-run with the accelerated oracle vs the Stage 1 tables; on a mismatch the standard
              oracle is re-run on this machine too. Recorded only.
If gate 1 or 2 fails, A7 runs with the standard dense oracle (plan §4.6 reduction).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG

P = C.P
TRAJ_COLS = ['target_id', 'step', 'noop', 'a', 'b', 'c', 'd', 'g_sha1', 'pool', 'n_bridge', 'n_scored', 'n_rejected',
             'oracle_select', 'oracle_traj', 'oracle_cum'] + [f'm_{k}' for k in P.KEYS] + [f'r_{k}' for k in P.KEYS] + ['W']
TARGET_COLS = (['target_id', 'steps', 'n_rejected', 'n_noop', 'oracle_total', 'W_min'] + [f'hit_{b}' for b in P.BANDS]
               + [f'hit_oracle_{b}' for b in P.BANDS])
AB_ARMS = ('random', 'wgreedy', 'wl1', 'value_fiedler', 'bc', 'bc_tight', 'dagger_tight')


def col_hash(df, cols):
    cols = [c for c in cols if c in df.columns]
    return hashlib.sha256(df[cols].sort_values(cols[:2]).to_csv(index=False, float_format=None).encode()).hexdigest()


def write_gate(prefix, config, compare, metadata):
    if C.preflight(prefix, 'mlj_s3_gate', config):
        return
    config_meta = {**metadata, 'gate_module_sha256': C.file_digest(__file__)}
    C.write_artifacts(prefix, 'mlj_s3_gate', config, {'compare': pd.DataFrame(compare)}, metadata=config_meta)


def raw_entries(cell, split, seed, bank_root, n):
    """Entries of a Stage 3 cell bank validated with P.validate_entry only (readable under either oracle)."""
    bf = P.bank_file(seed, split, RG.cell_dir(bank_root, cell))
    side = json.loads(Path(str(bf)[:-len('.json')] + '_s3.json').read_text())
    by = {e['target_id']: e for e in json.loads(bf.read_text())['entries']}
    out = [by[t] for t in side['summary']['eligible_ids']][:n]
    for e in out:
        P.validate_entry(e, 'gate', bank_file_entry=True)
    return out


# ───────────────────────────── gate 1 ─────────────────────────────
def cmd_unittest(a):
    C.init_oracle('dense')
    suite = unittest.defaultTestLoader.discover(str(C.PKG / 'tests'), top_level_dir=str(C.D5))
    rows = []

    class Rec(unittest.TextTestResult):
        def addSuccess(self, t):
            super().addSuccess(t); rows.append({'test': t.id(), 'outcome': 'pass'})

        def addFailure(self, t, e):
            super().addFailure(t, e); rows.append({'test': t.id(), 'outcome': 'fail'})

        def addError(self, t, e):
            super().addError(t, e); rows.append({'test': t.id(), 'outcome': 'error'})

        def addSkip(self, t, r):
            super().addSkip(t, r); rows.append({'test': t.id(), 'outcome': 'skip'})

    res = unittest.TextTestRunner(resultclass=Rec, verbosity=1).run(suite)
    C.init_oracle('dense', _allow_switch=True)          # tests switch modes in-process; the gate kind is oracle-free
    write_gate(a.out_prefix, {'gate': 'unittest', 'host': P.env_versions().get('host')}, rows,
               {'passed': res.wasSuccessful(), 'n': res.testsRun})
    if not res.wasSuccessful():
        sys.exit(1)


# ───────────────────────────── gate 2 ─────────────────────────────
def _sub(args, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    r = subprocess.run([sys.executable, '-m', 'mlj_stage3.oracle_gate', *map(str, args)], cwd=str(C.D5), env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'gate subprocess failed: {args}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}')
    return r


CK_ARMS = ('value_fiedler', 'bc', 'bc_tight', 'dagger_tight')


def cmd_train_ck(a):
    """(subprocess, --oracle) small-budget checkpoints for the A/B comparison. Run under BOTH oracles: the state_dict
    hashes are compared, so the TRAINING paths (value labels, BC demos, DAgger teacher) are A/B-checked too (m5b)."""
    from mlj_stage3 import a7_cells as A7
    from mlj_stage3 import a7_imitation as IMS
    C.init_oracle(a.oracle)
    tr = raw_entries(a.cell, 'a7train', a.seed, a.bank_root, a.targets)
    a2 = raw_entries(a.cell, 'a7a2train', a.seed, a.bank_root, a.targets)
    out = Path(a.work); out.mkdir(parents=True, exist_ok=True)
    A7.train_learner('value_fiedler', a.seed, tr, 60, a.episodes, a.cell, out / 'value_fiedler.pt')
    A7.train_learner('bc', a.seed, tr, 60, a.episodes, a.cell, out / 'bc.pt')
    recipe = {**IMS.RECIPE, 'quota': a.quota, 'updates': a.updates}
    trec = {'eligible_ids': [e['target_id'] for e in a2], 'n_drawn': len(a2), 'exhausted': False}
    for m in ('bc', 'dagger'):
        IMS.train_arm(m, a.seed, a2, trec, a.cell, recipe, out / f'{m}_tight.pt')


def state_hash(path):
    ck = P.torch_load(path)
    h = hashlib.sha256()
    for k in sorted(ck['state_dict']):
        h.update(k.encode()); h.update(ck['state_dict'][k].numpy().tobytes())
    return h.hexdigest(), ck.get('train_fingerprint', '')


def cmd_eval_arms(a):
    """(subprocess) evaluate the AB arms under --oracle with the given checkpoints; write per-arm CSVs."""
    from mlj_stage2 import cells as CELLS2
    from mlj_stage3 import a7_cells as A7
    C.init_oracle(a.oracle, _allow_switch=False)
    N, k = RG.cell_of(a.cell)
    ev = raw_entries(a.cell, 'a7eval', a.seed, a.bank_root, a.targets)
    work = Path(a.work)
    with RG.cell_context(N, k):
        for arm in AB_ARMS:
            kw = {}
            method, K, score = A7.ARMS.get(arm, ('learned', 6, 'W'))
            if arm in CK_ARMS:
                ck = P.torch_load(work / f'{arm}.pt')
                net, cfg = A7.model_from(ck)
                kw = {'net': net, 'cfg': cfg} if arm == 'value_fiedler' else {'policy': net, 'pcfg': cfg}
                method = 'value_fiedler' if arm == 'value_fiedler' else 'learned'
            meta = {'seed': a.seed, 'arm': arm, 'eval_T': a.eval_T, 'conn': 'reject', 'rng': 'seeded'}
            t = CELLS2.evaluate(ev, method, a.eval_T, K or 6, score, a.seed, meta, **kw)
            t['targets'].to_csv(Path(a.out_dir) / f'{a.oracle}_{arm}_targets.csv', index=False)
            t['traj'].to_csv(Path(a.out_dir) / f'{a.oracle}_{arm}_traj.csv', index=False)


def cmd_ab(a):
    C.init_oracle('dense')                          # parent: oracle-free bookkeeping only
    work = Path(tempfile.mkdtemp(prefix='s3gate_', dir=a.workdir or None))
    common = ['--cell', a.cell, '--seed', a.seed, '--targets', a.targets, '--bank-root', a.bank_root]
    for mode in ('dense', 'dense-csrell'):
        _sub(['_train', *common, '--work', work / mode, '--oracle', mode, '--episodes', a.episodes, '--quota', a.quota,
              '--updates', a.updates])
    rows, ok, cks = [], True, {}
    for arm in CK_ARMS:                              # training-path A/B: identical weights under both oracles
        hd, fd = state_hash(work / 'dense' / f'{arm}.pt'); ha, fa = state_hash(work / 'dense-csrell' / f'{arm}.pt')
        same = hd == ha; ok &= same
        cks[arm] = {'sha256': P.file_sha256(work / 'dense-csrell' / f'{arm}.pt'), 'train_fingerprint': fa,
                    'state_hash': ha}
        rows.append({'arm': arm, 'table': 'train_state_dict', 'hash_dense': hd, 'hash_accel': ha, 'equal': int(same)})
    for mode in ('dense', 'dense-csrell'):           # evaluation-path A/B with the SAME (accelerated-trained) checkpoints
        _sub(['_eval', *common, '--work', work / 'dense-csrell', '--out-dir', work, '--oracle', mode,
              '--eval-T', a.eval_T])
    for arm in AB_ARMS:
        for tab, cols in (('targets', TARGET_COLS), ('traj', TRAJ_COLS)):
            hs = {m: col_hash(pd.read_csv(work / f'{m}_{arm}_{tab}.csv'), cols) for m in ('dense', 'dense-csrell')}
            same = hs['dense'] == hs['dense-csrell']; ok &= same
            rows.append({'arm': arm, 'table': tab, 'hash_dense': hs['dense'], 'hash_accel': hs['dense-csrell'],
                         'equal': int(same)})
    write_gate(a.out_prefix, {'gate': 'ab', 'cell': a.cell, 'seed': a.seed, 'targets': a.targets, 'eval_T': a.eval_T,
                              'host': P.env_versions().get('host')}, rows,
               {'passed': bool(ok), 'standard_oracle_id': C.s3_oracle_id('dense'),
                'accelerated_oracle_id': C.s3_oracle_id('dense-csrell'), 'checkpoints': cks,
                'note': 'training paths compared by state_dict hash; evaluation paths by column hashes'})
    print(f'A/B gate {a.cell}: {"PASS" if ok else "FAIL"}')
    if not ok:
        sys.exit(1)


# ───────────────────────────── gate 2b ─────────────────────────────
def state_stream(n, seed=12345, bank_root=None):
    rng = random.Random(seed)
    Ns = [20, 50, 100, 150, 200, 300, 400, 800]; wts = [3, 3, 3, 2, 2, 1, 1, 0.3]
    banks = []
    if bank_root and Path(bank_root).exists():
        for f in sorted(Path(bank_root).glob('g0bank_r_mlj_s3_*/g0bank_r_mlj_seed1900*_dense.json'))[:6]:
            banks += [P.graph_from_record(e['graph']) for e in json.loads(f.read_text())['entries']][:3]
    i = 0
    while i < n:
        if banks and rng.random() < 0.15:
            G = rng.choice(banks).copy()
        else:
            N = rng.choices(Ns, wts)[0]; k = rng.choice([4, 6, 8, 10])
            G = nx.connected_watts_strogatz_graph(N, min(k, N - 2), rng.uniform(0.02, 0.5), seed=rng.randrange(10 ** 9))
            if rng.random() < 0.5:
                G = nx.relabel_nodes(G, {u: 3 * u + 7 for u in G})
        edges = list(G.edges())
        for _ in range(rng.randrange(0, 30)):           # connectivity-preserving random swaps
            (a_, b_), (c_, d_) = rng.sample(edges, 2)
            if len({a_, b_, c_, d_}) < 4 or G.has_edge(a_, d_) or G.has_edge(c_, b_):
                continue
            P.base.apply_swap(G, (a_, b_, c_, d_))
            if nx.is_connected(G):
                edges = list(G.edges())
            else:
                P.base.apply_swap(G, (a_, d_, c_, b_))
        yield G; i += 1


def _metrics(G):
    """The five metric functions of the installed oracle, raw (NaN, e.g. r of a regular graph, is kept)."""
    return {k: C.CM.METRIC_FUNCTIONS[k](G) for k in P.KEYS}


def _same(x, y):
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return x == y and type(x) is type(y)


def cmd_states(a):
    rows, bad = [], 0
    for i, G in enumerate(state_stream(a.n, bank_root=a.bank_root)):
        C.init_oracle('dense', _allow_switch=True); ms = _metrics(G)
        C.init_oracle('dense-csrell'); mf = _metrics(G)
        eq = all(_same(ms[k], mf[k]) for k in P.KEYS)
        bad += not eq
        if not eq or i % 1000 == 0:
            rows.append({'i': i, 'n': G.number_of_nodes(), 'm': G.number_of_edges(), 'equal': int(eq),
                         **{f'std_{k}': ms[k] for k in P.KEYS}, **{f'acc_{k}': mf[k] for k in P.KEYS}})
    rows.append({'i': -1, 'n': a.n, 'equal': int(bad == 0), 'mismatches': bad})
    write_gate(a.out_prefix, {'gate': 'states', 'n': a.n, 'host': P.env_versions().get('host')}, rows,
               {'passed': bad == 0, 'n_states': a.n})
    print(f'states gate: {a.n} states, {bad} mismatches')
    if bad:
        sys.exit(1)


# ───────────────────────────── diagnostic ─────────────────────────────
S1_ARMS = {'random': ('b1_random', 'random', 6, 'W'), 'wgreedy': ('matched_greedy_W_k6', 'greedy', 6, 'W'),
           'value_fiedler': ('b1_value_fiedler', 'value_fiedler', 6, 'W')}


def cmd_s1_eval(a):
    from mlj_stage2 import cells as CELLS2
    from mlj_stage2 import splits as SP2
    from mlj.stage1.runner import load_checkpoint
    C.init_oracle(a.oracle)
    ev, _ = SP2.load_eligible(a.seed, 'eval', 20, a.bank_dir); ev = ev[:a.targets]
    for arm, (cell, method, K, score) in S1_ARMS.items():
        kw = {}
        if method == 'value_fiedler':
            net, cfg, _ = load_checkpoint(Path(a.bank_dir).parent / f'mlj_s1_r_mlj_s1_{cell}_seed{a.seed}_model.pt')
            kw = {'net': net, 'cfg': cfg}
        t = CELLS2.evaluate(ev, method, 60, K, score, a.seed, {'seed': a.seed}, **kw)
        t['targets'].to_csv(Path(a.work) / f'{a.oracle}_{arm}_targets.csv', index=False)
        t['traj'].to_csv(Path(a.work) / f'{a.oracle}_{arm}_traj.csv', index=False)


def cmd_stage1diag(a):
    C.init_oracle('dense')
    work = Path(tempfile.mkdtemp(prefix='s3diag_', dir=a.workdir or None))
    common = ['--seed', a.seed, '--targets', a.targets, '--bank-dir', a.bank_dir, '--work', work]
    _sub(['_s1eval', *common, '--oracle', 'dense-csrell'])
    rows, std_run = [], False
    for arm, (cell, *_r) in S1_ARMS.items():
        for tab, cols in (('targets', TARGET_COLS), ('traj', TRAJ_COLS)):
            mine = pd.read_csv(work / f'dense-csrell_{arm}_{tab}.csv')
            ref = pd.read_csv(Path(a.bank_dir).parent / f'mlj_s1_r_mlj_s1_{cell}_seed{a.seed}_{tab}.csv')
            ref = ref[ref.target_id.isin(set(mine.target_id))]
            h1, h0 = col_hash(mine, cols), col_hash(ref, cols)
            row = {'arm': arm, 'table': tab, 'hash_accel': h1, 'hash_stage1': h0, 'equal_stage1': int(h1 == h0)}
            if h1 != h0:
                if not std_run:
                    _sub(['_s1eval', *common, '--oracle', 'dense']); std_run = True
                hs = col_hash(pd.read_csv(work / f'dense_{arm}_{tab}.csv'), cols)
                row.update(hash_standard_here=hs, standard_equals_stage1=int(hs == h0), standard_equals_accel=int(hs == h1))
            rows.append(row)
    write_gate(a.out_prefix, {'gate': 'stage1diag', 'seed': a.seed, 'targets': a.targets,
                              'host': P.env_versions().get('host')}, rows,
               {'diagnostic_only': True, 'all_equal_stage1': all(r['equal_stage1'] for r in rows)})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('unittest'); s.add_argument('--out-prefix', required=True)
    for name in ('ab', '_train', '_eval'):
        s = sub.add_parser(name)
        s.add_argument('--cell', default='N200_k6'); s.add_argument('--seed', type=int, default=19000)
        s.add_argument('--targets', type=int, default=3); s.add_argument('--bank-root', default=C.BANK_ROOT)
        s.add_argument('--eval-T', type=int, default=60); s.add_argument('--episodes', type=int, default=40)
        s.add_argument('--quota', type=int, default=200); s.add_argument('--updates', type=int, default=30)
        s.add_argument('--work', default=''); s.add_argument('--workdir', default=''); s.add_argument('--out-dir', default='')
        s.add_argument('--oracle', choices=C.MODES, default='dense'); s.add_argument('--out-prefix', default='')
    s = sub.add_parser('states'); s.add_argument('--n', type=int, default=10000); s.add_argument('--out-prefix', required=True)
    s.add_argument('--bank-root', default=C.BANK_ROOT)
    for name in ('stage1diag', '_s1eval'):
        s = sub.add_parser(name)
        s.add_argument('--seed', type=int, default=0); s.add_argument('--targets', type=int, default=3)
        s.add_argument('--bank-dir', default=str(P.BANK_DIR)); s.add_argument('--work', default='')
        s.add_argument('--workdir', default=''); s.add_argument('--oracle', choices=C.MODES, default='dense')
        s.add_argument('--out-prefix', default='')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    P.setup_logging()
    {'unittest': cmd_unittest, 'ab': cmd_ab, '_train': cmd_train_ck, '_eval': cmd_eval_arms, 'states': cmd_states,
     'stage1diag': cmd_stage1diag, '_s1eval': cmd_s1_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
