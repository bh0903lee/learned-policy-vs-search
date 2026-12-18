"""Evaluate the per-method protocol under two spectral-gap computations."""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import pandas as pd

from mlj import run_unified as R
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B
from mlj_stage4 import common as C
from mlj_stage4 import starts as ST

P = C.P
SEEDS = range(10)
METHODS = ('random', 'greedy', 'value_none', 'value_fiedler', 'bc', 'dagger')
ORACLES = ('dense', 'eigsh')
SPLITS = ('eval', 'train')
N_EVAL, N_TRAIN, T_A, EPISODES, EXPERT_K = 20, 12, 60, 300, 8
RNG_DESIGN = 'legacy-selftest'
BANK_DIR = f'{C.BANK_ROOT}/g0bank_r_mlj_s4_orc'
BANK_TAG = 'g0bank_r_mlj_s4_'
NON_LAM = [k for k in P.KEYS if k != 'spectral_gap']
LAW = ('Protocol A: targets e37.sample_targets(n, 7000 + S | 1000 + S); one legacy warm start per (S, split, ti) from '
       'the dense target, warm seed 7000 + S + ti | 100 + S + ti, seeded stages (starts.build_context); shared by both '
       'oracle conditions')


def check_seed(seed, prefix, bank_dir):
    rel = C.guard(seed, prefix, 'one')
    name = Path(bank_dir).name
    if BANK_TAG not in name:
        raise ValueError(f'bank directory {name!r} must contain "{BANK_TAG}"')
    if rel != name.endswith(('_smoke', '_pilot')):
        raise ValueError('dev seeds use a bank directory ending in _smoke / _pilot, protocol seeds never do')
    if not rel and seed not in SEEDS:
        raise ValueError('orc(b) uses seeds 0-9')
    return rel


def sample_targets(n, seed, split):
    return P.e37.sample_targets(n, seed=P.SPLITS[split]['target_seed'](seed))


class eigsh_protocol:

    def __enter__(self):
        C.require('dense'); P.set_oracle('eigsh')

    def __exit__(self, *exc):
        P.set_oracle('dense'); C.require('dense')
        return False


def _read(bf):
    return json.loads(bf.read_text()) if bf.exists() else {'meta': {}, 'entries': []}


def _write(bf, seed, split, oracle, have, sessions):
    P.atomic_write_text(bf, json.dumps({
        'entries': [have[i] for i in sorted(have)],
        'meta': {'seed': seed, 'split': split, 'oracle': oracle, 'oracle_id': P.oracle_id(oracle),
                 'rng_design': RNG_DESIGN, 'protocol': 'A', 'law': LAW, 'CODE_VERSION': P.code_version(),
                 'stage4_source': C.source_digest(), 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'build_sessions': sessions}}))


def check_entry(e, seed, split, where=''):
    P.validate_entry(e, where)
    if (e['seed'], e['split'], e['rng_design']) != (seed, split, RNG_DESIGN) or \
            e['warm_seed'] != P.SPLITS[split]['warm_seed'](seed, e['target_id']):
        raise ValueError(f'{where}: t{e.get("target_id")} is not a Protocol A entry of seed {seed} / {split}')
    return e


def build_split(seed, split, n, bank_dir):
    C.require('dense')
    fd, fe = (P.bank_file(seed, split, bank_dir, o) for o in ORACLES)
    with B.locked(fd):
        bd, be = _read(fd), _read(fe)
        P._check_bank_oracle(bd, fd)
        hd = {e['target_id']: e for e in bd['entries']}; he = {e['target_id']: e for e in be['entries']}
        ses = {o: b.get('meta', {}).get('build_sessions', []) for o, b in (('dense', bd), ('eigsh', be))}
        td = sample_targets(n, seed, split); built, t0 = 0, time.time()

        def session(k):
            return [{'attempt_id': P.ATTEMPT_ID, 'entries_built': k, 'wall_s': round(time.time() - t0, 3),
                     'time': time.strftime('%Y-%m-%d %H:%M:%S')}]

        for ti in range(n):
            if ti in hd:
                if P.tkey(check_entry(hd[ti], seed, split, 'proto_a bank')['target']) != P.tkey(td[ti]):
                    raise RuntimeError(f'{fd.name} t{ti}: stored dense target differs from the Protocol A law')
                continue
            warm = P.SPLITS[split]['warm_seed'](seed, ti)
            if ti in he:
                src = he[ti]; rec, py, npr = src['graph'], src['py_rng'], src['np_rng']; bw = bc = None
            else:
                w0, c0 = time.time(), time.process_time()
                _G, info = ST.wsp_start(td[ti], warm)
                rec, py, npr = info['graph_rec'], info['py_rng'], info['np_rng']
                bw, bc = round(time.time() - w0, 3), round(time.process_time() - c0, 3)
            e = P.make_entry(seed, split, ti, td[ti], warm, rec, py, npr, bw, bc, {'law': 'e37.sample_targets'},
                             rng_design=RNG_DESIGN)
            hd[ti] = check_entry(e, seed, split, 'proto_a build'); built += 1
            _write(fd, seed, split, 'dense', hd, ses['dense'] + session(built))
            print(f'[orcb bank] seed{seed} {split} t{ti}: warm={warm} sha1={e["g0_sha1"][:10]} conn={e["connected"]} '
                  f'({bw}s)', flush=True)
        nb = 0
        with eigsh_protocol():
            P._check_bank_oracle(be, fe)
            te = sample_targets(n, seed, split) if any(ti not in he for ti in range(n)) else None
            for ti in range(n):
                if ti not in he:
                    d = hd[ti]
                    he[ti] = P.make_entry(seed, split, ti, te[ti], d['warm_seed'], d['graph'], d['py_rng'], d['np_rng'],
                                          d['build_wall_s'], d['build_cpu_s'], {'law': 'e37.sample_targets'},
                                          rng_design=RNG_DESIGN)
                    nb += 1
                check_entry(he[ti], seed, split, 'proto_a eigsh')
        if nb:
            _write(fe, seed, split, 'eigsh', he, ses['eigsh'] + session(nb))
        C.require('dense')
        out = {'dense': [hd[i] for i in range(n)], 'eigsh': [he[i] for i in range(n)]}
        for d, e in zip(out['dense'], out['eigsh']):
            pair_check(d, e)
        return out, built + nb


def pair_check(d, e):
    tid = d['target_id']
    if (d['g0_sha1'], d['g0_order_sha1'], d['py_rng'], d['np_rng'], d['warm_seed']) != \
            (e['g0_sha1'], e['g0_order_sha1'], e['py_rng'], e['np_rng'], e['warm_seed']) or d['graph'] != e['graph']:
        raise AssertionError(f't{tid}: the dense and eigsh conditions do not share the start graph')
    if any(d['target'][k] != e['target'][k] for k in NON_LAM):
        raise AssertionError(f't{tid}: non-lambda target metrics differ between the oracle conditions')
    if (d['oracle'], e['oracle']) != ORACLES:
        raise AssertionError(f't{tid}: entry oracle attribution')
    return abs(d['target']['spectral_gap'] - e['target']['spectral_gap'])


def source_lams(n, seed, split):
    import networkx as nx
    import numpy as np
    from mlj import oracle_stability as OS
    rng = np.random.default_rng(P.SPLITS[split]['target_seed'](seed) + 1); out = []
    for _ in range(n):
        p = float(rng.uniform(0.02, 0.5))
        G = nx.watts_strogatz_graph(200, 6, p, seed=int(rng.integers(1_000_000_000)))
        if not nx.is_connected(G):
            G = nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())
        out.append(OS.lam_dense(G)[:2])
    return out


def entry_rows(banks, seed):
    rows = []
    for split in SPLITS:
        lam = source_lams(len(banks[split]['dense']), seed, split)
        for (l2, l3), d, e in zip(lam, banks[split]['dense'], banks[split]['eigsh']):
            if l2 != d['target']['spectral_gap']:
                raise RuntimeError(f'{split} t{d["target_id"]}: re-drawn source does not reproduce the dense target')
            te = e['target']['spectral_gap']
            rows.append({'seed': seed, 'split': split, 'target_id': d['target_id'], 'warm_seed': d['warm_seed'],
                         'g0_sha1': d['g0_sha1'], 'g0_sha1_eigsh': e['g0_sha1'], 'same_g0': int(d['g0_sha1'] == e['g0_sha1']),
                         'dlam2_abs': pair_check(d, e), 'lam2_target_dense': d['target']['spectral_gap'],
                         'lam2_target_eigsh': te, 'lam3_source_dense': l3,
                         'eigsh_target_is_lam3': int(abs(te - l3) <= 1e-3 < abs(te - l2)),
                         'connected': int(d['connected']),
                         'n_nodes': d['n_nodes'], 'n_edges': d['n_edges'], 'W0_dense': C.w0(d), 'W0_eigsh': C.w0(e),
                         'entry_digest_dense': d['entry_digest'], 'entry_digest_eigsh': e['entry_digest'],
                         'build_cpu_s': d['build_cpu_s']})
    return rows


def cmd_bank(a):
    C.init('dense', 'one'); P.setup_logging()
    prefix = a.out_prefix or f'{C.ROOT}_orcb_bank_seed{a.seed}'
    check_seed(a.seed, prefix, a.bank_dir)
    C.fixed(prefix, eval_targets=(a.eval_targets, N_EVAL), train_targets=(a.train_targets, N_TRAIN))
    config = {'experiment': 'orc_b_bank', 'protocol': 'A', 'seed': a.seed, 'eval_targets': a.eval_targets,
              'train_targets': a.train_targets, 'rng_design': RNG_DESIGN, 'law': LAW, 'bank_dir': Path(a.bank_dir).name,
              'eigsh_oracle_id': P.oracle_id('eigsh')}
    if C.preflight(prefix, 'mlj_s4_orcb_bank', config):
        return
    tm = P.Timer(); banks, built = {}, 0
    for split, n in (('eval', a.eval_targets), ('train', a.train_targets)):
        banks[split], k = build_split(a.seed, split, n, a.bank_dir); built += k
    for o in ORACLES:
        ev, tr = banks['eval'][o], banks['train'][o]
        C.assert_no_leak(ev, tr, f'orc(b) {o}'); C.assert_unique_ids(tr, f'orc(b) train {o}')
    files = [P.bank_file(a.seed, s, a.bank_dir, o) for s in SPLITS for o in ORACLES]
    rows = entry_rows(banks, a.seed)
    C.write_artifacts(prefix, 'mlj_s4_orcb_bank', config, {'entries': pd.DataFrame(rows)}, extra_files=files,
                      metadata={'entries_built_this_run': built, 'cost': tm.read(),
                                'digests': {f'{s}_{o}': P.bank_digests(banks[s][o]) for s in SPLITS for o in ORACLES},
                                'max_dlam2_abs': max(r['dlam2_abs'] for r in rows),
                                'n_eigsh_target_is_lam3': sum(r['eigsh_target_is_lam3'] for r in rows),
                                'note': 'eigsh target lambda_2: unseeded eigsh start vector (reproducible by storage)'})
    print(f'[orcb bank] seed {a.seed}: {len(rows)} targets, built {built}, max |dlam2| = '
          f'{max(r["dlam2_abs"] for r in rows):.2e}, eigsh target = lambda_3 in '
          f'{sum(r["eigsh_target_is_lam3"] for r in rows)}, connected {sum(r["connected"] for r in rows)}/{len(rows)}')
    C.require('dense', 'one')


def load_entries(seed, split, n, bank_dir, oracle=None):
    oracle = oracle or P.ORACLE_MODE
    if oracle != P.ORACLE_MODE:
        raise RuntimeError(f'protocol oracle {P.ORACLE_MODE} installed, bank of {oracle} requested')
    bf = P.bank_file(seed, split, bank_dir, oracle)
    if not bf.exists():
        raise FileNotFoundError(f'{bf} missing: run `python -m mlj_stage4.proto_a bank --seed {seed}` first')
    bank = _read(bf); P._check_bank_oracle(bank, bf)
    have = {e['target_id']: e for e in bank['entries']}
    if any(i not in have for i in range(n)):
        raise FileNotFoundError(f'{bf} lacks targets 0..{n - 1}')
    out = [check_entry(have[i], seed, split, f'{bf.name}') for i in range(n)]
    other = P.bank_file(seed, split, bank_dir, [o for o in ORACLES if o != oracle][0])
    if not other.exists():
        raise FileNotFoundError(f'{other} missing: the two oracle conditions must share the start graphs')
    oth = {e['target_id']: e for e in _read(other)['entries']}
    for e in out:
        o = oth.get(e['target_id'])
        if o is None or o['g0_sha1'] != e['g0_sha1'] or o['graph'] != e['graph']:
            raise RuntimeError(f'{bf.name} t{e["target_id"]}: start graph not shared with the other oracle condition')
    return out


def legacy_args(method, seed, oracle, T=T_A, train_targets=N_TRAIN, episodes=EPISODES, value_kw=None):
    la = R.build_parser().parse_args([])
    la.method, la.seed, la.T, la.train_targets, la.episodes = method, seed, T, train_targets, episodes
    la.oracle, la.train_g0, la.trainer_seeding, la.expert_k = oracle, 'bank', 'legacy', EXPERT_K
    for k, v in (value_kw or A.VALUE_KW).items():
        setattr(la, k, v)
    return la


def train(method, seed, entries, ckpt_path, la, extra_meta=None):
    C.assert_unique_ids(entries, method)
    cfg = R.model_cfg(method, la.T); cfg_d = dataclasses.asdict(cfg)
    meta = {**R.train_meta(la), 'train_T': la.T, 'protocol': 'A', 'process_seed': seed, **(extra_meta or {})}
    bank = P.bank_digests(entries)
    ck = A._reuse(ckpt_path, method, seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    stats = {}; cost = A._Cost()
    P.seed_everything(seed)
    with A.capture_training_data(stats):
        model, extra = R.train(method, cfg, seed, entries, la)
    tc = cost.read(); stats['train_oracle_calls'] = tc['oracle_calls']
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=cfg_d, train_meta=meta,
                      train_bank=bank, train_cost=tc, extra={**extra, **stats},
                      train_bank_build_cost=R.warm_build_cost(entries))
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def rollout_cfg(method, seed, T=T_A):
    kind = 'learned' if method in R.LEARNED else 'value' if method in R.VALUE else method
    return P.RolloutCfg(kind, T=T, K=R.DEFAULT_K.get(method), conn='legacy', rng='legacy', seed=seed, score='wl1')


def evaluate(entries, method, seed, meta, T=T_A, ck=None):
    rc = rollout_cfg(method, seed, T); kw = {}
    if rc.method in ('learned', 'value'):
        if ck is None:
            raise ValueError(f'{method} needs a checkpoint')
        net, cfg = A.model_from(ck)
        kw = {'policy': net, 'd0cfg': cfg} if rc.method == 'learned' else {'net': net, 'value_cfg': cfg}
    traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e, 'proto_a eval')
            rows, s = P.rollout(e, rc, **kw)
            traj += [{**meta, **r} for r in rows]
            summ.append({**meta, **s, 'g0_connected': int(e['connected'])})
    return {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
            'traj': pd.DataFrame(traj)}


def cmd_run(a):
    C.init(a.oracle, 'one'); P.setup_logging()
    check_seed(a.seed, a.out_prefix, a.bank_dir)
    vkw = {k: getattr(a, k) for k in A.VALUE_KW}
    C.fixed(a.out_prefix, T=(a.T, T_A), episodes=(a.episodes, EPISODES), eval_targets=(a.eval_targets, N_EVAL),
            train_targets=(a.train_targets, N_TRAIN), **{k: (vkw[k], A.VALUE_KW[k]) for k in vkw})
    trained = a.method in R.LEARNED + R.VALUE
    ev = load_entries(a.seed, 'eval', a.eval_targets, a.bank_dir)
    tr = load_entries(a.seed, 'train', a.train_targets, a.bank_dir)
    C.assert_no_leak(ev, tr, f'orc(b) {a.oracle}')
    la = legacy_args(a.method, a.seed, a.oracle, a.T, a.train_targets, a.episodes, vkw)
    rc = rollout_cfg(a.method, a.seed, a.T)
    config = {'experiment': 'orc_b', 'protocol': 'A', 'seed': a.seed, 'method': a.method, 'oracle': a.oracle, 'T': a.T,
              'episodes': a.episodes, 'eval_targets': a.eval_targets, 'train_targets': a.train_targets,
              'value_kw': vkw, 'expert_k': EXPERT_K, 'conn': rc.conn, 'rng': rc.rng, 'score': rc.score,
              'K': rc.K if rc.K is not None else -1, 'train_g0': la.train_g0, 'trainer_seeding': la.trainer_seeding,
              'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr) if trained else [],
              'train_bank_all': P.bank_digests(tr), 'rng_design': RNG_DESIGN, 'law': LAW}
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    ck, ckpt = None, []
    if trained:
        ckpt = [a.out_prefix + '_model.pt']
        ck = train(a.method, a.seed, tr, ckpt[0], la, {'experiment': 'orc_b'})
    xm = {'experiment': 'orc_b', 'protocol': 'A', 'oracle_cond': a.oracle,
          'train_fingerprint': ck['train_fingerprint'] if ck else '', 'model_id': P.file_sha256(ckpt[0]) if ckpt else ''}
    meta = {**A.eval_meta(a.seed, a.method, rc.K, 'eval', xm, a.T), 'conn': rc.conn, 'rng': rc.rng,
            'score': rc.score if a.method == 'greedy' else '', 'label': f'protoA-{a.method}-{a.oracle}'}
    tm = P.Timer()
    tables = evaluate(ev, a.method, a.seed, meta, a.T, ck)
    cost = tm.read()
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table(meta, ck)
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config, tables, checkpoints=ckpt,
                      metadata={**meta, 'training': (ck or {}).get('extra', {}), 'eval_cost': cost,
                                'bank_files': {f.name: P.file_sha256(f) for f in
                                               (P.bank_file(a.seed, s, a.bank_dir, a.oracle) for s in SPLITS)}})
    b = tables['bands']
    print(f'[orcb {a.oracle} {a.method} seed{a.seed}] ' + ' '.join(f'{r.band}={r.sat_rate}' for r in b.itertuples()))
    C.require(a.oracle, 'one')


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bank'); r = sub.add_parser('run')
    for p in (b, r):
        p.add_argument('--seed', type=int, required=True); p.add_argument('--bank-dir', default=BANK_DIR)
        p.add_argument('--eval-targets', type=int, default=N_EVAL)
        p.add_argument('--train-targets', type=int, default=N_TRAIN)
    b.add_argument('--out-prefix', default=None, help=f'default {C.ROOT}_orcb_bank_seed<S>')
    r.add_argument('--method', required=True, choices=METHODS); r.add_argument('--oracle', required=True, choices=ORACLES)
    r.add_argument('--out-prefix', required=True)
    r.add_argument('--T', type=int, default=T_A); r.add_argument('--episodes', type=int, default=EPISODES)
    for k, v in A.VALUE_KW.items():
        r.add_argument('--' + k.replace('_', '-'), type=int, default=v)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    (cmd_bank if a.cmd == 'bank' else cmd_run)(a)


if __name__ == '__main__':
    main()
