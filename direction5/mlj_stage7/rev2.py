"""Further evaluation experiments with trained policies."""
from __future__ import annotations

import argparse
import time
from math import comb
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage4 import screen_verify as SV
from mlj_stage5x import common as C
from mlj_stage5x import registry as REG
from mlj_stage7 import screen_ctrl as SC

P = C.P
T = 60
FAMB = 'results/mlj_s5_r_mlj_s5_famb_{start}_dagger_tight_D4_seed{s}'
FAM4_WG = 'results/mlj_s4_r_mlj_s4_fam_{start}_one_wgreedy_seed{s}'
GRIDB = 'results/mlj_s5_r_mlj_s5_gridb_{cell}_dagger_tight_D4_seed{s}'
REPLAY_SRC = {'dagger_tight_1x': 'results/mlj_s1_r_mlj_s1_a2eval_dagger_tight_seed{s}',
              'dagger_tight_D4': 'results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{s}'}
OLD_REPLAY = 'results/mlj_s5x_r_mlj_s5x_diag_replay_{name}_seed{s}_steps.csv'
KS_RECALL = (1, 2, 4, 6)
IDX = SC.IDX


def _sha():
    return P.file_sha256(__file__)


def _summ_check(summ, ref_csv, what):
    SC._check(summ, ref_csv, what)


def _write_eval(prefix, config, meta, summ, traj, tm):
    C.write_artifacts(prefix, 'mlj_s5x_arm', config,
                      {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
                       'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])},
                      metadata=meta)


def _fam_eval(start, seed):
    from mlj_stage4 import fam_bank as FB4
    ev_all, erec = FB4.load(start, 's4feval', seed, 'results')
    ev = FB4.flat(ev_all, list(ev_all))
    fam = {e['target_id']: e['target_cost']['family'] for e in ev}
    return ev, erec, fam


def cmd_famsv(a):
    C.init('dense-csrell', 'one'); P.setup_logging(); C.check_prefix(a.out_prefix, 'one')
    if a.seed not in range(60000, 60020) or a.start not in ('own', 'deg'):
        raise ValueError('famb seeds 60000-60019, construction own / deg')
    ev, erec, fam = _fam_eval(a.start, a.seed)
    src = FAMB.format(start=a.start, s=a.seed)
    policy, cfg, mid = SC._load_policy(src, a.seed)
    config = {'experiment': 'famsv', 'start': a.start, 'k': a.k, 'seed': a.seed, 'scorer': 'famb_dagger_tight_D4',
              'model_sha256': mid, 'eval_bank': P.bank_digests(ev), 'rev2_sha256': _sha(),
              'classification': 'candidate-oracle-augmented'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_famb_D4_k{a.k}', 6, 's4feval', {'experiment': 'famsv', 'start': a.start,
                                                                   'gen': 'one', 'k_verify': a.k, 'model_id': mid}, T)
    tm = P.Timer(); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = SV.sv_rollout(e, policy, cfg, a.k, T, a.seed)
            traj += [{**meta, **r, 'family': fam[e['target_id']]} for r in rows]
            summ.append({**meta, **s, 'family': fam[e['target_id']], 'start': a.start})
    if a.k == 1:
        _summ_check(summ, src + '_targets.csv', f'famb {a.start} k = 1')
    _write_eval(a.out_prefix, config, meta, summ, traj, tm)


def cmd_famwg(a):
    C.init('dense-csrell', 'one'); P.setup_logging(); C.check_prefix(a.out_prefix, 'one')
    if a.seed not in range(60000, 60020) or a.start not in ('own', 'deg'):
        raise ValueError('famb seeds 60000-60019, construction own / deg')
    ev, erec, fam = _fam_eval(a.start, a.seed)
    config = {'experiment': 'famwg', 'start': a.start, 'K': a.K, 'seed': a.seed, 'eval_bank': P.bank_digests(ev),
              'rev2_sha256': _sha()}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, 'wgreedy', a.K, 's4feval', {'experiment': 'famwg', 'start': a.start, 'gen': 'one'}, T)
    tm = P.Timer()
    tables = A.evaluate(ev, 'wgreedy', a.seed, meta, a.K, T)
    for name in ('targets', 'traj'):
        tables[name]['family'] = tables[name].target_id.map(fam); tables[name]['start'] = a.start
    if a.check_against:
        _summ_check(tables['targets'].to_dict('records'), a.check_against, f'family W-greedy K = {a.K}')
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config, tables, metadata=meta)


def _grid(cell, seed):
    from mlj_stage3 import regimes as RG
    from mlj_stage5 import grid_run as GR
    if cell not in GR.CELLS or seed not in GR.SEEDS[cell]:
        raise ValueError(f'{cell} / {seed} not a gridb cell / seed')
    ev, erec = RG.load_bank(cell, 'a7eval', seed, 'results'); ev = ev[:20]
    return RG, GR.CELLS[cell], ev


def cmd_gridsv(a):
    C.init('dense-csrell', 'one'); P.setup_logging(); C.check_prefix(a.out_prefix, 'one')
    RG, (N, kbar), ev = _grid(a.cell, a.seed)
    src = GRIDB.format(cell=a.cell, s=a.seed)
    policy, cfg, mid = SC._load_policy(src, a.seed)
    config = {'experiment': 'gridsv', 'cell': a.cell, 'k': a.k, 'seed': a.seed, 'scorer': 'gridb_dagger_tight_D4',
              'model_sha256': mid, 'eval_bank': P.bank_digests(ev), 'rev2_sha256': _sha(),
              'classification': 'candidate-oracle-augmented'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_gridb_D4_k{a.k}', 6, 'a7eval', {'experiment': 'gridsv', 'cell': a.cell, 'N': N,
                                                                   'kbar': kbar, 'gen': 'one', 'k_verify': a.k,
                                                                   'model_id': mid}, T)
    tm = P.Timer(); traj, summ = [], []
    with RG.cell_context(N, kbar), P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = SV.sv_rollout(e, policy, cfg, a.k, T, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s, 'g0_connected': int(e['connected'])})
    if a.k == 1:
        _summ_check(summ, src + '_targets.csv', f'gridb {a.cell} k = 1')
    _write_eval(a.out_prefix, config, meta, summ, traj, tm)


def cmd_gridwg(a):
    from mlj_stage2 import cells as CELLS2
    C.init('dense-csrell', 'one'); P.setup_logging(); C.check_prefix(a.out_prefix, 'one')
    RG, (N, kbar), ev = _grid(a.cell, a.seed)
    config = {'experiment': 'gridwg', 'cell': a.cell, 'K': a.K, 'seed': a.seed, 'eval_bank': P.bank_digests(ev),
              'rev2_sha256': _sha()}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = {**CELLS2.eval_meta(a.seed, f'wgreedy_K{a.K}', T, a.K, 'W', 'a7eval'), 'arm': f'wgreedy_K{a.K}',
            'cell': a.cell, 'N': N, 'kbar': kbar, 'experiment': 'gridwg'}
    tm = P.Timer()
    with RG.cell_context(N, kbar):
        tables = CELLS2.evaluate(ev, 'greedy', T, a.K, 'W', a.seed, meta)
    if a.check_against:
        _summ_check(tables['targets'].to_dict('records'), a.check_against, f'grid W-greedy K = {a.K}')
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config, tables, metadata=meta)


def _p_rand_hit(n, m, k):
    k = min(k, n)
    return 1.0 - comb(n - m, k) / comb(n, k) if n - m >= k else 1.0


def _exp_best_rand(ws, k):
    from mlj_stage5 import diag as D5
    return D5.expected_best_of_k(np.asarray(ws, float), min(k, len(ws)))


def recall_target(entry, model, cfg, traj, seed, old):
    from mlj_stage5 import diag as D5
    env = P.BankEnv(entry); tid = entry['target_id']
    law = P.CandidateLaw('seeded', seed, tid, cfg.cand_cfg())
    G, res = env.reset(entry['warm_seed']); G = G.copy(); n = G.number_of_nodes()
    rec = traj[(traj.target_id == tid) & (traj.row_kind == 'path')].set_index('step')
    rows = []
    for t in range(T):
        cands, pe, nb = law.pool(G, n, t)
        was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
        sc = D5._policy_scores(model, cfg, G, n, res, cands, pe) if cands else np.array([])
        order = list(np.argsort(-sc, kind='stable')) if cands else []
        chosen = None
        for i in order:
            sw = cands[int(i)]; P.base.apply_swap(G, sw); ok = P._valid_after(G, was, ncc); P.base.apply_swap(G, P._revert(sw))
            if ok:
                chosen = int(i); break
        Hv = G.copy(); valid = []
        for sw in cands:
            P.base.apply_swap(Hv, sw); ok = P._valid_after(Hv, was, ncc); P.base.apply_swap(Hv, P._revert(sw))
            valid.append(ok)
        r = rec.loc[t + 1]
        want = None if int(r['noop']) else (int(r['a']), int(r['b']), int(r['c']), int(r['d']))
        got = tuple(int(x) for x in cands[chosen]) if chosen is not None else None
        if got != want:
            raise RuntimeError(f'recall replay diverged at target {tid} step {t + 1}')
        vidx = [i for i in range(len(cands)) if valid[i]]
        Wv, Rv = {}, {}
        with P.ORACLE.phase('diag_replay'):
            for i in vidx:
                H = G.copy(); P.base.apply_swap(H, cands[i]); rr = env.residuals(H)
                Rv[i] = rr; Wv[i] = float(np.abs(rr).max())
        row = {'target_id': tid, 'step': t + 1, 'n_pool': len(cands), 'n_valid': len(vidx),
               'W_current': float(np.abs(res).max())}
        if chosen is not None and vidx:
            ws = np.array([Wv[i] for i in vidx]); best = float(ws.min()); m = int((ws == best).sum())
            pol = [int(i) for i in order if valid[int(i)]]
            seq = [int(i) for i in law.order(len(cands), t) if valid[int(i)]]
            row.update(W_best=best, n_best=m)
            for k in KS_RECALL:
                bp = min(Wv[i] for i in pol[:k]); bs = min(Wv[i] for i in seq[:k])
                row.update({f'hit_pol_k{k}': int(bp == best), f'reg_pol_k{k}': bp - best,
                            f'hit_seq_k{k}': int(bs == best), f'reg_seq_k{k}': bs - best,
                            f'hit_rand_k{k}': _p_rand_hit(len(ws), m, k),
                            f'reg_rand_k{k}': _exp_best_rand(ws, k) - best})
            row['rank_best_in_pol'] = 1 + min(pol.index(i) for i in vidx if Wv[i] == best)
            P.base.apply_swap(G, cands[chosen])
            res = np.asarray(env.residuals(G))
            if not np.allclose(res, Rv[chosen]) or abs(float(np.abs(res).max()) - float(r['W'])) > 1e-9:
                raise RuntimeError(f'recall replay state differs from the recorded W at target {tid} step {t + 1}')
            if old is not None:
                o = old.get((tid, t + 1))
                if o is not None and abs(o - best) > 1e-9:
                    raise RuntimeError(f'W_best differs from the stored replay at target {tid} step {t + 1}')
        rows.append(row)
    return rows


def cmd_recall(a):
    from mlj_stage2 import common as C2
    from mlj_stage5 import diag as D5
    C.init('dense', 'one'); C2.init_dense(); P.setup_logging(); C.check_prefix(a.out_prefix, 'one')
    if a.seed not in range(20) or a.name not in REPLAY_SRC:
        raise ValueError('seeds 0-19; name dagger_tight_1x / dagger_tight_D4')
    bundle = REPLAY_SRC[a.name].format(s=a.seed) + '_bundle.json'
    model, cfg, rec, traj_p, targ_p = D5.load_policy_from_arm(bundle, a.seed)
    traj = pd.read_csv(traj_p, low_memory=False)
    ents = P.load_bank(a.seed, 'eval', 20, P.BANK_DIR, build_if_missing=False)
    tg = pd.read_csv(targ_p, low_memory=False)
    tids = sorted(set(traj.target_id)); ents = [e for e in ents if e['target_id'] in tids][:a.max_targets or None]
    op = Path(OLD_REPLAY.format(name=a.name, s=a.seed)); old = None
    if op.exists():
        d = pd.read_csv(op).dropna(subset=['W_best']); old = {(int(x.target_id), int(x.step)): float(x.W_best) for x in d.itertuples()}
    config = {'experiment': 'recall', 'seed': a.seed, 'name': a.name, 'arm': rec, 'eval_bank': P.bank_digests(ents),
              'traj_sha256': P.file_sha256(traj_p), 'rev2_sha256': _sha(), 'max_targets': a.max_targets}
    if C.preflight(a.out_prefix, 'mlj_s5x_replay', config):
        return
    tm = P.Timer(); o0 = P.ORACLE.total; rows = []
    for e in ents:
        rows += [{**r, 'connected': int(bool(e['connected']))} for r in recall_target(e, model, cfg, traj, a.seed, old)]
    st = pd.DataFrame(rows)
    if 'g0_connected' in tg:
        st['connected'] = st.target_id.map(dict(zip(tg.target_id, tg.g0_connected))).fillna(st.connected).astype(int)
    ok = st.dropna(subset=['W_best']); d = ok[ok.connected == 1]
    summ = [{'name': a.name, 'seed': a.seed, 'n_steps': len(d),
             **{c: float(d[c].mean()) for c in d.columns if c.startswith(('hit_', 'reg_')) or c == 'rank_best_in_pol'}}]
    meta = {'seed': a.seed, 'experiment': 'recall', 'name': a.name, 'oracle_calls': P.ORACLE.total - o0}
    C.write_artifacts(a.out_prefix, 'mlj_s5x_replay', config,
                      {'steps': st.assign(seed=a.seed, name=a.name), 'summary': pd.DataFrame(summ),
                       'timing': pd.DataFrame([C.timing_row(meta, 'diag_replay', tm.read())])},
                      extra_files=[Path(bundle)], metadata=meta)
    C.require('dense')


_TOL = None


def _tol():
    global _TOL
    if _TOL is None:
        _TOL = np.array([float(P.base.TOL[k]) for k in P.KEYS])
    return _TOL


def _local_vals(G):
    return nx.average_clustering(G), nx.degree_assortativity_coefficient(G)


class LocalScorer:
    def __init__(self):
        self.prev = None; self.max_dev = 0.0

    def __call__(self, G, res, cands, pe, nb):
        res = np.asarray(res, np.float64); tol = _tol(); iC, ir = IDX['clustering'], IDX['assortativity']
        c0, r0 = _local_vals(G)
        if self.prev is not None:
            (pc, pr, pres) = self.prev
            dev = max(abs((c0 - pc) / tol[iC] - (res[iC] - pres[iC])), abs((r0 - pr) / tol[ir] - (res[ir] - pres[ir])))
            self.max_dev = max(self.max_dev, dev)
            if dev > 1e-3:
                raise RuntimeError(f'local C / r disagree with the oracle residual (dev {dev:.2e})')
        self.prev = (c0, r0, res.copy())
        sc = np.zeros(len(cands))
        for j, sw in enumerate(cands):
            P.base.apply_swap(G, sw)
            try:
                c1, r1 = _local_vals(G)
            finally:
                P.base.apply_swap(G, P._revert(sw))
            pr = res.copy(); pr[iC] += (c1 - c0) / tol[iC]; pr[ir] += (r1 - r0) / tol[ir]
            if not np.isfinite(pr).all():
                sc[j] = -1e9; continue
            sc[j] = -(float(np.abs(pr).max()) + 1e-3 * max(abs(pr[iC]), abs(pr[ir])))
        return sc


def cmd_local(a):
    ev, base = SC._start(argparse.Namespace(seed=a.seed, out_prefix=a.out_prefix, cmd='local'),
                         list(range(20)) + list(REG.FRESH_SEEDS))
    src = (SC.S4D4 if a.seed < 20 else SC.FRESH_D4).format(s=a.seed)
    _, cfg, _ = SC._load_policy(src, a.seed)
    config = {**base, 'experiment': 'svlocal', 'order': 'local_C_r', 'k': a.k, 'seed': a.seed, 'pool': 'benchmark',
              'rev2_sha256': _sha(), 'classification': 'candidate-oracle-augmented (non-learned local order)'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_local_k{a.k}', 6, 'eval', {'experiment': 'svlocal', 'gen': 'one', 'k_verify': a.k,
                                                               'order': 'local_C_r'}, T)
    tm = P.Timer(); traj, summ = [], []; dev = 0.0
    with P.ORACLE.phase('eval'):
        for e in ev:
            sc = LocalScorer()
            rows, s = SC.ctrl_rollout(e, sc, cfg, a.k, T, a.seed)
            dev = max(dev, sc.max_dev)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    print(f'[local] max |oracle - local| residual deviation {dev:.2e}')
    _write_eval(a.out_prefix, config, {**meta, 'local_max_dev': dev}, summ, traj, tm)


def cmd_timing(a):
    C.init('dense', 'one'); P.setup_logging()
    ev = P.load_bank(a.seed, 'eval', 20, P.BANK_DIR, build_if_missing=False)
    ev = [e for e in ev if e['connected']][:a.n]
    policy, cfg, _ = SC._load_policy(SC.S4D4.format(s=a.seed), a.seed)
    rows = []
    arms = [('policy_alone', 1, None), ('screen_k2', 2, None), ('screen_k4', 4, None)] + \
           [(f'wgreedy_K{K}', None, K) for K in (2, 4, 6, 12, 16)]
    for rep in range(a.reps):
        for name, k, K in arms:
            for e in ev:
                w0, c0, o0 = time.perf_counter(), time.process_time(), P.ORACLE.total
                if k is not None:
                    SV.sv_rollout(e, policy, cfg, k, T, a.seed)
                else:
                    P.rollout(e, P.RolloutCfg('greedy', T=T, K=K, conn='reject', rng='seeded', seed=a.seed, score='W'))
                rows.append({'rep': rep, 'arm': name, 'target_id': e['target_id'], 'wall_s': time.perf_counter() - w0,
                             'cpu_s': time.process_time() - c0, 'oracle_calls': P.ORACLE.total - o0})
    df = pd.DataFrame(rows); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    import platform, socket, os
    meta = {'host': socket.gethostname(), 'cpu': platform.processor() or platform.machine(), 'nproc': os.cpu_count(),
            'seed': a.seed, 'n_targets': len(ev), 'reps': a.reps, 'rev2_sha256': _sha(), 'CODE_VERSION': getattr(P, 'CODE_VERSION', '')}
    Path(a.out + '.meta.json').write_text(pd.Series(meta).to_json())
    print(df.groupby('arm')[['wall_s', 'cpu_s', 'oracle_calls']].mean())


def cmd_localcheck(a):
    C.init('dense', 'one'); P.setup_logging()
    ev = P.load_bank(a.seed, 'eval', 20, P.BANK_DIR, build_if_missing=False)[:a.n]
    _, cfg, _ = SC._load_policy(SC.S4D4.format(s=a.seed), a.seed)
    dev = 0.0
    for e in ev:
        sc = LocalScorer(); SC.ctrl_rollout(e, sc, cfg, 2, T, a.seed); dev = max(dev, sc.max_dev)
    print(f'[localcheck] {len(ev)} targets, max residual deviation {dev:.2e}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('famsv'); s.add_argument('--start', required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--k', type=int, required=True); s.add_argument('--out-prefix', required=True)
    s = sub.add_parser('famwg'); s.add_argument('--start', required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--K', type=int, required=True); s.add_argument('--out-prefix', required=True); s.add_argument('--check-against')
    s = sub.add_parser('gridsv'); s.add_argument('--cell', required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--k', type=int, required=True); s.add_argument('--out-prefix', required=True)
    s = sub.add_parser('gridwg'); s.add_argument('--cell', required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--K', type=int, required=True); s.add_argument('--out-prefix', required=True); s.add_argument('--check-against')
    s = sub.add_parser('recall'); s.add_argument('--seed', type=int, required=True); s.add_argument('--name', required=True)
    s.add_argument('--out-prefix', required=True); s.add_argument('--max-targets', type=int, default=0)
    s = sub.add_parser('local'); s.add_argument('--seed', type=int, required=True); s.add_argument('--k', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s = sub.add_parser('timing'); s.add_argument('--seed', type=int, default=0); s.add_argument('--n', type=int, default=10)
    s.add_argument('--reps', type=int, default=1); s.add_argument('--out', required=True)
    s = sub.add_parser('localcheck'); s.add_argument('--seed', type=int, default=0); s.add_argument('--n', type=int, default=2)
    a = ap.parse_args(argv)
    {'famsv': cmd_famsv, 'famwg': cmd_famwg, 'gridsv': cmd_gridsv, 'gridwg': cmd_gridwg, 'recall': cmd_recall,
     'local': cmd_local, 'timing': cmd_timing, 'localcheck': cmd_localcheck}[a.cmd](a)


if __name__ == '__main__':
    main()
