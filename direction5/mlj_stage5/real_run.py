"""`realb` (plan §12.2, §12.4-3/4/5/6/8/10/11): Protocol B on real networks. Oracle dense-csrell, generator one.

Networks: the 11 of the manuscript's 17 with N <= 500 (NETWORKS; loaded from real_networks/edgelists with the rule of
exp_d5_25_realdeg._load_real, copied: simple graph, largest component, nodes relabelled 0..n-1; all 11 are already
simple and connected). Target = the network's own five metrics recomputed under the installed oracle
(``mlj_stage4.families.target_of``; network_stats.csv is NOT read). Start graphs (split ``s5real``, code 23,
target_id = network index): ``own`` / ``deg`` of ``mlj_stage4.starts.build_start`` (called unmodified with the network
as source), protocol seeds 70000-70019 (evaluation; start s) and 71000-71039 (own-network training starts). Both
constructions keep the network's degree sequence, so the network itself is a reachable witness.
Bank: ``results/g0bank_r_mlj_s5_real/<network>_<start>/`` (one file per seed, Stage 5 sidecar).
Methods (one job = network x construction x method, all 20 starts; start s is rolled out with protocol seed 70000 + s):
  random, wgreedy_K6, wgreedy_K32, teacher_wl1_K8                  search / reference
  transfer_bench_1x, transfer_bench_D4, transfer_fam_own_1x, transfer_famb_D4   frozen N = 200 policies (TRANSFER):
      model seed s (bench: Stage 1 a2train / Stage 4 bud D4 seed s; fam: Stage 4 fam own 1x / Stage 5 famb own D4
      seed 60000 + s) is paired with start s
  own_dagger_1x   tight DAgger 1x trained on the network's own-start training graphs (71000.., first 12 with
                  W(G0) > 1, at most 40 draws), model seed 70000 + s for s = 0..9, evaluated on own and deg start s
                  (same target as evaluation by design; start graphs disjoint)
T: one rollout to T_N = max(60, round(m / 10)); the main tables are its exact T = 60 prefix (mlj_stage3.a7_cells.
split_prefix), *_tn tables the full horizon.

CLI (from direction5):
  python -m mlj_stage5.real_run bank --network dolphins --start own --seed-registry results/mlj_s5_r_mlj_s5_seedreg_nas_bundle.json
  python -m mlj_stage5.real_run eval --network dolphins --start own --method wgreedy_K32 \
      --out-prefix results/mlj_s5_r_mlj_s5_realb_dolphins_own_wgreedy_K32
  python -m mlj_stage5.real_run train --network dolphins --model-seed 0 \
      --out-prefix results/mlj_s5_r_mlj_s5_realb_dolphins_own_dagger_1x_seed70000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from mlj_stage2 import cells as CELLS2
from mlj_stage3 import a7_cells as A7
from mlj_stage3 import regimes as RG
from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage4 import families as FAM
from mlj_stage4 import starts as ST
from mlj_stage5 import banks as B
from mlj_stage5 import common as C
from mlj_stage5 import registry as REG

P = C.P
ORACLE_MODE = 'dense-csrell'
SPLIT = 's5real'
NETWORKS = ('dolphins', 'as_19990829', 'polbooks', 'adjnoun', 'football', 'jazz', 'celegans_neural', 'copenhagen_calls',
            'netscience', 'celegans_metabolic', 'copenhagen_sms')
INDEX = {n: i for i, n in enumerate(NETWORKS)}
STARTS = ('own', 'deg')
EVAL_SEEDS = tuple(range(70000, 70020))
TRAIN_SEED0, TRAIN_N, TRAIN_MAX = 71000, 12, 40
OWN_MODEL_SEEDS = tuple(range(10))
EDGEDIR = Path('real_networks/edgelists')
BANK_ROOT = 'results/g0bank_r_mlj_s5_real'
S1, S4, S5 = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s4_r_mlj_s4', 'results/mlj_s5_r_mlj_s5'
SEARCH = {'random': ('random', None, 'W'), 'wgreedy_K6': ('greedy', 6, 'W'), 'wgreedy_K32': ('greedy', 32, 'W'),
          'teacher_wl1_K8': ('greedy', 8, 'wl1')}
TRANSFER = {'transfer_bench_1x': (S1 + '_a2train_dagger_tight_seed{s}', 0),
            'transfer_bench_D4': (S4 + '_bud_dagger_tight_D4_seed{s}', 0),
            'transfer_fam_own_1x': (S4 + '_fam_own_dec_dagger_tight_seed{s}', 60000),
            'transfer_famb_D4': (S5 + '_famb_own_dagger_tight_D4_seed{s}', 60000)}
METHODS = tuple(SEARCH) + tuple(TRANSFER)


def load_network(label):
    """Copy of exp_d5_25_realdeg._load_real (simple, largest component, nodes 0..n-1)."""
    G = nx.read_edgelist(EDGEDIR / f'{label}.edgelist')
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def t_n(G):
    return max(60, int(round(G.number_of_edges() / 10)))


def bank_dir(label, start, root=BANK_ROOT):
    return Path(root) / f'{label}_{start}'


# ───────────────────────────── bank ─────────────────────────────
def build_real(label, start, seeds, root=BANK_ROOT, ineligible=frozenset(), registry_id=''):
    C.require(ORACLE_MODE)
    G = load_network(label); tid = INDEX[label]
    target = FAM.target_of(G)
    if target is None:
        raise RuntimeError(f'{label}: target not finite')
    d = bank_dir(label, start, root); out = []
    for s in seeds:
        bf = B.bank_file(d, s, SPLIT)
        with B.locked(bf):
            bank, side = B.read_raw(d, s, SPLIT)
            if side is not None:
                B.check_side(side, bank, s, SPLIT, f'{d.name}/seed{s}'); out.append(s); continue
            if (SPLIT, s, tid) in ineligible or tid in ineligible:
                rec = {'target_id': tid, 'status': 'skipped_collision', 'eligible': False}; have = {}
            else:
                warm = P.derived_seed(SPLIT, s, tid, 'warm'); t0, c0 = time.time(), time.process_time()
                G0, info = ST.build_start(start, target, G, warm)
                grec = info.pop('graph_rec', None) or P.graph_to_record(G0); info.pop('ops', None)
                tc = {'network': label, 'start': start, 'n_src': G.number_of_nodes(), 'm_src': G.number_of_edges()}
                e = P.make_entry(s, SPLIT, tid, target, warm, grec, info.pop('py_rng'), info.pop('np_rng'), None, None, tc,
                                 rng_design=B.FAM_DESIGN, target_seed_derived=P.derived_seed(SPLIT, s, tid, 'target'))
                e['build_wall_s'] = round(time.time() - t0, 3); e['build_cpu_s'] = round(time.process_time() - c0, 3)
                P.validate_entry(e, 'real_bank')
                if [G0.degree(i) for i in range(len(G))] != [G.degree(i) for i in range(len(G))] or not nx.is_connected(G0):
                    raise RuntimeError(f'{label} {start} seed {s}: start graph does not keep the degree sequence / is disconnected')
                have = {tid: e}
                rec = {'target_id': tid, 'status': 'built', 'eligible': True, 'W0': C.w0(e), 'entry_digest': e['entry_digest'],
                       'build_cpu_s': e['build_cpu_s'], 'connected': True,
                       **{k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))}}
            B.write(d, s, SPLIT, have, {'kind': 's5real', 'network': label, 'start': start, 'registry_id': registry_id,
                                        'network_sha1': P.edge_sha1(G), 'target': target, 'slots': [rec],
                                        'stage_caps': ST.STAGE_CAPS}, {'network': label, 'start': start})
        out.append(s)
    return out


def load_real(label, start, seed, root=BANK_ROOT):
    """The entry of (network, construction, seed) or None (collision slot). Validated, never builds."""
    C.require(ORACLE_MODE)
    by, side = B.load(bank_dir(label, start, root), seed, SPLIT, expect={'kind': 's5real', 'network': label, 'start': start})
    if side['network_sha1'] != P.edge_sha1(load_network(label)):
        raise ValueError(f'{label}: bank built from another edge list')
    return by.get(INDEX[label]), side


# ───────────────────────────── policies ─────────────────────────────
def load_policy_any(bundle, seed):
    """(net, cfg, record) of the tight policy linked by a Stage 1 a2train / a2eval, Stage 4 or Stage 5 arm bundle.
    Checkpoint provenance (CODE_VERSION, producer digest) and the training fingerprint are recomputed; the
    installed oracle may differ from the training oracle (dense vs dense-csrell: identical exact metrics)."""
    from mlj.stage1 import common as S1C
    bundle = Path(bundle); b = json.loads(bundle.read_text()); kind = b.get('kind', '')
    st, _ = P.bundle_status(bundle)
    if st != 'complete':                                   # review minor: the bundle itself must be complete
        raise ValueError(f'{bundle.name}: {st}')
    if len(b.get('models', {})) != 1:
        raise ValueError(f'{bundle.name}: must link exactly one checkpoint')
    mp = bundle.parent / next(iter(b['models']))
    if P.file_sha256(mp) != next(iter(b['models'].values())):
        raise ValueError(f'{bundle.name}: checkpoint sha256 differs from the bundle')
    ck = P.torch_load(mp)
    if ck.get('CODE_VERSION') != P.code_version():
        raise ValueError(f'{mp.name}: CODE_VERSION mismatch')
    if kind.startswith('mlj_s1_'):
        fp = S1C.fingerprint(train_meta=ck['train_meta'], model_cfg=ck['cfg'], train_bank=ck['train_bank']) \
            if 'stage1_source' in ck else None
        if ck.get('stage1_source') != S1C.source_digest() or fp != ck['train_fingerprint']:
            raise ValueError(f'{mp.name}: Stage 1 checkpoint provenance / fingerprint mismatch')
    elif kind in ('mlj_s4_arm', 'mlj_s5_arm'):
        if ck.get('stage4_source') != C4.source_digest() or C4.train_fingerprint(
                ck['oracle_mode'], ck['gen'], ck['train_meta'], ck['cfg'], ck['train_bank']) != ck['train_fingerprint']:
            raise ValueError(f'{mp.name}: Stage 4 checkpoint provenance / fingerprint mismatch')
    else:
        raise ValueError(f'{bundle.name}: unsupported kind {kind}')
    if ck['method'] != 'dagger' or ck['train_meta'].get('seed') != seed:
        raise ValueError(f'{mp.name}: not a tight DAgger checkpoint of seed {seed}')
    net, cfg = A.model_from(ck)
    return net, cfg, {'bundle': str(bundle), 'kind': kind, 'model_sha256': P.file_sha256(mp), 'seed': seed,
                      'train_oracle_mode': ck.get('oracle_mode', 'dense')}


# ───────────────────────────── evaluation ─────────────────────────────
def eval_one(e, kind, K, score, seed, meta, kw, tn):
    full = CELLS2.evaluate([e], kind, tn, K, score, seed, {**meta, 'eval_T': tn, 'tscale': int(tn > 60)}, **kw)
    if tn == 60:
        return full
    pre = A7.split_prefix(full, 60, {**meta, 'tscale': 1, 'prefix_of_T': tn})
    return {'bands': pre['bands'], 'targets': pre['targets'], 'traj': full['traj'], 'bands_tn': full['bands'],
            'targets_tn': full['targets']}


def cat(parts):
    keys = sorted({k for p in parts for k in p})
    return {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in keys}


def cmd_eval(a):
    C.check_prefix(a.out_prefix, 'one')
    dev = C.is_pilot(a.out_prefix) or C.is_smoke(a.out_prefix)
    seeds = list(a.seeds) if a.seeds else list(EVAL_SEEDS)
    if (seeds != list(EVAL_SEEDS)) != dev:
        raise ValueError('a subset of starts is a pilot / smoke option, and pilots use a subset')
    G = load_network(a.network); N, m = G.number_of_nodes(), G.number_of_edges(); tn = a.tn or t_n(G)
    if a.tn and not dev:
        raise ValueError('--tn is a pilot option')
    ents = {}
    for s in seeds:
        e, side = load_real(a.network, a.start, s, a.bank_root)
        if e is not None:
            ents[s] = e
    inputs, models = [], {}
    if a.method in TRANSFER:
        pat, off = TRANSFER[a.method]
        for s in ents:
            ms = (s - EVAL_SEEDS[0]) + off if s in EVAL_SEEDS else off
            bp = Path(pat.format(s=ms) + '_bundle.json'); inputs.append(bp); models[s] = (bp, ms)
    config = {'experiment': 'realb', 'network': a.network, 'start': a.start, 'method': a.method, 'seeds': seeds,
              'T_N': tn, 'eval_bank': P.bank_digests(list(ents.values())), 'network_sha1': P.edge_sha1(G),
              'models': {str(s): P.file_sha256(bp) for s, (bp, _) in models.items()}}
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    tm = P.Timer(); parts = []
    with RG.cell_context(N, 2 * m / N):
        for s, e in ents.items():
            meta = {**CELLS2.eval_meta(s, a.method, 60, 6, 'W', 's5real'), 'arm': a.method, 'network': a.network,
                    'start': a.start, 'start_seed': s, 'N': N, 'm': m, 'experiment': 'realb'}
            if a.method in SEARCH:
                kind, K, score = SEARCH[a.method]; kw = {}
            else:
                net, cfg, rec = load_policy_any(*models[s]); kind, K, score = 'learned', 6, 'W'
                kw = {'policy': net, 'pcfg': cfg}; meta.update(model_seed=models[s][1], model_id=rec['model_sha256'],
                                                             transfer='frozen N=200 policy')
            parts.append(eval_one(e, kind, K, score, s, meta, kw, tn))
    tables = cat(parts)
    tables['timing'] = pd.DataFrame([C.timing_row({'arm': a.method, 'network': a.network, 'start': a.start}, 'eval', tm.read())])
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, extra_files=inputs,
                      metadata={'experiment': 'realb', 'T_N': tn, 'n_starts': len(ents), 'collision_skipped': len(seeds) - len(ents),
                                'label': 'transfer' if a.method in TRANSFER else 'search'})


def train_set(label, root=BANK_ROOT):
    """First TRAIN_N own-start training graphs with W(G0) > 1 (seeds 71000.., at most TRAIN_MAX draws)."""
    out, drawn = [], 0
    for s in range(TRAIN_SEED0, TRAIN_SEED0 + TRAIN_MAX):
        drawn += 1
        e, _ = load_real(label, 'own', s, root)
        if e is not None and C.w0(e) > 1.0:
            out.append(e)
        if len(out) == TRAIN_N:
            break
    return out, {'n': len(out), 'n_drawn': drawn, 'seeds': [e['seed'] for e in out], 'exhausted': len(out) < TRAIN_N}


def cmd_train(a):
    C.check_prefix(a.out_prefix, 'one')
    dev = C.is_pilot(a.out_prefix) or C.is_smoke(a.out_prefix)
    if not dev and (a.model_seed not in OWN_MODEL_SEEDS or a.quota != A.TIGHT['quota']):
        raise ValueError('own-network learners: model seeds 0-9, quota 10,000')
    G = load_network(a.network); N, m = G.number_of_nodes(), G.number_of_edges(); tn = a.tn or t_n(G)
    tr, trec = train_set(a.network, a.bank_root)
    if dev and a.train_n:
        tr = tr[:a.train_n]
    s = EVAL_SEEDS[a.model_seed]
    ev = {st: load_real(a.network, st, s, a.bank_root)[0] for st in STARTS}
    for st, e in ev.items():                                    # same target by design; start graphs must differ
        if e is not None and e['entry_digest'] in {x['entry_digest'] for x in tr}:
            raise RuntimeError(f'{a.network}: an evaluation start graph is in the training set')
    config = {'experiment': 'realb', 'network': a.network, 'method': 'own_dagger_1x', 'model_seed': a.model_seed,
              'train_seed': s, 'quota': a.quota, 'updates': a.updates, 'T_N': tn, 'train_bank': P.bank_digests(tr),
              'train_record': trec, 'eval_bank': {st: (e['entry_digest'] if e else '') for st, e in ev.items()}}
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    if not tr:
        C.write_excluded(a.out_prefix, config, 'no own-start training graph with W(G0) > 1', trec); return
    mw = C.mem_wait(a.mem_need_gb or 8.0, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=C.MEM_MAX_WAIT_S)
    path = a.out_prefix + '_model.pt'
    try:
        with RG.cell_context(N, 2 * m / N):
            ck = A.train_tight('dagger_tight', s, tr, path, {'quota': a.quota, 'updates': a.updates, 'train_T': 60},
                               {'experiment': 'realb', 'network': a.network, 'start': 'own', 'train': 'own-network'})
    except A.Excluded as ex:
        C.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics); C.release(mw); return
    net, cfg = A.model_from(ck); parts = []
    with RG.cell_context(N, 2 * m / N):
        for st, e in ev.items():
            if e is None:
                continue
            meta = {**CELLS2.eval_meta(s, 'own_dagger_1x', 60, 6, 'W', 's5real'), 'arm': 'own_dagger_1x', 'network': a.network,
                    'start': st, 'start_seed': s, 'N': N, 'm': m, 'experiment': 'realb', 'model_seed': a.model_seed,
                    'train_fingerprint': ck['train_fingerprint']}
            parts.append(eval_one(e, 'learned', 6, 'W', s, meta, {'policy': net, 'pcfg': cfg}, tn))
    tables = cat(parts)
    tables['timing'] = pd.DataFrame([C.timing_row({'arm': 'own_dagger_1x'}, 'train_original', ck['train_cost'])])
    tables['train'] = A.train_table({'arm': 'own_dagger_1x', 'network': a.network, 'seed': s}, ck).assign(mem_wait_s=mw['wait_s'])
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, checkpoints=[path],
                      metadata={'experiment': 'realb', 'T_N': tn, 'mem_wait': mw, 'training': ck.get('extra', {}),
                                'note': 'trained on the same network target (other start graphs): reviewer control'})
    C.release(mw)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bank')
    b.add_argument('--network', required=True, choices=NETWORKS); b.add_argument('--start', required=True, choices=STARTS)
    b.add_argument('--train', action='store_true', help='also the own training starts 71000-71039 (own only)')
    b.add_argument('--seeds', type=int, nargs='*'); b.add_argument('--bank-root', default=BANK_ROOT)
    b.add_argument('--seed-registry')
    r = sub.add_parser('ready', help='load-validate the start graphs of a finished bank job (local stand-in for a mirror)')
    r.add_argument('--network', required=True, choices=NETWORKS); r.add_argument('--start', required=True, choices=STARTS)
    r.add_argument('--train', action='store_true'); r.add_argument('--bank-root', default=BANK_ROOT)
    e = sub.add_parser('eval')
    e.add_argument('--network', required=True, choices=NETWORKS); e.add_argument('--start', required=True, choices=STARTS)
    e.add_argument('--method', required=True, choices=METHODS); e.add_argument('--out-prefix', required=True)
    e.add_argument('--seeds', type=int, nargs='*'); e.add_argument('--bank-root', default=BANK_ROOT)
    e.add_argument('--tn', type=int, default=0)
    t = sub.add_parser('train')
    t.add_argument('--network', required=True, choices=NETWORKS); t.add_argument('--model-seed', type=int, required=True)
    t.add_argument('--out-prefix', required=True); t.add_argument('--bank-root', default=BANK_ROOT)
    t.add_argument('--quota', type=int, default=A.TIGHT['quota']); t.add_argument('--updates', type=int, default=A.TIGHT['updates'])
    t.add_argument('--train-n', type=int, default=0); t.add_argument('--tn', type=int, default=0)
    t.add_argument('--mem-need-gb', type=float); t.add_argument('--mem-priority', type=int, default=50)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    if a.cmd == 'bank':
        seeds = list(a.seeds) if a.seeds else list(EVAL_SEEDS) + (list(range(TRAIN_SEED0, TRAIN_SEED0 + TRAIN_MAX)) if a.train else [])
        if a.train and a.start != 'own':
            raise ValueError('training starts are own only')
        dev = all(s in C.DEV_SEEDS for s in seeds)
        if dev != ('_pilot' in a.bank_root or '_smoke' in a.bank_root):
            raise ValueError('dev seeds build under a *_pilot / *_smoke bank root, and only dev seeds do')
        bad = set()
        reg_id = 'none(dev)'
        if not dev:
            if not a.seed_registry:
                raise ValueError('non-dev bank builds require --seed-registry')
            side = REG.load_registry(a.seed_registry); reg_id = P.file_sha256(a.seed_registry)
            bad = {(sp, s, t) for (sp, s, t) in side['ineligible'] if sp == SPLIT}
        done = build_real(a.network, a.start, seeds, a.bank_root, bad, reg_id)
        print(f'{a.network} {a.start}: {len(done)} start graphs')
    elif a.cmd == 'ready':
        seeds = list(range(TRAIN_SEED0, TRAIN_SEED0 + TRAIN_MAX)) if a.train else list(EVAL_SEEDS)
        n = sum(load_real(a.network, a.start, s, a.bank_root)[0] is not None for s in seeds)
        print(f'ready {a.network} {a.start}{" train" if a.train else ""}: {n} start graphs')
    elif a.cmd == 'eval':
        cmd_eval(a)
    else:
        cmd_train(a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
