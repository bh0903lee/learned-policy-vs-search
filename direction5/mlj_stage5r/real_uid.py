"""realb `own_dagger_1x` with unique training target ids (fix 11-27; journal_MLJ/realb_own_uid_fix_1127.md).

Defect fixed: every own-start training entry of a network carries ``target_id = INDEX[network]`` (one target, the
network itself), so the frozen trainer refuses the set (``mlj_stage4.common.assert_unique_ids``; also
``mlj.stage1.imitation.train_imitation``). ``target_id`` also keys the per-target teacher quota and the seeded
candidate streams ``CandidateLaw('seeded', seed, target_id)``; with ``target_id = INDEX`` and training seed
70000 + s (= the evaluation protocol seed of start s) the training candidate streams would coincide with those of the
evaluation rollouts.

Fix (option x): the training entries of ``mlj_stage5.real_run.train_set`` (read only, unchanged) are deep-copied with
``target_id := entry seed`` (71000..71039; never 0-10, the evaluation target ids), their ``entry_digest`` is recomputed
(``target_id`` is a digest field) and validated (``P.validate_entry``; ``P.BankEnv`` constructs on them), and the
old -> new digest map is recorded in the bundle config. Everything else is ``real_run.cmd_train``: the same
``A.train_tight('dagger_tight', 70000 + s, ...)`` call and recipe (quota 10,000, updates 300, train_T 60), the same
evaluation (own and deg start s, unmodified evaluation entries, T_N horizon with the T = 60 prefix), kind
``mlj_s5_arm`` and arm label ``own_dagger_1x``. Outputs go to NEW prefixes
``results/mlj_s5_r_mlj_s5_realb_<network>_own_dagger_1x_uid_seed<70000 + s>``.

CLI (from direction5):
  python -m mlj_stage5r.real_uid train --network dolphins --model-seed 0 \
      --out-prefix results/mlj_s5_r_mlj_s5_realb_dolphins_own_dagger_1x_uid_seed70000
  python -m mlj_stage5r.real_uid check [--bank-root ...] [--out report.json]   registry check 5 extension
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd

from mlj_stage2 import cells as CELLS2
from mlj_stage3 import regimes as RG
from mlj_stage4 import arms as A
from mlj_stage5 import common as C
from mlj_stage5 import real_run as RR

P = C.P
PKG = Path(__file__).resolve().parent
PRODUCER_MODULES = ('__init__.py', 'real_uid.py')
ARM = 'own_dagger_1x'                  # analysis label (realb family m = 220 unchanged)
RELABEL_RULE = 'target_id := entry seed (71000..71039); entry_digest recomputed'
EVAL_TIDS = frozenset(range(len(RR.NETWORKS)))
TRAIN_SEEDS = tuple(range(RR.TRAIN_SEED0, RR.TRAIN_SEED0 + RR.TRAIN_MAX))
_DIGEST = {}


def source_digest():
    """Stage 5r producer digest: sha256 over PRODUCER_MODULES (name + bytes, sorted), same algorithm as Stage 5."""
    if 'v' not in _DIGEST:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _DIGEST['v'] = h.hexdigest()
    return _DIGEST['v']


def uid_prefix(network, model_seed, root=C.ROOT):
    return f'{root}_realb_{network}_{ARM}_uid_seed{RR.EVAL_SEEDS[model_seed]}'


# ───────────────────────────── relabel ─────────────────────────────
def relabel(entries):
    """Deep copies with target_id = entry seed; (copies, [{seed, old/new target_id, old/new entry_digest}])."""
    out, rows = [], []
    for e in entries:
        if e['split'] != RR.SPLIT or int(e['seed']) not in TRAIN_SEEDS:
            raise ValueError(f'relabel: not an own-network training entry ({e["split"]} seed {e["seed"]})')
        if e.get('rng_design') == P.BANK_RNG_DESIGN:
            # the stored derived seeds of a mixed-v1 entry are keyed by target_id: relabelling would invalidate them
            raise ValueError(f'relabel: rng_design {P.BANK_RNG_DESIGN} entries cannot be relabelled')
        if P.entry_digest(e) != e['entry_digest']:
            raise ValueError(f'relabel: seed {e["seed"]}: stored entry digest does not match its content')
        x = copy.deepcopy(e); x['target_id'] = int(e['seed'])
        x['entry_digest'] = P.entry_digest(x)
        P.validate_entry(x, 'stage5r relabel')
        out.append(x)
        rows.append({'seed': int(e['seed']), 'old_target_id': int(e['target_id']), 'new_target_id': x['target_id'],
                     'old_entry_digest': e['entry_digest'], 'new_entry_digest': x['entry_digest']})
    ids = [x['target_id'] for x in out]
    if len(set(ids)) != len(ids) or set(ids) & EVAL_TIDS:
        raise RuntimeError(f'relabel: training target ids not unique / overlap the evaluation ids: {ids}')
    return out, rows


def train_set_uid(label, root=RR.BANK_ROOT):
    """real_run.train_set (unchanged selection: first 12 own starts with W(G0) > 1 among seeds 71000..71039), relabelled."""
    tr, trec = RR.train_set(label, root)
    new, rows = relabel(tr)
    return tr, new, trec, rows


def assert_disjoint(ev, tr_old, tr_new, train_seed):
    """Evaluation start graphs are not training graphs (old or new digest), evaluation target ids are not training ids,
    and no training candidate stream (train_seed, target_id) equals an evaluation stream (train_seed, INDEX)."""
    digests = {x['entry_digest'] for x in tr_old} | {x['entry_digest'] for x in tr_new}
    tids = {x['target_id'] for x in tr_new}
    for st, e in ev.items():
        if e is None:
            continue
        if e['entry_digest'] in digests:
            raise RuntimeError(f'{st}: an evaluation start graph is in the training set')
        if e['target_id'] in tids:
            raise RuntimeError(f'{st}: evaluation target id {e["target_id"]} is a training target id')
    if {(train_seed, t) for t in tids} & {(train_seed, t) for t in EVAL_TIDS}:
        raise RuntimeError('a training candidate stream equals an evaluation stream')


# ───────────────────────────── train + evaluate (= real_run.cmd_train with relabelled ids) ─────────────────────────────
def cmd_train(a):
    C.check_prefix(a.out_prefix, 'one')
    dev = C.is_pilot(a.out_prefix) or C.is_smoke(a.out_prefix)
    if not dev:
        if a.model_seed not in RR.OWN_MODEL_SEEDS or a.quota != A.TIGHT['quota'] or a.updates != A.TIGHT['updates'] \
                or a.train_n or a.tn:
            raise ValueError('own-network learners: model seeds 0-9, quota 10,000, updates 300; --train-n / --tn are pilot options')
        if Path(a.out_prefix).name != Path(uid_prefix(a.network, a.model_seed)).name:
            raise ValueError(f'production prefix must be {uid_prefix(a.network, a.model_seed)}')
    G = RR.load_network(a.network); N, m = G.number_of_nodes(), G.number_of_edges(); tn = a.tn or RR.t_n(G)
    tr_old, tr, trec, rows = train_set_uid(a.network, a.bank_root)
    if dev and a.train_n:
        tr, tr_old, rows = tr[:a.train_n], tr_old[:a.train_n], rows[:a.train_n]
    s = RR.EVAL_SEEDS[a.model_seed]
    ev = {st: RR.load_real(a.network, st, s, a.bank_root)[0] for st in RR.STARTS}
    assert_disjoint(ev, tr_old, tr, s)
    config = {'experiment': 'realb', 'network': a.network, 'method': ARM, 'model_seed': a.model_seed,
              'train_seed': s, 'quota': a.quota, 'updates': a.updates, 'T_N': tn, 'train_bank': P.bank_digests(tr),
              'train_record': trec, 'eval_bank': {st: (e['entry_digest'] if e else '') for st, e in ev.items()},
              'train_ids': {'rule': RELABEL_RULE, 'map': rows}, 'stage5r_source': source_digest()}
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    if not tr:
        C.write_excluded(a.out_prefix, config, 'no own-start training graph with W(G0) > 1', trec); return
    mw = C.mem_wait(a.mem_need_gb or 8.0, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=C.MEM_MAX_WAIT_S)
    path = a.out_prefix + '_model.pt'
    try:
        with RG.cell_context(N, 2 * m / N):
            ck = A.train_tight('dagger_tight', s, tr, path, {'quota': a.quota, 'updates': a.updates, 'train_T': 60},
                               {'experiment': 'realb', 'network': a.network, 'start': 'own', 'train': 'own-network',
                                'train_ids': 'uid_seed', 'stage5r_source': source_digest()})
    except A.Excluded as ex:
        C.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics); C.release(mw); return
    net, cfg = A.model_from(ck); parts = []
    with RG.cell_context(N, 2 * m / N):
        for st, e in ev.items():
            if e is None:
                continue
            meta = {**CELLS2.eval_meta(s, ARM, 60, 6, 'W', 's5real'), 'arm': ARM, 'network': a.network,
                    'start': st, 'start_seed': s, 'N': N, 'm': m, 'experiment': 'realb', 'model_seed': a.model_seed,
                    'train_fingerprint': ck['train_fingerprint'], 'train_ids': 'uid_seed'}
            parts.append(RR.eval_one(e, 'learned', 6, 'W', s, meta, {'policy': net, 'pcfg': cfg}, tn))
    tables = RR.cat(parts)
    tables['timing'] = pd.DataFrame([C.timing_row({'arm': ARM}, 'train_original', ck['train_cost'])])
    tables['train'] = A.train_table({'arm': ARM, 'network': a.network, 'seed': s}, ck).assign(mem_wait_s=mw['wait_s'])
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, checkpoints=[path],
                      metadata={'experiment': 'realb', 'T_N': tn, 'mem_wait': mw, 'training': ck.get('extra', {}),
                                'train_ids': RELABEL_RULE, 'stage5r_source': source_digest(),
                                'note': 'trained on the same network target (other start graphs): reviewer control'})
    C.release(mw)


# ───────────────────────────── registry check 5 extension ─────────────────────────────
def static_check():
    """Largest-extent training-id set of every network: unique, inside 71000..71039, disjoint from the eval ids 0-10."""
    ids = list(TRAIN_SEEDS)
    ok = len(set(ids)) == len(ids) and not set(ids) & EVAL_TIDS
    return {'check': '5r_realb_own_train_ids_unique', 'n': len(RR.NETWORKS), 'status': 'pass' if ok else 'fail',
            'detail': json.dumps({'id_range': [ids[0], ids[-1]], 'eval_ids': sorted(EVAL_TIDS)})}


def check_banks(root=RR.BANK_ROOT, networks=RR.NETWORKS):
    """Per network with a built own training bank: the relabelled set is unique / disjoint, validates, constructs a
    BankEnv, and differs from every evaluation start graph of model seeds 0-9."""
    rows = [static_check()]
    for net in networks:
        try:
            tr_old, tr, trec, _ = train_set_uid(net, root)
        except FileNotFoundError as ex:
            rows.append({'check': f'5r_{net}', 'n': 0, 'status': 'no_bank', 'detail': str(ex)[:200]}); continue
        for x in tr:
            P.BankEnv(x)
        for ms in RR.OWN_MODEL_SEEDS:
            s = RR.EVAL_SEEDS[ms]
            assert_disjoint({st: RR.load_real(net, st, s, root)[0] for st in RR.STARTS}, tr_old, tr, s)
        rows.append({'check': f'5r_{net}', 'n': len(tr), 'status': 'pass',
                     'detail': json.dumps({'ids': [x['target_id'] for x in tr], 'n_drawn': trec['n_drawn']})})
    return rows


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--network', required=True, choices=RR.NETWORKS); t.add_argument('--model-seed', type=int, required=True)
    t.add_argument('--out-prefix', required=True); t.add_argument('--bank-root', default=RR.BANK_ROOT)
    t.add_argument('--quota', type=int, default=A.TIGHT['quota']); t.add_argument('--updates', type=int, default=A.TIGHT['updates'])
    t.add_argument('--train-n', type=int, default=0); t.add_argument('--tn', type=int, default=0)
    t.add_argument('--mem-need-gb', type=float); t.add_argument('--mem-priority', type=int, default=50)
    c = sub.add_parser('check')
    c.add_argument('--bank-root', default=RR.BANK_ROOT); c.add_argument('--network', nargs='*', default=list(RR.NETWORKS))
    c.add_argument('--out')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(RR.ORACLE_MODE, 'one'); P.setup_logging()
    if a.cmd == 'train':
        cmd_train(a)
    else:
        rows = check_banks(a.bank_root, a.network)
        bad = [r for r in rows if r['status'] == 'fail']
        doc = {'stage5r_source': source_digest(), 'checks': rows, 'ok': not bad}
        if a.out:
            P.atomic_write_text(Path(a.out), json.dumps(doc, indent=1))
        print(json.dumps(doc, indent=1))
        if bad:
            raise SystemExit(1)
    C.require(RR.ORACLE_MODE)


if __name__ == '__main__':
    main()
