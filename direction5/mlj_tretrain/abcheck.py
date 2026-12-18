"""Check that two training code paths give identical results."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlj_tretrain import cells as C
from mlj_tretrain.digest import tr_digest

BANDS = ('u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1')
LABEL_FIELDS = ('target_id', 'episode', 'depth', 'beta', 'teacher_calls', 'graph', 'residual', 'candidates', 'pe',
                'label', 'teacher_W', 'deep')
STAT_FIELDS = ('teacher_calls', 'teacher_budget', 'labels', 'transitions', 'updates', 'per_target_calls',
               'deep_label_fraction', 'teacher_candidate_tight_hit_rate', 'episodes', 'losses')


def _load_ck(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def compare_state_dicts(a, b):
    if set(a) != set(b):
        return False, f'keys differ: {sorted(set(a) ^ set(b))[:5]}'
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape):
            return False, f'{k}: dtype/shape differ'
        if not torch.equal(x, y):
            return False, f'{k}: values differ (max abs {float((x.double() - y.double()).abs().max()):.3g})'
    return True, ''


def gunzip_sha256(path):
    h = hashlib.sha256()
    with gzip.open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _eq(x, y):
    if isinstance(x, float) and isinstance(y, float):
        return (x == y) or (np.isnan(x) and np.isnan(y))
    return x == y


def label_fields_equal(a, b):
    if len(a) != len(b):
        return False, f'label count {len(a)} vs {len(b)}'
    for i, (x, y) in enumerate(zip(a, b)):
        for f in LABEL_FIELDS:
            if not _eq(x.get(f), y.get(f)):
                return False, f'label {i} field {f} differs'
    return True, ''


def data_content_equal(path_a, path_b):
    ha, hb = gunzip_sha256(path_a), gunzip_sha256(path_b)
    out = {'decompressed_sha256_a': ha, 'decompressed_sha256_b': hb, 'decompressed_bytes_equal': ha == hb,
           'gzip_file_sha256_equal': hashlib.sha256(Path(path_a).read_bytes()).hexdigest()
           == hashlib.sha256(Path(path_b).read_bytes()).hexdigest()}
    if ha == hb:
        out.update(fields_equal=True, detail='')
    else:
        with gzip.open(path_a, 'rb') as f:
            da = pickle.load(f)
        with gzip.open(path_b, 'rb') as f:
            db = pickle.load(f)
        ok, why = label_fields_equal(da, db)
        out.update(fields_equal=ok, detail=why)
    out['equal'] = bool(out['decompressed_bytes_equal'] or out['fields_equal'])
    return out


def collection_stats_equal(ca, cb):
    sa, sb = ca.get('collection_stats', {}), cb.get('collection_stats', {})
    diff = [f for f in STAT_FIELDS if json.dumps(sa.get(f), sort_keys=True) != json.dumps(sb.get(f), sort_keys=True)]
    return not diff, diff


def read_targets(prefix):
    return pd.read_csv(str(prefix) + '_targets.csv').sort_values('target_id').reset_index(drop=True)


def read_traj(prefix):
    t = pd.read_csv(str(prefix) + '_traj.csv', float_precision='round_trip')
    if 'row_kind' in t:
        t = t[t.row_kind == 'path']
    return t


def prefix_rule(long_targets, short_targets, T_short):
    if list(long_targets.target_id) != list(short_targets.target_id):
        return False, 'target ids differ'
    if list(long_targets.entry_digest) != list(short_targets.entry_digest):
        return False, 'entry digests differ'
    bad = 0
    for b in BANDS:
        hl = long_targets[f'hit_{b}'].to_numpy(int); hs = short_targets[f'hit_{b}'].to_numpy(int)
        inside = (hl >= 0) & (hl <= T_short)
        bad += int((inside & (hl != hs)).sum() + ((~inside) & (hs != -1)).sum())
    return bad == 0, f'{bad} band-target cells violate the prefix rule' if bad else ''


def traj_prefix_equal(long_traj, short_traj, T_short):
    a = long_traj[long_traj.step <= T_short].sort_values(['target_id', 'step'])
    b = short_traj[short_traj.step <= T_short].sort_values(['target_id', 'step'])
    if len(a) != len(b):
        return False, f'row count {len(a)} vs {len(b)}'
    cols = ('target_id', 'step', 'W', 'g_sha1', 'noop')
    missing = [c for c in cols if c not in a or c not in b]
    if missing:
        return False, f'columns missing: {missing}'
    for c in cols:
        if not np.array_equal(a[c].to_numpy(), b[c].to_numpy()):
            return False, f'column {c} differs'
    return True, ''


def hits_equal(ta, tb):
    if list(ta.target_id) != list(tb.target_id) or list(ta.entry_digest) != list(tb.entry_digest):
        return False, 'targets differ'
    diff = [b for b in BANDS if not np.array_equal(ta[f'hit_{b}'].to_numpy(), tb[f'hit_{b}'].to_numpy())]
    return not diff, f'bands differ: {diff}' if diff else ''


def _item(name, checks):
    return {'item': name, 'passed': all(c['ok'] for c in checks), 'checks': checks}


def _c(what, ok, detail='', **kw):
    return {'check': what, 'ok': bool(ok), 'detail': detail, **kw}


def _safe(fn):
    try:
        return fn()
    except Exception as e:
        return [_c('artifacts readable', False, f'{type(e).__name__}: {e}')]


def check_a2_train(spec, learner, seed):
    def run():
        new = C.a2train_prefix(spec, learner, 60, seed, ab=True); old = C.a2train_prefix(spec, learner, 60, seed)
        cn, co = _load_ck(new + '_model.pt'), _load_ck(old + '_model.pt')
        ok, why = compare_state_dicts(cn['state_dict'], co['state_dict'])
        out = [_c('state_dict torch.equal', ok, why)]
        d = data_content_equal(new + '_data.pkl.gz', old + '_data.pkl.gz')
        out.append(_c('label data content equal (gzip header ignored)', d['equal'], d['detail'],
                      decompressed_bytes_equal=d['decompressed_bytes_equal'],
                      gzip_file_sha256_equal=d['gzip_file_sha256_equal']))
        ok, diff = collection_stats_equal(cn, co)
        out.append(_c('collection_stats equal', ok, f'differ: {diff}' if diff else ''))
        return out
    return _safe(run)


def bundle_identity(prefix, kind, checkpoint, eval_T):
    from mlj import protocol as P
    from mlj.stage1 import common as S1
    P.set_oracle('dense')
    bp = Path(str(prefix) + '_bundle.json')
    try:
        b = S1.validate_bundle(bp, kind)
    except Exception as e:
        return [_c(f'valid {kind} bundle', False, f'{type(e).__name__}: {e}')]
    meta = json.loads((bp.parent / b['manifest']).read_text())['metadata']
    mid = P.file_sha256(checkpoint)
    return [_c(f'valid {kind} bundle', True),
            _c('evaluated the intended checkpoint (model_id)', meta.get('model_id') == mid and b.get('model_id') == mid,
               f'{meta.get("model_id")} vs sha256({checkpoint})={mid}'),
            _c(f'eval_T == {eval_T}', meta.get('eval_T') == eval_T, str(meta.get('eval_T')))]


def check_eval_prefix(spec, long_prefix, short_prefix, kind=None, checkpoint=None):
    def run():
        T_short = spec.T[60]
        out = bundle_identity(long_prefix, kind, checkpoint, spec.eval_T) if kind else []
        ok1, w1 = prefix_rule(read_targets(long_prefix), read_targets(short_prefix), T_short)
        ok2, w2 = traj_prefix_equal(read_traj(long_prefix), read_traj(short_prefix), T_short)
        return out + [_c(f'prefix rule vs eval T={T_short}', ok1, w1), _c(f'traj steps 0..{T_short} identical', ok2, w2)]
    return _safe(run)


def check_b1(spec, learner, seed):
    def run():
        new = C.eval_prefix(spec, learner, 60, seed, ab=True)
        ok, why = compare_state_dicts(_load_ck(new + '_model.pt')['state_dict'],
                                      _load_ck(C.s1_checkpoint(spec, learner, seed))['state_dict'])
        out = [_c('state_dict torch.equal', ok, why)]
        out += bundle_identity(new, 'mlj_s1_b1', new + '_model.pt', spec.eval_T)
        if learner == 'bc':
            ref = C.eval_prefix(spec, 'bc', 60, seed)
            ok, why = hits_equal(read_targets(new), read_targets(ref))
            out.append(_c('all hit_u* equal to horizon_bc', ok, why))
            a, b = read_traj(new), read_traj(ref)
            ok = len(a) == len(b) and np.array_equal(a.sort_values(['target_id', 'step']).W.to_numpy(),
                                                     b.sort_values(['target_id', 'step']).W.to_numpy())
            out.append(_c('traj W bitwise equal to horizon_bc', ok))
        else:
            out += check_eval_prefix(spec, new, C.s1_eval_T60(spec, learner, seed))
        return out
    return _safe(run)


def check_value_identity(spec, seed):
    def run():
        new = _load_ck(C.value_ab_prefix(spec, seed) + '_model.pt')
        old = _load_ck(C.s1_checkpoint(spec, 'value_fiedler', seed))
        ok, why = compare_state_dicts(new['state_dict'], old['state_dict'])
        return [_c('state_dict torch.equal (train T=240 vs 60, L_c fixed)', ok, why,
                   train_T_new=new['train_meta'].get('train_T'), train_T_old=old['train_meta'].get('train_T'),
                   pairs_new=new.get('extra', {}).get('pairs'), pairs_old=old.get('extra', {}).get('pairs'))]
    return _safe(run)


def run(spec):
    s0, s01 = spec.seeds[0], spec.seeds[:2]
    items = [_item(f'AB-D dagger_tight train T60 seed {s0}', check_a2_train(spec, 'dagger_tight', s0)),
             _item(f'AB-D dagger_tight eval@{spec.eval_T} of the AB model vs Stage 1 T60 eval, seed {s0}',
                   check_eval_prefix(spec, C.eval_prefix(spec, 'dagger_tight', 60, s0, ab=True),
                                     C.s1_eval_T60(spec, 'dagger_tight', s0), 'mlj_s1_a2_eval',
                                     C.checkpoint_for(spec, 'dagger_tight', 60, s0, ab=True))),
             _item(f'AB-BT bc_tight train T60 seed {s0}', check_a2_train(spec, 'bc_tight', s0))]
    for s in s01:
        items.append(_item(f'AB-B bc train T60 seed {s}', check_b1(spec, 'bc', s)))
        items.append(_item(f'AB-R reinforce train T60 seed {s}', check_b1(spec, 'reinforce', s)))
    for learner, seeds in (('dagger_tight', (s0,)), ('bc_tight', (s0,)), ('reinforce', s01)):
        for s in seeds:
            items.append(_item(f'AB-F {learner} T60 checkpoint eval@{spec.eval_T} vs Stage 1 T60 eval, seed {s}',
                               check_eval_prefix(spec, C.eval_prefix(spec, learner, 60, s),
                                                 C.s1_eval_T60(spec, learner, s),
                                                 'mlj_s1_a2_eval' if C.FAMILY[learner] == 'a2' else 'mlj_s1_b1',
                                                 C.checkpoint_for(spec, learner, 60, s))))
    value = [{'seed': s, **check_value_identity(spec, s)[0]} for s in spec.seeds]
    out = {'passed': all(i['passed'] for i in items), 'items': items,
           'value_identity': {'n_identical': sum(v['ok'] for v in value), 'n': len(value), 'per_seed': value,
                              'note': 'finding, not a reproduction item: value training does not use T'},
           'TR_DIGEST': tr_digest(), 'spec': spec.name}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', default='main'); ap.add_argument('--smoke-dir')
    a = ap.parse_args(argv)
    spec = C.get_spec(a.spec, a.smoke_dir)
    out = run(spec)
    path = Path(C.abcheck_path(spec)); tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str)); tmp.replace(path)
    print(f'{path}: passed={out["passed"]}; value identity {out["value_identity"]["n_identical"]}/{out["value_identity"]["n"]}')
    for i in out['items']:
        if not i['passed']:
            print('FAILED', i['item'], [c for c in i['checks'] if not c['ok']])
    return 0 if out['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
