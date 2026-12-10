"""TR registry: seed x cell -> exact validated bundle (plan 개정 1113; 5.2). One explicit file, no available-case
subsets: any missing / invalid / mismatching bundle makes the whole registry fail (nothing is written).

Cells: learner@T for (dagger_tight 60/120/240, bc_tight 60/240, reinforce 60/240, bc 60/120/240) and the references
random, wgreedy (Stage 1 horizon bundles); with --fixep also dagger_tight_fixep@240.
Checks per bundle: Stage 1 `validate_bundle` with the expected kind (recomputed fingerprint, file hashes, CODE_VERSION,
ORACLE_ID, Stage 1 source); manifest metadata seed / method / label / eval_T / K=6 / score W / conn reject / rng seeded
/ eps_profile tol / train_T; model_id = sha256 of the expected checkpoint; A2 training bundles validated with their
config (train_T, stop band 0.1, method, quota, teacher budget, updates); B1 checkpoints' train_meta (train_T,
episodes, method, seed); targets 0..n-1 with entry_digest equal to the evaluation bank; population = bank `connected`.

CLI (from direction5): python -m mlj_tretrain.registry --spec main [--fixep]  -> results/mlj_tr_r_mlj_tr_registry[_fixep].json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from mlj_tretrain import cells as C
from mlj_tretrain.digest import tr_digest

EVAL_KIND = {'a2': 'mlj_s1_a2_eval', 'b1': 'mlj_s1_b1', 'horizon': 'mlj_s1_horizon'}


def cell_list(fixep=False):
    out = [(L, T) for L in C.LEARNERS for T in C.TRAIN_TS[L]] + [(r, None) for r in C.REFERENCES]
    if fixep:
        out.append(('dagger_tight_fixep', 240))
    return out


def cell_name(learner, T):
    return learner if T is None else f'{learner}@T{T}'


def bank_entries(spec, seed):
    p = Path(spec.bank_dir) / f'g0bank_r_mlj_seed{seed}_eval_dense.json'
    ents = json.loads(p.read_text())['entries']
    ents = [e for e in ents if e['target_id'] < spec.eval_targets]
    if sorted(e['target_id'] for e in ents) != list(range(spec.eval_targets)):
        raise ValueError(f'{p}: evaluation targets 0..{spec.eval_targets - 1} incomplete')
    return ents


def population(spec):
    """Connected stored G0 only (author decision 2026-11-11): seed -> kept target ids (from the bank field)."""
    pop, digests = {}, {}
    for s in spec.seeds:
        ents = bank_entries(spec, s)
        pop[s] = sorted(e['target_id'] for e in ents if e['connected'])
        digests[s] = {e['target_id']: e['entry_digest'] for e in ents}
    return pop, digests


def expected(spec, learner, T, seed):
    """(bundle prefix, kind, method, label, train_T or None, checkpoint or None)."""
    if learner in C.REFERENCES:
        return (C.ref_prefix(spec, learner, seed), EVAL_KIND['horizon'], C.REF_METHOD[learner], C.REF_LABEL[learner],
                None, None)
    pre = C.eval_prefix(spec, learner, T, seed)
    if learner == 'bc' and T == 60:
        kind = EVAL_KIND['horizon']
    else:
        kind = EVAL_KIND[C.FAMILY[learner]]
    return pre, kind, C.METHOD[learner], C.LABEL[learner], spec.T[T], C.checkpoint_for(spec, learner, T, seed)


def check_entry(spec, learner, T, seed, digests):
    from mlj import protocol as P
    from mlj.stage1 import common as S1
    P.set_oracle('dense')                       # ORACLE_ID / validate_bundle need the Stage 1 dense oracle
    problems = []
    pre, kind, method, label, train_T, ckpt = expected(spec, learner, T, seed)
    bp = Path(pre + '_bundle.json')
    rec = {'cell': cell_name(learner, T), 'learner': learner, 'T_nominal': T, 'train_T': train_T, 'seed': seed,
           'prefix': pre, 'bundle': str(bp), 'kind': kind}
    if not bp.exists():
        return rec, [f'{rec["cell"]} seed {seed}: missing {bp}']
    try:
        b = S1.validate_bundle(bp, kind)
    except Exception as e:
        return rec, [f'{rec["cell"]} seed {seed}: invalid bundle ({type(e).__name__}: {e})']
    rec['bundle_sha256'] = P.file_sha256(bp); rec['fingerprint'] = b['fingerprint']
    meta = json.loads((bp.parent / b['manifest']).read_text())['metadata']
    want = {'seed': seed, 'method': method, 'label': label, 'eval_T': spec.eval_T, 'K': 6, 'score': 'W',
            'conn': 'reject', 'rng': 'seeded', 'eps_profile': 'tol', 'train_T': train_T}
    for k, v in want.items():
        if meta.get(k) != v:
            problems.append(f'{rec["cell"]} seed {seed}: metadata {k}={meta.get(k)!r}, expected {v!r}')
    if ckpt is not None:
        if not Path(ckpt).exists():
            problems.append(f'{rec["cell"]} seed {seed}: missing checkpoint {ckpt}')
        else:
            mid = P.file_sha256(ckpt); rec['checkpoint'] = ckpt; rec['model_id'] = mid
            if b.get('model_id') != mid or meta.get('model_id') != mid:
                problems.append(f'{rec["cell"]} seed {seed}: model_id differs from {ckpt}')
            ck = P.torch_load(ckpt)
            tm = ck['train_meta']
            if C.FAMILY[learner] == 'a2':
                tpre = ckpt[:-len('_model.pt')]
                try:
                    tb = S1.validate_bundle(Path(tpre + '_bundle.json'), 'mlj_s1_a2_train')
                    cfg = json.loads((Path(tpre).parent / tb['manifest']).read_text())['config']
                    factor = C.FIXEP_FACTOR if learner == 'dagger_tight_fixep' else 1
                    tw = {'train_T': train_T, 'stop_band': 0.1, 'method': method, 'seed': seed,
                          'quota': spec.quota * factor, 'teacher_budget': spec.teacher_budget * factor,
                          'updates': spec.updates, 'expert_k': 8, 'score': 'wl1', 'batch_size': 32,
                          'deep_depth': 30, 'eligibility_w0_gt': 1.0}      # code review m8
                    for k, v in tw.items():
                        if cfg.get(k) != v:
                            problems.append(f'{rec["cell"]} seed {seed}: training config {k}={cfg.get(k)!r}, expected {v!r}')
                    rec['train_bundle'] = tpre + '_bundle.json'; rec['train_bundle_sha256'] = P.file_sha256(tpre + '_bundle.json')
                except Exception as e:
                    problems.append(f'{rec["cell"]} seed {seed}: invalid A2 training bundle ({type(e).__name__}: {e})')
            else:
                tw = {'train_T': train_T, 'T': train_T, 'episodes': spec.episodes, 'method': method, 'seed': seed}
                for k, v in tw.items():
                    if tm.get(k) != v:
                        problems.append(f'{rec["cell"]} seed {seed}: checkpoint train_meta {k}={tm.get(k)!r}, expected {v!r}')
    tg = pd.read_csv(pre + '_targets.csv')
    if sorted(tg.target_id) != list(range(spec.eval_targets)):
        problems.append(f'{rec["cell"]} seed {seed}: target ids are not 0..{spec.eval_targets - 1}')
    elif any(r.entry_digest != digests[seed][int(r.target_id)] for r in tg.itertuples()):
        problems.append(f'{rec["cell"]} seed {seed}: entry_digest differs from the evaluation bank')
    return rec, problems


def build(spec, fixep=False):
    from mlj import protocol as P
    from mlj.stage1 import common as S1
    P.set_oracle('dense')
    pop, digests = population(spec)
    entries, problems = [], []
    for learner, T in cell_list(fixep):
        for s in spec.seeds:
            rec, pr = check_entry(spec, learner, T, s, digests)
            entries.append(rec); problems += pr
    if problems:
        raise SystemExit('registry FAILED (no file written):\n  ' + '\n  '.join(problems))
    return {'spec': spec.name, 'fixep': fixep, 'TR_DIGEST': tr_digest(), 'CODE_VERSION': P.code_version(),
            'ORACLE_ID': P.oracle_id(), 'stage1_source': S1.source_digest(), 'eval_T': spec.eval_T,
            'prefixes': list(spec.prefixes), 'T': {str(k): v for k, v in spec.T.items()}, 'seeds': list(spec.seeds),
            'cells': [cell_name(L, T) for L, T in cell_list(fixep)],
            'population': {str(s): pop[s] for s in spec.seeds}, 'n_population': sum(len(v) for v in pop.values()),
            'entries': entries}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', default='main'); ap.add_argument('--smoke-dir'); ap.add_argument('--fixep', action='store_true')
    a = ap.parse_args(argv)
    spec = C.get_spec(a.spec, a.smoke_dir)
    reg = build(spec, a.fixep)
    path = Path(C.registry_path(spec, a.fixep)); tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(reg, indent=1)); tmp.replace(path)
    print(f'{path}: {len(reg["entries"])} bundles, {len(reg["cells"])} cells, population {reg["n_population"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
