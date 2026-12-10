"""A2 training bank: dedicated split 'a2train' with a PRE-REGISTERED, outcome-independent eligibility rule (S1-01).

Rule (identical for every A2 arm — current u=1.0, tight u=0.1, auxiliary u=0.3 / no-stop):
  * candidates are drawn in order c = 0, 1, 2, ... from split 'a2train' (its own SeedSequence split key,
    SPLIT_CODE 4, design mixed-v1 — same law as the B1 train split, independent streams);
  * a candidate is ELIGIBLE iff W(G0) > 1.0, i.e. it is outside the LOOSEST stop band used by any arm (the current
    arm's stop). W(G0) is the stored dense-oracle residual of the banked G0 (res0_at_build);
  * drawing stops at the first 12 eligible candidates (or fails loudly at MAX_DRAWS); the number drawn / rejected and
    the rejected ids are recorded in the bank metadata and the A2 manifests.
  Every arm trains on exactly these eligible targets with the same per-target teacher quota; a quota is filled by
  repeated episodes from the same G0 whose candidate-RNG key includes the episode index (same mechanism in all arms).
  NOTE: A2's training distribution (W(G0) > 1) differs from B1's train split (no eligibility filter).

CLI (from direction5):  python -m mlj.stage1.a2bank build --seed S --n 12 --bank-dir results/g0bank_r_mlj
                        python -m mlj.stage1.a2bank feasibility --bank-dir results/g0bank_r_mlj   (read-only)
"""
from __future__ import annotations
import argparse
import fcntl
import json
import time
from pathlib import Path
import numpy as np
from scipy import stats
from mlj import protocol as P

SPLIT = 'a2train'
SPLIT_CODE = 4
ELIGIBILITY_W0_GT = 1.0
N_ELIGIBLE = 12
MAX_DRAWS = 80
RULE = {'split': SPLIT, 'eligible_if': 'W(G0) > 1.0 (loosest arm stop band)', 'w0_gt': ELIGIBILITY_W0_GT,
        'n_eligible': N_ELIGIBLE, 'max_draws': MAX_DRAWS, 'order': 'candidate index 0,1,2,...',
        'w0_source': 'res0_at_build (stored dense-oracle residual of the banked G0)'}


def register():
    """Register the split with the Stage-0 protocol at RUN TIME (protocol.py is not modified)."""
    if P.SPLIT_CODE.get(SPLIT, SPLIT_CODE) != SPLIT_CODE or SPLIT_CODE in {v for k, v in P.SPLIT_CODE.items() if k != SPLIT}:
        raise RuntimeError('split code collision for a2train')
    P.SPLIT_CODE[SPLIT] = SPLIT_CODE
    P.SPLITS.setdefault(SPLIT, dict(target_seed=lambda s: None, warm_seed=lambda s, ti: P.derived_seed(SPLIT, s, ti, 'warm')))


register()


def w0(entry):
    return max(abs(float(x)) for x in entry['res0_at_build'])


def eligible(entry):
    return w0(entry) > ELIGIBILITY_W0_GT


def bank_file(seed, bank_dir):
    return Path(bank_dir) / f'g0bank_r_mlj_seed{seed}_{SPLIT}_{P.ORACLE_MODE}.json'


def _summary(cands, n, w_live=None):
    w_live = w_live if w_live is not None else [w0(e) for e in cands]
    el = [e['target_id'] for e, w in zip(cands, w_live) if w > ELIGIBILITY_W0_GT][:n]
    last = el[-1] if len(el) == n else None
    drawn = [e['target_id'] for e in cands if last is not None and e['target_id'] <= last] if last is not None else \
        [e['target_id'] for e in cands]
    return {'eligible_ids': el, 'n_drawn': len(drawn), 'rejected_ids': [t for t in drawn if t not in el],
            'n_rejected': len(drawn) - len(el)}


def live_w0(entry):
    """W(G0) recomputed with the trusted (installed dense) oracle from the stored G0 — never taken from a stored field."""
    env = P.BankEnv(entry)
    G = P.graph_from_record(entry['graph'])
    with P.ORACLE.phase('a2bank_verify'):
        r = env.residuals(G)
    return float(np.abs(r).max()), [float(x) for x in r]


def a2_digest(seed, cands, w_live, summ):
    """Bank-level provenance (N01): rule, seed, split, the ordered candidate entry digests, the RECOMPUTED eligibility
    residuals and the accepted / rejected ids are bound into one digest, checked on load and before any extension."""
    return P.sha256_json({'rule': RULE, 'seed': seed, 'split': SPLIT, 'order': [e['entry_digest'] for e in cands],
                          'w0_live': [round(w, 9) for w in w_live], 'eligible_ids': summ['eligible_ids'],
                          'rejected_ids': summ['rejected_ids'], 'n_drawn': summ['n_drawn']})


def verify_existing(seed, bank, n):
    """Validate an existing bank BEFORE any read-use or write (N01). Raises on: wrong rule (incl. w0_gt) / seed /
    split, non-contiguous order, invalid entries, stored res0_at_build that the trusted oracle does not reproduce,
    or a bank-level digest mismatch. Returns the live W values."""
    cands = bank.get('candidates', []); meta = bank.get('meta', {})
    if not cands:
        if meta:
            raise ValueError('a2train bank has metadata but no candidates')
        return []
    if meta.get('rule') != RULE or meta.get('seed') != seed or meta.get('split') != SPLIT:
        raise ValueError(f'a2train bank metadata (rule/seed/split) differs from this rule: {meta.get("rule")}')
    if [e.get('target_id') for e in cands] != list(range(len(cands))):
        raise ValueError('a2train candidates must be the contiguous draw sequence 0..k-1')
    w_live = []
    for e in cands:
        P.validate_entry(e, 'a2bank', bank_file_entry=True)
        if e['split'] != SPLIT or e['seed'] != seed:
            raise ValueError('a2train candidate split/seed mismatch')
        w, r = live_w0(e)
        if not np.allclose(r, [float(x) for x in e['res0_at_build']], rtol=0, atol=1e-6):
            raise ValueError(f'a2train candidate {e["target_id"]}: stored res0_at_build is not reproduced by the oracle')
        w_live.append(w)
    summ = _summary(cands, n, w_live)
    stored = meta.get('a2_digest')
    if stored != a2_digest(seed, cands, w_live, _summary(cands, meta.get('n_target', n), w_live)):
        raise ValueError('a2train bank-level digest mismatch (order / eligibility / ids changed)')
    return w_live


def build(seed, bank_dir, n=N_ELIGIBLE, max_draws=MAX_DRAWS):
    """Draw candidates in order until n eligible (resumable, file-locked; existing candidates never rebuilt; an
    existing bank is fully verified BEFORE anything is appended or rewritten)."""
    p = bank_file(seed, bank_dir); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_suffix('.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        bank = json.loads(p.read_text()) if p.exists() else {'meta': {}, 'candidates': []}
        cands = bank['candidates']
        w_live = verify_existing(seed, bank, n)                 # refuses a tampered / foreign-rule bank, no write
        while sum(w > ELIGIBILITY_W0_GT for w in w_live) < n:
            c = len(cands)
            if c >= max_draws:
                raise RuntimeError(f'a2train seed {seed}: fewer than {n} eligible in {max_draws} draws')
            e = P.build_entry(seed, SPLIT, c)
            P.validate_entry(e, 'a2bank', bank_file_entry=True)
            w, r = live_w0(e)
            if not np.allclose(r, [float(x) for x in e['res0_at_build']], rtol=0, atol=1e-6):
                raise ValueError('freshly built candidate: res0_at_build not reproduced by the oracle')
            cands.append(e); w_live.append(w)
            summ = _summary(cands, n, w_live)
            bank['meta'] = {'seed': seed, 'split': SPLIT, 'rule': RULE, 'oracle': P.ORACLE_MODE, 'oracle_id': P.oracle_id(),
                            'rng_design': P.BANK_RNG_DESIGN, 'CODE_VERSION': P.code_version(), 'n_target': n,
                            'w0_live': w_live, 'updated': time.strftime('%Y-%m-%d %H:%M:%S'), **summ,
                            'a2_digest': a2_digest(seed, cands, w_live, summ)}
            P.atomic_write_text(p, json.dumps(bank))
        return load(seed, n, bank_dir)


def load(seed, n, bank_dir):
    """Validated eligible entries (first n eligible in draw order, eligibility from the RECOMPUTED W) + record."""
    bank = json.loads(bank_file(seed, bank_dir).read_text())
    w_live = verify_existing(seed, bank, n)
    cands = bank['candidates']
    summ = _summary(cands, n, w_live)
    if len(summ['eligible_ids']) != n:
        raise ValueError(f'a2train seed {seed}: only {len(summ["eligible_ids"])} eligible of {n} required')
    by = {e['target_id']: e for e in cands}
    return [by[t] for t in summ['eligible_ids']], {**summ, 'rule': RULE, 'a2_digest': bank['meta']['a2_digest']}


def feasibility(bank_dir, seeds=range(20), n=N_ELIGIBLE, max_draws=MAX_DRAWS):
    """READ-ONLY evidence from the existing train/eval banks (same sampler law): per-seed eligible fraction under the
    rule and the probability of collecting n eligible within max_draws at the pooled Clopper-Pearson LOWER bound."""
    P.set_oracle('dense')
    per, k, m = [], 0, 0
    for s in seeds:
        for split in ('train', 'eval'):
            p = Path(bank_dir) / f'g0bank_r_mlj_seed{s}_{split}_dense.json'
            if not p.exists():
                continue
            ents = json.loads(p.read_text())['entries']
            for e in ents:
                P.validate_entry(e, 'feasibility', bank_file_entry=True)
            el = sum(eligible(e) for e in ents)
            per.append({'seed': s, 'split': split, 'n': len(ents), 'eligible': el}); k += el; m += len(ents)
    if not m:
        return {'available': False}
    p_low = float(stats.beta.ppf(0.025, k, m - k + 1)) if k else 0.0
    p_fail = float(stats.binom.cdf(n - 1, max_draws, p_low))
    return {'available': True, 'n_entries': m, 'n_eligible': k, 'p_hat': k / m, 'p_low95': p_low,
            'expected_draws_per_seed': n / (k / m), 'max_draws': max_draws,
            'p_fail_within_max_draws_at_p_low': p_fail, 'min_eligible_per_seed_file': min(r['eligible'] for r in per),
            'per_file': per}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['build', 'feasibility'])
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=N_ELIGIBLE)
    ap.add_argument('--bank-dir', required=True); ap.add_argument('--tag', default='r_mlj_s1_a2bank')
    a = ap.parse_args(); P.set_oracle('dense')
    if a.action == 'feasibility':
        print(json.dumps(feasibility(a.bank_dir), indent=1)); return
    if not a.tag.startswith('r_mlj_s1_'): raise ValueError('Stage 1 tag required')
    ents, rec = build(a.seed, a.bank_dir, a.n)
    print(f'a2train seed {a.seed}: {len(ents)} eligible, drawn {rec["n_drawn"]}, rejected {rec["n_rejected"]}')


if __name__ == '__main__':
    main()
