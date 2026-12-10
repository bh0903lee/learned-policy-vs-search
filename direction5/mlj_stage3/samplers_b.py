"""A6-b: MH / SA samplers under Protocol B at TWO budgets, 20 seeds, the 380-target population (plan §3.4, review M4).

Definitions (exp_d5_10): energy E = W = max_k |r_k|; MH at fixed temperature tau = 0.1; SA with geometric cooling
0.3 -> 0.01 over the call budget (temperature index = post-G0 oracle call / (budget - 1)). Proposal: the symmetric
uniform oriented edge pair of mlj.stage1.witness.proposal with conn=reject (an invalid or disconnecting proposal is a
self-loop WITHOUT an oracle call). Downhill / neutral moves are always accepted. Chain stream:
numpy default_rng(P._ss_int(seed, target_id, sampler_code, budget_code, 947)).
Budgets:
  calls : 421 oracle calls incl. G0 (= W-greedy K6's 1 + 60*7); accepted swaps unlimited;
  edits : at most 60 ACCEPTED swaps (= W-greedy's T), and at most 421 calls.
Both stop early once W <= 0.1 (every band hit) or after 100 x budget proposals. Hits are marked with the protocol
band test right after each oracle call on the CURRENT state (an improving proposal is always accepted, so a first
hit is an accepted state). Reported per target: accepted swaps, oracle calls, first-hit step (= accepted swaps at the
first hit) and first-hit calls per band. One bundle per (sampler, budget) arm.

CLI: python -m mlj_stage3.samplers_b --seed 0 --out-prefix results/mlj_s3_r_mlj_s3_a6samp_seed0
     (writes <out-prefix>_{mh,sa}_{calls,edits}_bundle.json)
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd

from mlj.stage1.witness import proposal
from mlj_stage2 import splits as SP2
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG
from mlj_stage3 import registry as REG

P = C.P
TB = P.TB
ORACLE_MODE = 'dense'
SALT = REG.SALTS['mh_sa']
MH_TAU, SA_T0, SA_T1 = 0.1, 0.3, 0.01
CALL_BUDGET = 421
EDIT_BUDGET = 60
ARMS = (('mh', 'calls'), ('mh', 'edits'), ('sa', 'calls'), ('sa', 'edits'))
CODE = {'mh': 1, 'sa': 2, 'calls': 1, 'edits': 2}


def run_chain(entry, seed, sampler, budget, calls_budget=CALL_BUDGET, edit_budget=EDIT_BUDGET):
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    rng = np.random.default_rng(P._ss_int(seed, entry['target_id'], CODE[sampler], CODE[budget], SALT))
    env = P.BankEnv(entry); G, r = env.reset(entry['warm_seed']); G = G.copy()
    W = float(np.abs(r).max()); calls = 1; acc = 0; props = 0; uphill = up_acc = 0
    hit = {b: -1 for b in P.BANDS}; hcall = {b: -1 for b in P.BANDS}; traj = []

    def mark(rr):
        for b in P.BANDS:
            if hit[b] < 0 and TB.sat_band(rr, P.get_band(b)):
                hit[b] = acc; hcall[b] = P.ORACLE.total - o0

    mark(r)
    traj.append({'target_id': entry['target_id'], 'call': calls, 'accepted_total': acc, 'accepted': 1, 'W': W,
                 'W_proposed': W, 'temp': float('nan')})
    max_props = 100 * calls_budget
    while calls < calls_budget and props < max_props and W > min(float(b[1:]) for b in P.BANDS):
        if budget == 'edits' and acc >= edit_budget:
            break
        props += 1
        pr = proposal(G, rng)
        if pr is None:
            continue
        sw, H = pr
        rr = P._try_res(env, H); calls += 1
        if rr is None:
            continue
        W2 = float(np.abs(rr).max()); dW = W2 - W
        temp = MH_TAU if sampler == 'mh' else SA_T0 * (SA_T1 / SA_T0) ** ((calls - 2) / max(calls_budget - 2, 1))
        if dW <= 0:
            ok = True
        else:
            uphill += 1
            ok = math.log(max(float(rng.random()), np.finfo(float).tiny)) < -dW / temp
            up_acc += int(ok)
        if ok:
            G, r, W = H, rr, W2; acc += 1
            mark(r)
        traj.append({'target_id': entry['target_id'], 'call': calls, 'accepted_total': acc, 'accepted': int(ok),
                     'W': W, 'W_proposed': W2, 'temp': temp})
    s = {'target_id': entry['target_id'], 'warm_seed': entry['warm_seed'], 'g0_sha1': entry['g0_sha1'],
         'entry_digest': entry['entry_digest'], 'sampler': sampler, 'budget': budget, 'oracle_total': P.ORACLE.total - o0,
         'calls': calls, 'proposals': props, 'accepted': acc, 'uphill': uphill, 'uphill_accepted': up_acc,
         'steps': acc, 'W_min': float(min(t['W'] for t in traj)), 'W_end': W, 'oracle_errors': env.oracle_errors,
         'wall_s': round(time.time() - w0, 3), 'cpu_s': round(time.process_time() - c0, 3)}
    if s['oracle_total'] != calls:
        raise AssertionError('sampler oracle accounting mismatch')
    for b in P.BANDS:
        s[f'hit_{b}'] = hit[b]
    for b in P.BANDS:
        s[f'hit_oracle_{b}'] = hcall[b]
    return traj, s


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--call-budget', type=int, default=CALL_BUDGET); ap.add_argument('--edit-budget', type=int, default=EDIT_BUDGET)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--s3-bank-root', default=C.BANK_ROOT)
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)
    P.setup_logging()
    a = build_parser().parse_args(argv)
    C.guard_smoke(a.seed, a.eval_targets, a.edit_budget if a.smoke else 0, a.smoke, a.out_prefix)
    if not a.smoke and (a.call_budget, a.edit_budget) != (CALL_BUDGET, EDIT_BUDGET):
        raise ValueError('budgets are fixed by the plan (421 calls / 60 accepted swaps)')
    if a.smoke:
        ev, erec = RG.load_bank('a6', 'a6val', a.seed, a.s3_bank_root); ev = ev[:a.eval_targets]
    else:
        if a.seed not in REG.A6_TEST_SEEDS:
            raise ValueError('A6-b runs on the test seeds 0-19')
        ev, erec = SP2.load_eligible(a.seed, 'eval', a.eval_targets, a.bank_dir)
    for sampler, budget in ARMS:
        prefix = f'{a.out_prefix}_{sampler}_{budget}'
        config = {'seed': a.seed, 'sampler': sampler, 'budget': budget, 'call_budget': a.call_budget,
                  'edit_budget': a.edit_budget if budget == 'edits' else None, 'mh_tau': MH_TAU, 'sa_t0': SA_T0,
                  'sa_t1': SA_T1, 'salt': SALT, 'proposal': 'mlj.stage1.witness.proposal (conn=reject)',
                  'eval_bank': P.bank_digests(ev), 'eval_record': erec}
        if C.preflight(prefix, 'mlj_s3_sampler', config):
            continue
        meta = dict(seed=a.seed, method=f'{sampler}_{budget}', label=f'{sampler}-{budget}', eval_T=a.call_budget,
                    K='', score='W', conn='reject', rng='seeded', eps_profile='tol', eval_split=erec.get('split', 'eval'),
                    sampler=sampler, budget=budget)
        tm = P.Timer(); traj, summ = [], []
        with P.ORACLE.phase('eval'):
            for e in ev:
                P.validate_entry(e)
                tr, s = run_chain(e, a.seed, sampler, budget, a.call_budget, a.edit_budget)
                traj += [{**meta, **x} for x in tr]; summ.append({**meta, **s, 'g0_connected': int(e['connected'])})
        tables = {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
                  'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])}
        C.write_artifacts(prefix, 'mlj_s3_sampler', config, tables, metadata={**meta, 'eval_record': erec})


if __name__ == '__main__':
    main()
