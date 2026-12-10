"""A6-b: DMGG-factorized transplant under Protocol B, 20 seeds, the 380-target test population (plan §3.4).

Training: ``exp_d5_45_dmgg.train_dmgg`` and its policy are imported UNMODIFIED; G0s from the unfiltered B1 train bank
(P.bank_patched_swapenv), train band u0.3, T = 60, 300 episodes (the u12 recipe), trainer seed s' = 10 s (reset seeds
1000 + 100 s' + ti, registry check 5), process seeded with P.seed_everything(s') first.
Evaluation: mlj_stage3.rollout_s3.dmgg_rollout — DMGG's own factorized action space over the SEEDED plain pool
(k_pe = 0, frac_bridge = 0, keyed by the protocol seed), greedy decoding (u12 path); a disconnecting choice is redrawn
from the policy distribution over the remaining pool (stream salt 949, <= 32 redraws), then a no-op. The protocol
candidate law cannot be matched (footnote); redraws / no-ops are reported (table 'adapter').
Oracle: standard dense (A6).

CLI: python -m mlj_stage3.dmgg_b --seed 0 --out-prefix results/mlj_s3_r_mlj_s3_a6dmgg_seed0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlj_stage2 import splits as SP2
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG
from mlj_stage3 import registry as REG
from mlj_stage3 import rollout_s3 as RS

P = C.P
ORACLE_MODE = 'dense'
SALT = REG.SALTS['dmgg_redraw']


def m45():
    import exp_d5_45_dmgg as M45                 # legacy module, imported unmodified
    return M45


def train(entries, episodes, T, seed):
    M45 = m45()
    s2 = REG.TRAINER_SEED_FACTOR * int(seed)
    with P.bank_patched_swapenv(entries), P.ORACLE.phase('train'), RG.cell_context(200, 6):
        P.seed_everything(s2)
        pol = M45.train_dmgg([e['target'] for e in entries], 'u0.3', episodes, s2, T=T)
    pol.eval()
    return pol


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--episodes', type=int, default=300); ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--eval-T', type=int, default=60)
    ap.add_argument('--train-targets', type=int, default=12); ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--s3-bank-root', default=C.BANK_ROOT)
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)
    P.setup_logging()
    a = build_parser().parse_args(argv)
    C.guard_smoke(a.seed, max(a.eval_targets, a.train_targets), max(a.eval_T, a.train_T), a.smoke, a.out_prefix)
    if a.smoke:
        tr, _ = RG.load_bank('a6', 'a6train', a.seed, a.s3_bank_root); tr = tr[:a.train_targets]
        ev, erec = RG.load_bank('a6', 'a6val', a.seed, a.s3_bank_root); ev = ev[:a.eval_targets]
    else:
        if a.seed not in REG.A6_TEST_SEEDS:
            raise ValueError('A6-b runs on the test seeds 0-19')
        tr = P.load_bank(a.seed, 'train', a.train_targets, a.bank_dir, build_if_missing=False)
        ev, erec = SP2.load_eligible(a.seed, 'eval', a.eval_targets, a.bank_dir)
    M45 = m45()
    config = {'seed': a.seed, 'method': 'dmgg', 'episodes': a.episodes, 'train_T': a.train_T, 'eval_T': a.eval_T,
              'trainer_seed': REG.TRAINER_SEED_FACTOR * a.seed, 'salt': SALT, 'max_redraw': RS.MAX_REDRAW,
              'train_bank': P.bank_digests(tr), 'eval_bank': P.bank_digests(ev), 'eval_record': erec}
    if C.preflight(a.out_prefix, 'mlj_s3_dmgg', config):
        return
    tm = P.Timer(); ph0 = P.ORACLE.by_phase.get('train', 0)
    pol = train(tr, a.episodes, a.train_T, a.seed)
    tcost = {**tm.read(), 'oracle_calls': P.ORACLE.by_phase.get('train', 0) - ph0}
    ck = a.out_prefix + '_model.pt'
    tmeta = {'method': 'dmgg', 'seed': a.seed, 'episodes': a.episodes, 'train_T': a.train_T, 'train_band': 'u0.3',
             'trainer_seed': REG.TRAINER_SEED_FACTOR * a.seed}
    C.save_checkpoint(ck, state_dict=pol.state_dict(), method='dmgg', cfg={'hid': pol.hid}, train_meta=tmeta,
                      train_bank=P.bank_digests(tr), train_cost=tcost)
    blob = C.load_checkpoint_blob(ck, 'dmgg', a.seed)
    meta = dict(seed=a.seed, method='dmgg', label='dmgg-factorized', eval_T=a.eval_T, K='', score='', conn='reject',
                rng='seeded', eps_profile='tol', eval_split=erec.get('split', 'eval'),
                train_fingerprint=blob['train_fingerprint'], model_id=P.file_sha256(ck))
    traj, summ, adapter = [], [], []
    tm = P.Timer()
    with P.ORACLE.phase('eval'):
        for e in ev:
            P.validate_entry(e)
            rows, s, ad = RS.dmgg_rollout(e, a.eval_T, a.seed, pol, M45, salt=SALT)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s, 'g0_connected': int(e['connected'])})
            adapter += [{**meta, **x} for x in ad]
    ecost = tm.read()
    tables = {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
              'traj': pd.DataFrame(traj), 'adapter': pd.DataFrame(adapter),
              'timing': pd.DataFrame([C.timing_row(meta, 'eval', ecost), C.timing_row(meta, 'train_original', tcost)])}
    C.write_artifacts(a.out_prefix, 'mlj_s3_dmgg', config, tables, checkpoints=[ck],
                      metadata={**meta, 'eval_record': erec,
                                'footnote': 'DMGG factorized action space: protocol candidate law not matched'})


if __name__ == '__main__':
    main()
