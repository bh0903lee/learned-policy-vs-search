"""Fixed stratified witness sample, pilot subset and seed-collision checks (review M4; plan "개정 1113" §C).

Denominators are the ORIGINAL ones (exp_d5_51 raw, sharper certificate): unreached at u = w_best_ladder > u
(u = 1.0, 0.4; W_STOP 0.4 so u < 0.4 is undefined). Deterministic labels (bounds.py, all 747): I_cert (sharper
certificate) and I_deg (B2; B1 never fires). The witness only adds F, so it is run on:
  mix       60 drawn from FRAME = unreached at u=0.4 and not (I_cert or I_deg) at u=1.0, stratified by tertiles of
            the ladder's best W (rank-based, equal-size), 20 per tertile (allocation ~ proportional => near self-weighting)
  uniform   40 from the same FRAME rule, tertiles 14 / 13 / 13 (low -> high W)
  real      all 17 pool real-network targets (census)
  WS        all WS targets unreached at u=0.4 (census; 11)
  certfire  5 of the 30 certificate-firing controls, uniformly (negative control: a witness at a band where the
            certificate or B2 fires is an integrity failure)
Draws use numpy default_rng(P._ss_int(PF_SEED, SAMPLE_SALT, stratum code)). Pilot (12): WS 2, mix 4 (2 lowest,
2 highest tertile), uniform 4 (2 lowest, 2 highest), real 2, drawn from the sample with salt PILOT_SALT.

Seed checks: PF chain seeds P._ss_int(PF_SEED, idx, r, 933) for all 747 x 3 must be pairwise distinct and distinct
from every chain seed of the existing witness runs (Stage 1 v1 salts 913/914 and v2 salt 933 with seeds 0-19 x
targets 0-19; Stage 3 A7 witness seeds 50000-50009 x targets 0-49), and PF_SEED must lie outside the known seed ranges.

CLI (from direction5): python -m mlj_poolfeas.registry   # -> journal_MLJ/poolfeas_local_1113/pf_sample.json
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from mlj_poolfeas import common as C

P = C.P
SAMPLE_SALT = 971
PILOT_SALT = 972
STRATUM_CODE = {'WS': 1, 'mix': 2, 'uniform': 3, 'real': 4, 'certfire': 5}
ALLOC = {'mix': (20, 20, 20), 'uniform': (14, 13, 13)}
N_CERTFIRE = 5
KNOWN_SEED_RANGES = [(0, 19), (9000, 9999), (19000, 19009), (20000, 20079), (30000, 30002), (40000, 40004),
                     (50000, 50019)]       # Stage 0-3 protocol / dev / tuning seeds and the T-retrain plan's range


def frame_and_labels(bounds):
    """bounds: DataFrame from bounds.pool_table() (all 747). Adds I flags and the frame column."""
    b = bounds.copy()
    for u in (1.0, 0.4, 0.1):
        s = f'u{u}'
        b[f'Icert_{s}'] = b[f'cert_strong_{s}'].astype(int)
        b[f'Ideg_{s}'] = ((b[f'b2_{s}'] == 1) | (b[f'b1_{s}'] == 1)).astype(int)
    b['frame'] = ((b['unreached_u0.4'] == 1) & (b['Icert_u1.0'] == 0) & (b['Ideg_u1.0'] == 0)).astype(int)
    return b


def tertiles(df):
    r = df.w_best_ladder.rank(method='first')
    return pd.qcut(r, 3, labels=[0, 1, 2]).astype(int)


def draw(bounds):
    b = frame_and_labels(bounds)
    rows, sample = [], []
    for st in ('mix', 'uniform'):
        f = b[(b.stratum == st) & (b.frame == 1)].copy()
        f['tertile'] = tertiles(f)
        rng = np.random.default_rng(P._ss_int(C.PF_SEED, SAMPLE_SALT, STRATUM_CODE[st]))
        for h, n_h in enumerate(ALLOC[st]):
            ids = sorted(f[f.tertile == h].idx.tolist())
            pick = sorted(int(ids[j]) for j in rng.choice(len(ids), n_h, replace=False))
            for i in ids:
                rows.append({'idx': i, 'stratum': st, 'tertile': h, 'N_h': len(ids), 'n_h': n_h,
                             'inclusion_probability': n_h / len(ids), 'selected': int(i in pick),
                             'w_best_ladder': float(b.loc[b.idx == i, 'w_best_ladder'].iloc[0])})
            sample += pick
    for st, sel in (('real', b.stratum == 'real'), ('WS', (b.stratum == 'WS') & (b['unreached_u0.4'] == 1))):
        ids = sorted(b[sel].idx.tolist())
        rows += [{'idx': i, 'stratum': st, 'tertile': -1, 'N_h': len(ids), 'n_h': len(ids), 'inclusion_probability': 1.0,
                  'selected': 1, 'w_best_ladder': float(b.loc[b.idx == i, 'w_best_ladder'].iloc[0])} for i in ids]
        sample += ids
    ids = sorted(b[b.stratum == 'certfire'].idx.tolist())
    rng = np.random.default_rng(P._ss_int(C.PF_SEED, SAMPLE_SALT, STRATUM_CODE['certfire']))
    pick = sorted(int(ids[j]) for j in rng.choice(len(ids), N_CERTFIRE, replace=False))
    rows += [{'idx': i, 'stratum': 'certfire', 'tertile': -1, 'N_h': len(ids), 'n_h': N_CERTFIRE,
              'inclusion_probability': N_CERTFIRE / len(ids), 'selected': int(i in pick),
              'w_best_ladder': float(b.loc[b.idx == i, 'w_best_ladder'].iloc[0])} for i in ids]
    sample += pick
    sample = sorted(set(sample))
    # pilot
    reg = pd.DataFrame(rows)
    rng = np.random.default_rng(P._ss_int(C.PF_SEED, PILOT_SALT))
    pilot = []
    def pk(sel, n):
        ids = sorted(reg[sel & (reg.selected == 1)].idx.tolist())
        return sorted(int(ids[j]) for j in rng.choice(len(ids), n, replace=False))
    pilot += pk(reg.stratum == 'WS', 2)
    for st in ('mix', 'uniform'):
        pilot += pk((reg.stratum == st) & (reg.tertile == 0), 2) + pk((reg.stratum == st) & (reg.tertile == 2), 2)
    pilot += pk(reg.stratum == 'real', 2)
    return reg, sample, sorted(pilot), b


def chain_seed(idx, r):
    return P._ss_int(C.PF_SEED, idx, r, 933)


def seed_checks():
    pf = {chain_seed(i, r): (i, r) for i in range(747) for r in C.CHAINS}
    out = {'pf_chain_seeds': 747 * len(C.CHAINS), 'pf_distinct': len(pf)}
    existing = set()
    for s in range(20):
        for t in range(20):
            for r in range(3):
                existing.add(P._ss_int(s, t, r, 913)); existing.add(P._ss_int(s, t, r, 914))
                existing.add(P._ss_int(s, t, r, 933))
    for s in range(50000, 50020):
        for t in range(50):
            for r in range(3):
                existing.add(P._ss_int(s, t, r, 933))
    out['existing_chain_seeds'] = len(existing)
    out['collisions_with_existing'] = sorted(pf[x] for x in set(pf) & existing)
    out['pf_seed_in_known_range'] = any(lo <= C.PF_SEED <= hi for lo, hi in KNOWN_SEED_RANGES)
    out['seed_name_on_disk'] = sorted(p.name for p in C.RES.glob(f'*seed{C.PF_SEED}*'))[:5]
    out['passed'] = (out['pf_distinct'] == out['pf_chain_seeds'] and not out['collisions_with_existing']
                     and not out['pf_seed_in_known_range'] and not out['seed_name_on_disk'])
    return out


def build(out=C.SAMPLE_JSON):
    bounds = pd.read_csv(C.BOUNDS_CSV)
    reg, sample, pilot, b = draw(bounds)
    sc = seed_checks()
    if not sc['passed']:
        raise RuntimeError(f'seed checks failed: {sc}')
    doc = {'what': 'PF witness sample (fixed before any witness run)', 'pf_seed': C.PF_SEED,
           'sample_salt': SAMPLE_SALT, 'pilot_salt': PILOT_SALT, 'alloc': ALLOC, 'n_certfire': N_CERTFIRE,
           'frame_rule': 'unreached at u=0.4 (raw w_best > 0.4) and not (I_cert or I_deg) at u=1.0',
           'bounds_csv_sha256': C.sha256_file(C.BOUNDS_CSV), 'inputs': C.input_digests(),
           'sample': sample, 'pilot': pilot, 'n_sample': len(sample),
           'by_stratum': reg[reg.selected == 1].groupby('stratum').size().to_dict(),
           'seed_checks': sc, 'registry': reg.to_dict(orient='records')}
    P.atomic_write_text(out, json.dumps(C.jsonable(doc), indent=1))
    return doc


def load(path=C.SAMPLE_JSON):
    doc = json.loads(path.read_text())
    if doc['bounds_csv_sha256'] != C.sha256_file(C.BOUNDS_CSV):
        raise ValueError('sample was drawn from another bounds table')
    if doc['inputs'] != C.input_digests():
        raise ValueError('sample was drawn from other pool inputs')
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    doc = build()
    print(f"sample {doc['n_sample']} {doc['by_stratum']}; pilot {doc['pilot']}; seeds {doc['seed_checks']}")


if __name__ == '__main__':
    sys.exit(main())
