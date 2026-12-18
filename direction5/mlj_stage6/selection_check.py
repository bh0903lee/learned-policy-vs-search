"""Check the selection of training targets."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from mlj_stage6 import abc_run as AR
from mlj_stage6 import common as C
from mlj_stage6 import overrides as OV

P = C.P


def parse_seeds(s):
    out = []
    for part in s.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def check_seed(seed, bank_dir=P.BANK_DIR, bud_dir=None):
    bud_dir = Path(bud_dir or Path(C.C4.BANK_ROOT) / AR.BB4.BUD_DIR)
    ref, _ = AR.s4_training_set('dagger_tight_D4', 'D', 4.0, seed, Path(bank_dir), bud_dir, AR.D4_BASE)
    ref_ids = [e['target_id'] for e in ref]
    cands = AR.a_training_set(seed, Path(bank_dir), bud_dir, AR.D4_BASE, AR.D4_EXTRA)
    with OV.tol_profile(P.TOL_VEC, 'base'):
        tr0, _, _ = AR.a_select(*cands, AR.D4_BASE, AR.D4_EXTRA)
    eps, _ = AR.sigma_eps()
    with OV.tol_profile(eps, 'sigma'):
        trs, _, rec = AR.a_select(*cands, AR.D4_BASE, AR.D4_EXTRA)
    OV.assert_restored()
    ids0, idss = [e['target_id'] for e in tr0], [e['target_id'] for e in trs]
    ref_a2, ref_x = set(ref_ids[:AR.D4_BASE]), set(ref_ids[AR.D4_BASE:])
    return {'seed': seed, 'tol_selection_equals_stage4': ids0 == ref_ids,
            'overlap_sigma_vs_stage4': len(set(idss) & set(ref_ids)),
            'overlap_a2train': len(set(rec['a2train_ids']) & ref_a2),
            'overlap_s4a2train': len(set(rec['s4a2train_ids']) & ref_x), 'n': len(ref_ids)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='0-19'); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    C.assert_frozen()
    if C.current_mode() is None:
        C.init('dense', 'one')
    rows = [check_seed(s) for s in parse_seeds(a.seeds)]
    ov = [r['overlap_sigma_vs_stage4'] for r in rows]
    doc = {'rows': rows, 'summary': {'n_seeds': len(rows), 'all_tol_equal': all(r['tol_selection_equals_stage4'] for r in rows),
                                     'overlap_min': min(ov), 'overlap_max': max(ov), 'overlap_median': statistics.median(ov),
                                     'overlap_mean': round(statistics.mean(ov), 2)},
           'script': 'mlj_stage6/selection_check.py', 'script_sha256': C.file_digest(__file__),
           'stage6_source': C.source_digest()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc['summary']))
    return doc


if __name__ == '__main__':
    main()
