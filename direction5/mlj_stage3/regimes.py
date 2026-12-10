"""A7 cells, the cell context, per-cell G0 banks with Stage 3 sidecars and the eligibility / exhaustion rules
(plan §4.2, §4.3; A6 tuning banks use the same builder with the (200, 6) cell 'a6' under the dense oracle).

CELL CONTEXT. ``cell_context(N, k)`` saves base.N_NODES / base.AVG_DEG, sets the cell values (every downstream
base.make_spec call — warm start, legacy trainers — reads them at call time) and restores them on exit, also on an
exception.
BUILDER. ``P.build_entry`` takes neither <k> nor N, so ``build_entry_cell`` re-implements it: the target is drawn by
``sample_target_cell`` (bit-identical to ``P.sample_target_ss(split, seed, ti, kbar=k, N=N)``, also returning the WS
graph's degree statistics), the UNMODIFIED legacy warm start runs through ``P._RecordingEnv`` inside the cell context,
and the entry is made by ``P.make_entry`` (format, digest, validate_entry and res0_at_build are the protocol's).
Under the A7 oracle the warm start's direct ``nx.average_shortest_path_length`` calls use the bit-identical CSR
version (fastell.patched_nx_apl) during the build.
BANKS. One file per (cell, split, seed): ``<bank_root>/g0bank_r_mlj_s3_<cell>/g0bank_r_mlj_seed<S>_<split>_dense.json`` (protocol file
format, entries keyed by slot; collision slots of the registry are never built) plus the Stage 3 sidecar
``..._dense_s3.json`` with: cell (N, <k>), S3 oracle id, rule, per-slot record (built / skipped_collision, connected,
W0, n, 2m/n, WS p and degree statistics), eligible / rejected ids, exhaustion flag and a digest binding all of it to
the ordered entry digests. Loading validates every entry (P.validate_entry), the sidecar digest, the cell, the S3
oracle id, n_nodes == N and |2m/n - <k>| <= KBAR_TOL; a bank of another cell is refused.
RULES (fixed, outcome-independent):
  * a6val, a7eval, a7train: draw slots 0,1,2,... until n connected stored G0 (max 2n+10 draws);
  * a6train: the first 12 slots, no filter (B1 train law);
  * a7a2train: draw until 12 with W(G0) = max|res0_at_build| > 1.0 (Stage 1 a2bank rule; no connectivity filter;
    max 80 draws);
  * a slot listed as ineligible by the registry (uint32 collision) is skipped but counts as a draw;
  * EXHAUSTION: fewer than n eligible after the maximum number of draws -> proceed with the eligible found and record
    it ('exhausted'); 0 eligible -> the (cell, seed) is excluded from that arm's analysis (recorded).

CLI (from direction5):
  python -m mlj_stage3.regimes build-bank --cell N800_k6 --split a7eval --seed 50000 \
      --seed-registry results/mlj_s3_r_mlj_s3_seedreg_bundle.json
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np

from mlj_stage3 import common as C
from mlj_stage3 import fastell as F
from mlj_stage3 import registry as REG

P = C.P
base = P.base
e37 = P.e37

CELLS = {f'N{N}_k{k}': (N, k) for N in (100, 200, 400, 800) for k in (4, 6, 8, 10)}
E1_CELLS = {f'N2000_k{k}': (2000, k) for k in (4, 6, 8, 10)}
ALL_CELLS = {**CELLS, **E1_CELLS, 'a6': (200, 6)}
TIGHT_CELLS = tuple(c for c in CELLS if CELLS[c][0] in (200, 800))
KBAR_TOL = 0.5
A2_W0_GT = 1.0
RULES = {
    'a6val': {'n': 20, 'max_draws': 50, 'eligible_if': 'connected stored G0', 'filter': 'connected'},
    'a6train': {'n': 12, 'max_draws': 12, 'eligible_if': 'any (no filter; B1 train law)', 'filter': 'none'},
    'a7eval': {'n': 20, 'max_draws': 50, 'eligible_if': 'connected stored G0', 'filter': 'connected'},
    'a7train': {'n': 12, 'max_draws': 34, 'eligible_if': 'connected stored G0', 'filter': 'connected'},
    'a7a2train': {'n': 12, 'max_draws': 80, 'eligible_if': 'W(G0)=max|res0_at_build| > 1.0 (Stage 1 a2bank)',
                  'filter': 'w0'},
}


def t_scaled(N, k, T=60, ref_m=600):
    """T_N = round(60 m / 600), m = N<k>/2 (reference cell (200, 6))."""
    return int(round(T * (N * k / 2) / ref_m))


@contextlib.contextmanager
def cell_context(N, k):
    oldN, oldk = base.N_NODES, base.AVG_DEG
    base.N_NODES = int(N); base.AVG_DEG = float(k)
    try:
        yield
    finally:
        base.N_NODES = oldN; base.AVG_DEG = oldk


def cell_of(name):
    if name not in ALL_CELLS:
        raise ValueError(f'unknown cell {name}')
    return ALL_CELLS[name]


def cell_dir(bank_root, cell):
    """FLAT per-cell bank directory <bank_root>/g0bank_r_mlj_s3_<cell>/ (review M4): every path component contains
    '_r_', so remote_sync.sh pull (--include='*_r_*' ... --exclude='*') fetches the banks and their sidecars."""
    return Path(bank_root) / f'g0bank_r_mlj_s3_{cell}'


def mode_for_cell(cell):
    return 'dense' if cell == 'a6' else 'dense-csrell'


def deg_stats(G):
    d = np.array([x for _, x in G.degree()], float)
    w = d / d.sum() if d.sum() else d
    me = float((w * d).sum()) if d.sum() else 0.0
    return {'n': int(G.number_of_nodes()), 'm': int(G.number_of_edges()), 'kbar': float(d.mean()) if len(d) else 0.0,
            'deg_var': float(d.var()) if len(d) else 0.0, 'deg_max': int(d.max()) if len(d) else 0,
            'sigma_e2': float((w * (d - me) ** 2).sum()) if d.sum() else 0.0}


def sample_target_cell(split, seed, ti, N, k):
    """== P.sample_target_ss(split, seed, ti, kbar=k, N=N) (same draws, same order); also returns WS degree stats."""
    rng = np.random.default_rng(P.derived_seed(split, seed, ti, 'target'))
    p = float(rng.uniform(0.02, 0.5))
    G = nx.watts_strogatz_graph(N, k, p, seed=int(rng.integers(1_000_000_000)))
    if not nx.is_connected(G):
        G = nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())
    return e37.target_from(G), {'ws_p': p}, {f'ws_{a}': b for a, b in deg_stats(G).items()}


def build_entry_cell(seed, split, ti, N, k):
    """P.build_entry for cell (N, k): target from sample_target_cell, unmodified legacy warm start in the cell context."""
    with cell_context(N, k), (F.patched_nx_apl() if C.current_mode() == 'dense-csrell' else contextlib.nullcontext()):
        t0, c0 = time.time(), time.process_time()
        target, tinfo, wsd = sample_target_cell(split, seed, ti, N, k)
        tc = {'sample_wall_s': round(time.time() - t0, 4), 'sample_cpu_s': round(time.process_time() - c0, 4),
              'sample_oracle_calls': 1, **tinfo}
        warm = P.derived_seed(split, seed, ti, 'warm')
        env = P._RecordingEnv(base.make_spec(target), forward_sweep=True)
        if (env.spec.n_nodes, float(env.spec.avg_degree)) != (int(N), float(k)):
            raise RuntimeError('cell context did not reach base.make_spec')
        t0, c0 = time.time(), time.process_time()
        env._start(warm)
        cap = env.captured[warm]
        e = P.make_entry(seed, split, ti, target, warm, cap['graph'], cap['py_rng'], cap['np_rng'], None, None, tc,
                         rng_design=P.BANK_RNG_DESIGN, target_seed_derived=P.derived_seed(split, seed, ti, 'target'))
        e['build_wall_s'] = round(time.time() - t0, 3); e['build_cpu_s'] = round(time.process_time() - c0, 3)
    return e, wsd


def w0(entry):
    return max(abs(float(x)) for x in entry['res0_at_build'])


def eligible(split, entry):
    f = RULES[split]['filter']
    if f == 'connected':
        return C.g0_connected(entry)
    if f == 'w0':
        return w0(entry) > A2_W0_GT
    return True


def _sidecar_path(bank_file):
    return Path(str(bank_file)[:-len('.json')] + '_s3.json')


def _side_digest(side):
    keep = {k: v for k, v in side.items() if k != 'digest'}
    return P.sha256_json(keep)


def summarize(split, n, slots):
    """slots: ordered list of per-slot records -> eligible ids (first n), rejected, exhaustion (after the last draw
    needed). Collision slots count as draws and are never eligible."""
    el, drawn = [], []
    for s in slots:
        if len(el) == n:
            break
        drawn.append(s['target_id'])
        if s['status'] == 'built' and s['eligible']:
            el.append(s['target_id'])
    return {'eligible_ids': el, 'n_drawn': len(drawn), 'rejected_ids': [t for t in drawn if t not in el],
            'n_requested': n, 'exhausted': len(el) < n, 'excluded_cell_seed': len(el) == 0}


def build_bank(cell, split, seed, bank_root, ineligible=frozenset(), n=None, max_draws=None):
    """Resumable, file-locked: draw slots in order under the split's rule until n eligible or max_draws slots."""
    C.require_s3_oracle(mode_for_cell(cell))
    N, k = cell_of(cell)
    rule = RULES[split]; n = rule['n'] if n is None else n; max_draws = rule['max_draws'] if max_draws is None else max_draws
    d = cell_dir(bank_root, cell); d.mkdir(parents=True, exist_ok=True)
    bf = P.bank_file(seed, split, d); sp = _sidecar_path(bf)
    with open(bf.with_suffix('.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        bank = json.loads(bf.read_text()) if bf.exists() else {'meta': {}, 'entries': []}
        P._check_bank_oracle(bank, bf)
        side = json.loads(sp.read_text()) if sp.exists() else None
        if side is not None:
            _check_side(side, cell, split, seed, bank)
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', [])
        t_sess, c_sess, built = time.time(), time.process_time(), 0
        while True:
            summ = summarize(split, n, slots)
            if len(summ['eligible_ids']) >= n or len(slots) >= max_draws:
                break
            ti = len(slots)
            if (split, seed, ti) in ineligible:
                slots.append({'target_id': ti, 'status': 'skipped_collision', 'eligible': False})
            else:
                e, wsd = build_entry_cell(seed, split, ti, N, k)
                P.validate_entry(e, 'build_bank_s3', bank_file_entry=True)
                have[ti] = e; built += 1
                st = deg_stats(P.graph_from_record(e['graph']))
                slots.append({'target_id': ti, 'status': 'built', 'eligible': bool(eligible(split, e)),
                              'connected': bool(C.g0_connected(e)), 'W0': w0(e), 'entry_digest': e['entry_digest'],
                              'g0_n': st['n'], 'g0_kbar': st['kbar'], 'g0_deg_var': st['deg_var'],
                              'g0_sigma_e2': st['sigma_e2'], 'ws_p': e['target_cost'].get('ws_p'), **wsd,
                              'build_wall_s': e['build_wall_s'], 'build_cpu_s': e['build_cpu_s']})
            bank['entries'] = [have[i] for i in sorted(have)]
            bank['meta'] = {'seed': seed, 'split': split, 'cell': cell, 'N': N, 'kbar': k, 'oracle': P.ORACLE_MODE,
                            'oracle_id': P.oracle_id(), 'S3_ORACLE_ID': C.s3_oracle_id(), 'rng_design': P.BANK_RNG_DESIGN,
                            'root_entropy': hex(P.BANK_ROOT_ENTROPY), 'CODE_VERSION': P.code_version(),
                            'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                            'build_sessions': sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built,
                                                           'wall_s': round(time.time() - t_sess, 3),
                                                           'cpu_s': round(time.process_time() - c_sess, 3)}]}
            P.atomic_write_text(bf, json.dumps(bank))
            side = {'cell': cell, 'N': N, 'kbar': k, 'split': split, 'seed': seed, 'rule': rule, 'n': n,
                    'max_draws': max_draws, 'S3_ORACLE_ID': C.s3_oracle_id(), 'stage3_source': C.source_digest(),
                    'slots': slots, 'summary': summarize(split, n, slots),
                    'order': [have[i]['entry_digest'] for i in sorted(have)]}
            side['digest'] = _side_digest(side)
            P.atomic_write_text(sp, json.dumps(side, indent=1))
        if side is None:                       # max_draws == 0 corner case
            raise RuntimeError('nothing drawn')
    return load_bank(cell, split, seed, bank_root)


def _check_side(side, cell, split, seed, bank):
    if side.get('digest') != _side_digest(side):
        raise ValueError(f'{cell}/{split}/seed{seed}: Stage 3 sidecar digest mismatch')
    if (side.get('cell'), side.get('split'), side.get('seed')) != (cell, split, seed):
        raise ValueError(f'bank sidecar belongs to {side.get("cell")}/{side.get("split")}/seed{side.get("seed")}, '
                         f'requested {cell}/{split}/seed{seed}')
    if (side.get('N'), side.get('kbar')) != cell_of(cell):
        raise ValueError(f'{cell}: sidecar cell size/degree mismatch')
    if side.get('S3_ORACLE_ID') != C.s3_oracle_id():
        raise ValueError(f'{cell}/{split}/seed{seed}: bank built under S3 oracle {side.get("S3_ORACLE_ID")}, installed '
                         f'{C.s3_oracle_id()}')
    if side.get('order') != [e['entry_digest'] for e in sorted(bank['entries'], key=lambda e: e['target_id'])]:
        raise ValueError(f'{cell}/{split}/seed{seed}: sidecar does not bind the stored entries')


def load_bank(cell, split, seed, bank_root):
    """Validated, eligibility-selected entries + record (never builds)."""
    C.require_s3_oracle(mode_for_cell(cell))
    N, k = cell_of(cell)
    bf = P.bank_file(seed, split, cell_dir(bank_root, cell)); sp = _sidecar_path(bf)
    if not bf.exists() or not sp.exists():
        raise FileNotFoundError(f'{bf} (or its Stage 3 sidecar) missing')
    bank = json.loads(bf.read_text()); P._check_bank_oracle(bank, bf)
    side = json.loads(sp.read_text()); _check_side(side, cell, split, seed, bank)
    by = {}
    for e in bank['entries']:
        P.validate_entry(e, 'load_bank_s3', bank_file_entry=True)
        if e['split'] != split or e['seed'] != seed:
            raise ValueError('bank entry split/seed mismatch')
        if e['n_nodes'] != N or abs(2 * e['n_edges'] / e['n_nodes'] - k) > KBAR_TOL:
            raise ValueError(f'{cell}: entry t{e["target_id"]} has n={e["n_nodes"]}, 2m/n={2*e["n_edges"]/e["n_nodes"]:.3f}')
        by[e['target_id']] = e
    for s in side['slots']:                     # recompute eligibility from the stored entries (never trust flags)
        if s['status'] == 'built' and bool(eligible(split, by[s['target_id']])) != s['eligible']:
            raise ValueError(f'{cell}/{split}/seed{seed} t{s["target_id"]}: recorded eligibility not reproduced')
    summ = summarize(split, side['n'], side['slots'])
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    rec = {**summ, 'cell': cell, 'N': N, 'kbar': k, 'split': split, 'seed': seed, 'rule': RULES[split],
           'skipped_collision': [s['target_id'] for s in side['slots'] if s['status'] == 'skipped_collision'],
           'sidecar_digest': side['digest'], 'S3_ORACLE_ID': side['S3_ORACLE_ID']}
    if split == 'a6train' or split == 'a7a2train':
        rec['n_disconnected_used'] = sum(not C.g0_connected(by[t]) for t in summ['eligible_ids'])
    return [by[t] for t in summ['eligible_ids']], rec


def slot_records(cell, split, seed, bank_root):
    bf = P.bank_file(seed, split, cell_dir(bank_root, cell))
    return json.loads(_sidecar_path(bf).read_text())['slots']


def registry_ineligible(path, split, seed, smoke):
    """Collision slots from the validated seed registry; smokes/pilot without a registry use none (recorded)."""
    if path:
        side = REG.load_registry(path)
        REG.require_registered(side, split, seed)
        return {t for t in side['ineligible'] if t[0] == split and t[1] == seed}, P.file_sha256(path)
    if not (smoke or seed in C.DEV_SEEDS):
        raise ValueError('non-dev bank builds require --seed-registry (fixed before any Stage 3 bank exists)')
    return set(), 'none(dev)'


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['build-bank', 'show'])
    ap.add_argument('--cell', required=True, choices=sorted(ALL_CELLS))
    ap.add_argument('--split', required=True, choices=sorted(RULES))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, default=None, help='override n (dev/smoke/pilot only)')
    ap.add_argument('--max-draws', type=int, default=None, help='override max draws (dev/smoke/pilot only)')
    ap.add_argument('--bank-root', default=C.BANK_ROOT)
    ap.add_argument('--seed-registry')
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init_oracle(mode_for_cell(a.cell))
    P.setup_logging()
    if (a.cell == 'a6') != a.split.startswith('a6'):
        raise ValueError('A6 splits live in cell "a6"; A7 splits in the A7 cells')
    if (a.n is not None or a.max_draws is not None) and a.seed not in C.DEV_SEEDS:
        raise ValueError('--n / --max-draws overrides are dev-seed only')
    if a.smoke and (a.seed not in C.DEV_SEEDS or (a.n or 99) > 3):
        raise ValueError('bank smoke: dev seed and --n <= 3')
    if a.action == 'show':
        ents, rec = load_bank(a.cell, a.split, a.seed, a.bank_root)
        print(json.dumps(rec, indent=1)); return
    bad, reg_id = registry_ineligible(a.seed_registry, a.split, a.seed, a.smoke)
    ents, rec = build_bank(a.cell, a.split, a.seed, a.bank_root, bad, a.n, a.max_draws)
    print(f'{a.cell} {a.split} seed {a.seed}: {len(ents)} eligible; drawn {rec["n_drawn"]}, rejected {rec["rejected_ids"]}, '
          f'collision-skipped {rec["skipped_collision"]}, exhausted={rec["exhausted"]} (registry {reg_id})')


if __name__ == '__main__':
    main()
