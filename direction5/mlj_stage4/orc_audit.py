"""`orc`(a) (plan §2.2(a)): does the Protocol A lambda_2 solver return lambda_3 on the non-WS graphs of Paper A?

Protocol A oracle = ``chdgn.metrics.spectral_gap`` (eigsh which='SM', k=3, tol 1e-4; measured through its strict
replica ``mlj.oracle_stability.lam_eigsh``). Reference = dense ``eigvalsh`` of the same normalized Laplacian
(``lam_dense`` -> lambda_2, lambda_3). One job per stratum; the job REPORTS and never blocks (exit 0 whenever the
measurement completes).

Strata and the provenance of their graphs (written to the manifest with what could not be reproduced):
  mix3       sources of the mixed family: ``d5_targets.sample_targets(12, 7000 + s, source='mix3')`` for s = 0..5
             (the 72 E1 targets, exp_d5_10 tag e1_mix3; round-robin soft-RGG / SBM / Holme-Kim). The call is the
             frozen function itself; ``d5_targets._target_from`` is wrapped for the duration of the call to capture
             the graph it is given. The 23 targets of the stored feasible pool (exp_d5_14_feaspool_mix3.csv = the
             mixed family) are identified by their four non-lambda metrics (tag `feaspool`).
  lofo       exp_d5_40 pools: unfiltered ``d5_targets.sample_targets(n, 77, source=fam)`` (n = rows of the stored
             pool CSV, else 24) and the feasible pools ``build_feasible_pool(fam, ., seed=7)``, whose greedy filter is
             not reproducible: its candidate stream (rng = default_rng(8), one generator, so independent of the
             filter) is replayed and the stored rows are matched in order by the non-lambda metrics.
  real       the 17 networks of real_networks/edgelists (loader ``exp_d5_25_realdeg._load_real``), ordered by (N,
             label); stored value = network_stats.csv (4 decimals, shift-invert eigsh).
  pf         the stored start graphs of the pool-feasibility bank (``mlj_poolfeas.bank.load_entry``; 133).
  fam7       `fam` sources (oracle dense-csrell): start `own`, seeds 60000-60019, the eligible `s4feval` slots and the
             first 2 eligible `s4ftrain` slots per family (sidecar slot record key 'source'); about 200 per family.
  famstates  states on W-greedy paths of `fam`: the swaps (a, b, c, d; noop == 0; by step) of a fam_run wgreedy
             `_traj.csv` are replayed from the bank entry's stored G0 (each state is checked against the stored
             g_sha1); 50 states per family at evenly spaced ranks of the sorted (bundle, target, step) list.

Per graph: dense lambda_2, lambda_3; `reps` eigsh calls; "returns lambda_3" = |eigsh - lambda_3| <= 1e-3 and
|eigsh - lambda_2| > 1e-3 (any rep; count of reps); per band u: flip of the lambda coordinate when the graph's own
dense metrics are the target, i.e. |eigsh - dense| / eps_lambda > u. ONLY THE LAMBDA COORDINATE is reported
(flip_lam_<band>): with the graph's own target the other four residuals are 0, so the lambda flip IS the joint flip
there; against a stored target (flipT_<band>, also lambda only) a lambda flip is an upper bound of the 5-metric
joint flip, which is not computed (review C-03; plan deviation). Where a stored target lambda_2 exists: stored -
dense and flipT_<band>. Everything is deterministic
except eigsh's own start vector (fresh entropy per call) — that variability is the object of the audit.

Tables: `graphs` (one row per graph), `summary` (group 'all' = the stratum; further rows per family / tag: n graphs,
n affected, rate, exact one-sided 95% upper bound ``ub95`` treating graphs as independent, ORACLE_AFFECTED = rate > 0).
A graph is AFFECTED when any rep returned lambda_3, deviated from lambda_2 by more than 1e-3 otherwise, or raised
(review C-02). Graph-level rates (any of `reps` calls) are several times the call-level rates; both are reported
(n_lam3_graphs / rate_lam3_graphs, call_rate_lam3, call_rate_any_dev).

CLI (from direction5):
  python -m mlj_stage4.orc_audit --stratum mix3 --out-prefix results/mlj_s4_r_mlj_s4_orca_mix3
  python -m mlj_stage4.orc_audit --stratum famstates --out-prefix results/mlj_s4_r_mlj_s4_orca_famstates \
      --traj-bundle results/mlj_s4_r_mlj_s4_fam_own_one_wgreedy_seed60000_bundle.json ...
  options: --reps 20, --max-graphs N (smoke / pilot), --bank-root results, --suffix / --seeds / --start (dev only)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from mlj_stage4 import common as C

P = C.P
STRATA = ('mix3', 'lofo', 'real', 'pf', 'fam7', 'famstates')
MODE = {'fam7': 'dense-csrell', 'famstates': 'dense-csrell'}
TOL3 = 1e-3
EPS_LAM = float(P.base.TOL['spectral_gap'])
BAND_U = {b: float(b[1:]) for b in P.BANDS}
NON_LAM = [k for k in P.KEYS if k != 'spectral_gap']
MATCH_TOL = 1e-9
FAM_SEEDS = list(range(60000, 60020))
MIX3_SEEDS, MIX3_N = list(range(6)), 12
LOFO_FAMILIES = ('soft_rgg', 'sbm', 'holme_kim')
LOFO_SEED, LOFO_FEAS_SEED, LOFO_N, LOFO_MAX_TRIES = 77, 7, 24, 4000
N_STATES = 50
EIGSH_NOTE = ('eigsh draws its own start vector per call (not seeded): the eigsh columns vary between runs; every '
              'other column, the graph set and its order are deterministic')


# ───────────────────────────── measurement ─────────────────────────────
def lam3_flag(e, l2, l3, tol=TOL3):
    """eigsh value e "returns lambda_3": within tol of the dense lambda_3 and not within tol of the dense lambda_2."""
    return bool(np.isfinite(l3) and abs(e - l3) <= tol and abs(e - l2) > tol)


def flags(l2, l3, eig, target=None):
    """Pure flag logic for one graph. eig: eigsh values of the valid reps. target: stored target lambda_2 or None."""
    eig = np.asarray(eig, float); dev = np.abs(eig - l2) if len(eig) else np.zeros(0)
    n3 = int(sum(lam3_flag(e, l2, l3) for e in eig))
    out = {'n_lam3': n3, 'ret_lam3': int(n3 > 0),
           'n_other_dev': int(sum(d > TOL3 for d in dev)) - n3,
           'max_abs_dev': float(dev.max()) if len(dev) else float('nan'),
           'max_dev_eps': float(dev.max() / EPS_LAM) if len(dev) else float('nan')}
    for b, u in BAND_U.items():
        nf = int((dev / EPS_LAM > u).sum())
        out[f'nflip_{b}'] = nf; out[f'flip_lam_{b}'] = int(nf > 0)     # lambda coordinate only (no joint flip: C-03)
    if target is not None and np.isfinite(target):
        sd = abs(l2 - target) <= np.array(list(BAND_U.values())) * EPS_LAM
        for i, (b, u) in enumerate(BAND_U.items()):
            out[f'flipT_{b}'] = int(any((abs(e - target) <= u * EPS_LAM) != sd[i] for e in eig))
    return out


def measure(G, reps, target=None):
    from mlj import oracle_stability as OS
    l2, l3, td = OS.lam_dense(G)
    calls = [OS.lam_eigsh(G) for _ in range(reps)]
    ok = [v for v, exc, _ in calls if not exc]
    row = {'n_nodes': G.number_of_nodes(), 'n_edges': G.number_of_edges(), 'connected': int(nx.is_connected(G)),
           'lam2_dense': l2, 'lam3_dense': l3, 'gap32': l3 - l2, 'reps': reps, 'n_exc': reps - len(ok),
           'eigsh_min': float(min(ok)) if ok else float('nan'), 'eigsh_max': float(max(ok)) if ok else float('nan'),
           'eigsh_mean': float(np.mean(ok)) if ok else float('nan'), 't_dense_s': round(td, 5),
           't_eigsh_mean_s': round(float(np.mean([t for *_, t in calls])), 5) if calls else float('nan'),
           'first_exc': next((exc for _, exc, _ in calls if exc), '')}
    row.update(flags(l2, l3, ok, target))
    return row


def summarize(stratum, rows):
    """`summary` rows: group 'all' (the stratum), every primary group, every tag."""
    from mlj import oracle_stability as OS
    df = pd.DataFrame(rows); out = []
    groups = [('all', df)]
    if len(df):
        groups += [(g, d) for g, d in df.groupby('group', sort=True)]
        groups += [(f'tag:{t}', df[df.tags.str.split('|').apply(lambda x: t in x)])
                   for t in sorted({t for s in df.tags for t in s.split('|') if t})]
    for g, d in groups:
        n = len(d); x3 = int(d.ret_lam3.sum()) if n else 0
        # affected = any rep returned lambda_3, deviated otherwise by more than TOL3, or raised (the legacy oracle
        # maps an exception to 0.0, the worst failure): review C-02
        x = int(((d.ret_lam3 > 0) | (d.n_exc > 0) | (d.n_other_dev > 0)).sum()) if n else 0
        calls = int(d.reps.sum()) if n else 0
        r = {'stratum': stratum, 'group': g, 'n_graphs': n, 'n_affected': x, 'rate': x / n if n else float('nan'),
             'ub95': OS.ub95(x, n), 'ORACLE_AFFECTED': int(x > 0), 'n_dev_graphs': x, 'n_lam3_graphs': x3,
             'rate_lam3_graphs': x3 / n if n else float('nan'), 'n_calls': calls,
             'call_rate_lam3': float(d.n_lam3.sum()) / calls if calls else float('nan'),
             'call_rate_any_dev': float((d.n_lam3 + d.n_other_dev + d.n_exc).sum()) / calls if calls else float('nan'),
             'n_exc_graphs': int((d.n_exc > 0).sum()) if n else 0,
             'n_independent': int(d.independent.sum()) if n else 0,
             'max_abs_dev': float(d.max_abs_dev.max()) if n else float('nan'),
             'n_stored': int(d.stored_lam2.notna().sum()) if n else 0,
             'max_abs_stored_minus_dense': float(d.stored_minus_dense.abs().max()) if n else float('nan'),
             'n_stored_gt_tol3': int((d.stored_minus_dense.abs() > TOL3).sum()) if n else 0}
        for b in P.BANDS:
            r[f'n_flip_{b}'] = int(d[f'flip_lam_{b}'].sum()) if n else 0
        out.append(r)
    return out


# ───────────────────────────── graph sets ─────────────────────────────
def _item(label, G, group, tags=(), stored=None, target=None, independent=1, **extra):
    return {'label': label, 'G': G, 'group': group, 'tags': '|'.join(tags), 'stored_lam2': stored,
            'target_lam2': stored if target is None else target, 'independent': independent, **extra}


def _same4(t, row):
    return all(abs(float(t[k]) - float(row[k])) <= MATCH_TOL for k in NON_LAM)


def _read_pool(path):
    try:
        return pd.read_csv(path)[P.KEYS].to_dict('records') if Path(path).exists() else []
    except (pd.errors.EmptyDataError, KeyError, ValueError):
        return []


def captured_sample(n, seed, source):
    """``d5_targets.sample_targets(n, seed, source=source)`` + the graph of every returned target, in order."""
    import d5_targets as d5t
    orig, seen = d5t._target_from, []

    def rec(G):
        t = orig(G)
        if t is not None:
            seen.append((G, t))
        return t

    d5t._target_from = rec
    try:
        out = d5t.sample_targets(n, seed, source=source)
    finally:
        d5t._target_from = orig
    pairs = seen[:len(out)]
    if any(t is not o for (_, t), o in zip(pairs, out)):
        raise RuntimeError('captured graphs do not line up with the sampled targets')
    return pairs


def gen_mix3(a, prov):
    import d5_targets as d5t
    pp = d5t._feaspool_path('mix3'); pool = _read_pool(pp); hit = set()
    fams = [f.__name__[2:] for f in d5t._GEN['mix3']]
    prov.update(function="d5_targets.sample_targets(12, 7000 + s, source='mix3'), s = 0..5 (exp_d5_10 e1_mix3)",
                seeds=[7000 + s for s in MIX3_SEEDS], n_per_seed=MIX3_N, pool_csv=pp.name,
                pool_sha256=P.file_sha256(pp) if pp.exists() else '', pool_rows=len(pool),
                stored='lambda_2 of the pool CSV (legacy eigsh oracle at build time); only pool members have one')
    for s in MIX3_SEEDS:
        for i, (G, t) in enumerate(captured_sample(MIX3_N, 7000 + s, 'mix3')):
            j = next((j for j, r in enumerate(pool) if j not in hit and _same4(t, r)), None)
            if j is not None:
                hit.add(j)
            yield _item(f'mix3_s{s}_t{i}', G, fams[i % len(fams)], ('feaspool',) if j is not None else (),
                        stored=pool[j]['spectral_gap'] if j is not None else None, seed=s, target_id=i,
                        pool_row=-1 if j is None else j)
        prov['pool_rows_matched'] = len(hit)


def gen_lofo(a, prov):
    import chdgn.metrics as CM
    import d5_targets as d5t
    from mlj import oracle_stability as OS
    prov.update(function=f"exp_d5_40_lofo._family_pool: d5_targets.sample_targets(n, {LOFO_SEED}, source=fam) "
                         f"(unfiltered); build_feasible_pool(fam, ., seed={LOFO_FEAS_SEED}) candidate stream replayed "
                         f"and matched to the stored rows (feasible)", families=list(LOFO_FAMILIES), pools={})
    for fam in LOFO_FAMILIES:
        pu = d5t._feaspool_path(f'lofo_{fam}'); stored = _read_pool(pu); n = len(stored) or LOFO_N; m = 0
        for i, (G, t) in enumerate(captured_sample(n, LOFO_SEED, fam)):
            ok = i < len(stored) and _same4(t, stored[i]); m += int(ok)
            yield _item(f'lofo_{fam}_t{i}', G, f'{fam}:unfiltered', (fam, 'unfiltered'),
                        stored=stored[i]['spectral_gap'] if ok else None, target_id=i, pool_row=i if ok else -1)
        prov['pools'][f'lofo_{fam}'] = {'csv': pu.name, 'rows': len(stored), 'generated': n, 'matched': m}
        pf = d5t._feaspool_path(f'lofo_feas_{fam}'); stored = _read_pool(pf); j = tried = 0
        rng = np.random.default_rng(LOFO_FEAS_SEED + 1); gfn = d5t._GEN[fam][0]
        while j < len(stored) and tried < LOFO_MAX_TRIES:           # d5_targets.build_feasible_pool, filter replaced
            tried += 1
            try:
                G = gfn(rng)
            except Exception:
                continue
            if G is None or not nx.is_connected(G) or not 5.0 <= 2 * G.number_of_edges() / G.number_of_nodes() <= 7.5:
                continue
            if abs(CM.clustering_coefficient(G) - stored[j]['clustering']) > MATCH_TOL:
                continue
            if not _same4({**OS.other4(G)}, stored[j]):
                continue
            yield _item(f'lofofeas_{fam}_t{j}', G, f'{fam}:feasible', (fam, 'feasible'),
                        stored=stored[j]['spectral_gap'], target_id=j, pool_row=j, tried=tried)
            j += 1
        prov['pools'][f'lofo_feas_{fam}'] = {'csv': pf.name, 'rows': len(stored), 'matched': j, 'tried': tried}


def gen_real(a, prov):
    import exp_d5_25_realdeg as E25
    stats = pd.read_csv(P.D5 / 'real_networks' / 'network_stats.csv')
    d20 = ('dolphins', 'polbooks', 'adjnoun', 'as_19990829', 'football')       # exp_d5_20_realnet.FEASIBLE_LABELS
    prov.update(function='exp_d5_25_realdeg._load_real(label) for every label of real_networks/network_stats.csv',
                order='(N, label)', stats_sha256=P.file_sha256(P.D5 / 'real_networks' / 'network_stats.csv'),
                stored='network_stats.csv spectral_gap (rn_common.lam2_norm: shift-invert eigsh, 4 decimals)',
                tags={'d5_20': list(d20), 'd5_25': list(E25.DEFAULT_LABELS)})
    for r in stats.sort_values(['N', 'label']).itertuples():
        G = E25._load_real(r.label)
        tags = tuple(t for t, ls in (('d5_20', d20), ('d5_25', E25.DEFAULT_LABELS)) if r.label in ls)
        yield _item(r.label, G, 'real', tags, stored=float(r.spectral_gap),
                    stats_match=int((G.number_of_nodes(), G.number_of_edges()) == (int(r.N), int(r.M))))


def gen_pf(a, prov):
    from mlj_poolfeas import bank as PFB
    from mlj_poolfeas import common as PFC
    d = Path(a.bank_root) / PFC.BANK_DIRNAME
    idx = sorted(int(p.stem.rsplit('_t', 1)[1]) for p in d.glob(f'g0bank_{PFC.TAG}_t*.json'))
    prov.update(function='mlj_poolfeas.bank.load_entry(idx) for every stored bank artifact (validated)',
                bank_dir=d.name, n_files=len(idx), stored='none (start graphs; target_lam2 = the pool target)')
    for i in idx:
        e, art = PFB.load_entry(i, a.bank_root)
        yield _item(f'pf_t{i}', P.graph_from_record(e['graph']), art['payload']['stratum'],
                    (art['payload']['g0_source'],), target=e['target']['spectral_gap'], target_id=i,
                    entry_digest=e['entry_digest'])


def _fam_seeds(a):
    return list(a.seeds) if a.seeds else FAM_SEEDS


def gen_fam7(a, prov):
    from mlj_stage4 import fam_bank as FB
    prov.update(function="fam_bank.load / slots_of(start, split, seed): slot record 'source'; s4feval eligible ids + "
                         "first 2 eligible s4ftrain ids per family", start=a.start, seeds=_fam_seeds(a),
                suffix=a.suffix, missing=[], sidecars={})
    for seed in _fam_seeds(a):
        for split, n in (('s4feval', None), ('s4ftrain', FB.N_TRAIN)):
            try:
                ents, rec = FB.load(a.start, split, seed, a.bank_root, a.suffix)
            except FileNotFoundError:
                if not C.relaxed(a.out_prefix):
                    raise
                prov['missing'].append(f'{split}/seed{seed}'); continue
            prov['sidecars'][f'{split}/seed{seed}'] = rec['sidecar_digest']
            slots = {s['target_id']: s for s in FB.slots_of(a.start, split, seed, a.bank_root, a.suffix)}
            for fam in ents:
                for e in ents[fam][:n]:
                    s = slots[e['target_id']]
                    yield _item(f'{split}_s{seed}_t{e["target_id"]}', P.graph_from_record(s['source']), fam, (split,),
                                stored=e['target']['spectral_gap'], seed=seed, target_id=e['target_id'],
                                source_sha1=s['source_sha1'], entry_digest=e['entry_digest'])


def replay_states(entry, traj):
    """{step: graph} after each executed swap of one target's path (rows: step, noop, a, b, c, d[, g_sha1])."""
    G = P.graph_from_record(entry['graph']); out = {}
    for r in traj.sort_values('step').itertuples():
        if r.step < 1 or int(r.noop):
            continue
        P.base.apply_swap(G, (int(r.a), int(r.b), int(r.c), int(r.d)))
        sha = getattr(r, 'g_sha1', '')
        if isinstance(sha, str) and sha and P.edge_sha1(G) != sha:
            raise RuntimeError(f't{entry["target_id"]} step {r.step}: replayed state differs from the stored g_sha1')
        out[int(r.step)] = G.copy()
    return out


def pick_evenly(n, k):
    """k evenly spaced ranks of range(n) (all when n <= k); deterministic."""
    return list(range(n)) if n <= k else sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})


def gen_famstates(a, prov):
    from mlj_stage4 import fam_bank as FB
    prov.update(function='replay of fam_run wgreedy _traj.csv swaps from the stored G0 (P.base.apply_swap); '
                         f'{N_STATES} states per family at evenly spaced ranks of sorted (bundle, target_id, step)',
                bundles={}, suffix=a.suffix, n_candidates={})
    cand, src = {}, []                               # family -> [(bundle index, target_id, step)]
    for bi, path in enumerate(sorted(a.traj_bundle or [])):
        path = Path(path); start, seed = a.start, None
        if path.name.endswith('_bundle.json'):
            C.validate_bundle(path, 'mlj_s4_arm')
            cfg = C.read_manifest(path)[1]['config']
            if cfg.get('arm', 'wgreedy') != 'wgreedy':
                raise ValueError(f'{path.name}: not a wgreedy bundle')
            start, seed = cfg.get('start', start), cfg.get('seed')
            tp = Path(str(path)[:-len('_bundle.json')] + '_traj.csv')
        elif C.relaxed(a.out_prefix):
            tp = path                                 # smoke / pilot: a bare trajectory table
        else:
            raise ValueError(f'{path.name}: --traj-bundle takes fam_run bundles')
        tr = pd.read_csv(tp, low_memory=False)
        if 'row_kind' in tr:
            tr = tr[tr.row_kind == 'path']
        seed = int(seed if seed is not None else tr.seed.iloc[0])
        ents, rec = FB.load(start, 's4feval', seed, a.bank_root, a.suffix)
        by = {e['target_id']: (f, e) for f, es in ents.items() for e in es}
        prov['bundles'][path.name] = {'sha256': P.file_sha256(tp), 'start': start, 'seed': seed,
                                      'sidecar': rec['sidecar_digest']}
        src.append((seed, by, tr))
        for tid, g in tr[(tr.step >= 1) & (tr.noop == 0)].groupby('target_id'):
            if tid in by:
                cand.setdefault(by[tid][0], []).extend((bi, int(tid), int(s)) for s in g.step)
    for fam in sorted(cand):
        keys = sorted(set(cand[fam])); pick = [keys[i] for i in pick_evenly(len(keys), N_STATES)]
        prov['n_candidates'][fam] = len(keys); cache = {}
        for bi, tid, step in pick:
            seed, by, tr = src[bi]
            if (bi, tid) not in cache:
                cache = {(bi, tid): replay_states(by[tid][1], tr[tr.target_id == tid])}
            e = by[tid][1]
            yield _item(f'state_b{bi}_s{seed}_t{tid}_step{step}', cache[(bi, tid)][step], fam, ('wgreedy_path',),
                        target=e['target']['spectral_gap'], independent=0, seed=seed, target_id=tid, step=step,
                        entry_digest=e['entry_digest'])


GENERATORS = {'mix3': gen_mix3, 'lofo': gen_lofo, 'real': gen_real, 'pf': gen_pf, 'fam7': gen_fam7,
              'famstates': gen_famstates}
NOT_REPRODUCED = {
    'mix3': ['the E1 greedy outcome that labelled the 23 feasible targets (identified from the stored pool CSV)',
             'the N200_mix3feas runs reuse the pool vectors; their warm starts are not seed-reproducible'],
    'lofo': ['the greedy feasibility filter of build_feasible_pool (legacy warm start + unseeded global RNG); the '
             'accepted graphs are recovered by matching the stored rows', 'warm-start graphs of the folds'],
    'real': ['exp_d5_25 start graphs (_shuffle ignores its rng argument: global RNG)', 'exp_d5_20 WS warm starts'],
    'pf': [], 'fam7': [], 'famstates': ['states are dependent (same paths): ub95 is descriptive for this stratum'],
}


# ───────────────────────────── CLI ─────────────────────────────
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stratum', required=True, choices=STRATA); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--max-graphs', type=int, default=None, help='smoke / pilot only')
    ap.add_argument('--bank-root', default=C.BANK_ROOT)
    ap.add_argument('--traj-bundle', nargs='*', default=[], help='famstates: fam_run wgreedy bundles')
    ap.add_argument('--start', default='own'); ap.add_argument('--suffix', default='', help='fam bank dir suffix (dev)')
    ap.add_argument('--seeds', type=int, nargs='*', default=None, help='fam7 seeds (dev only; default 60000-60019)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(MODE.get(a.stratum, 'dense'), 'one')
    P.setup_logging()
    fam = a.stratum in MODE
    C.guard(_fam_seeds(a) if a.stratum == 'fam7' else [], a.out_prefix, 'one')
    C.fixed(a.out_prefix, reps=(a.reps, 20), max_graphs=(a.max_graphs, None), suffix=(a.suffix, ''),
            start=(a.start, 'own'), seeds=(_fam_seeds(a), FAM_SEEDS))
    if not fam and (a.seeds or a.suffix or a.traj_bundle):
        raise ValueError('--seeds / --suffix / --traj-bundle belong to the fam strata')
    config = {'experiment': 'orc_a', 'stratum': a.stratum, 'reps': a.reps, 'max_graphs': a.max_graphs, 'tol3': TOL3,
              'eps_lam': EPS_LAM, 'bands': P.BANDS, 'start': a.start if fam else '', 'suffix': a.suffix,
              'seeds': _fam_seeds(a) if a.stratum == 'fam7' else [],
              'traj': {Path(p).name: P.file_sha256(p) for p in sorted(a.traj_bundle or [])}}
    if C.preflight(a.out_prefix, 'mlj_s4_orca', config):
        return
    prov, rows, t0 = {}, [], time.time()
    for it in GENERATORS[a.stratum](a, prov):
        if a.max_graphs is not None and len(rows) >= a.max_graphs:
            break
        G = it.pop('G'); tgt = it.pop('target_lam2'); c0 = time.process_time()
        m = measure(G, a.reps, tgt)
        st = it['stored_lam2']
        rows.append({'stratum': a.stratum, 'graph_id': len(rows), **it, 'sha1': P.edge_sha1(G),
                     'stored_lam2': float('nan') if st is None else float(st),
                     'target_lam2': float('nan') if tgt is None else float(tgt),
                     'stored_minus_dense': float('nan') if st is None else float(st) - m['lam2_dense'], **m,
                     'cpu_s': round(time.process_time() - c0, 4)})
        print(f'[orca {a.stratum}] {len(rows)} {rows[-1]["label"]} n={m["n_nodes"]} lam2={m["lam2_dense"]:.5f} '
              f'lam3={m["lam3_dense"]:.5f} n_lam3={m["n_lam3"]}/{a.reps} exc={m["n_exc"]} ({rows[-1]["cpu_s"]}s)',
              flush=True)
    if not rows:
        raise RuntimeError(f'{a.stratum}: no graph (missing bank / trajectory input?)')
    summ = summarize(a.stratum, rows)
    C.write_artifacts(a.out_prefix, 'mlj_s4_orca', config, {'graphs': pd.DataFrame(rows), 'summary': pd.DataFrame(summ)},
                      metadata={'provenance': prov, 'not_reproduced': NOT_REPRODUCED[a.stratum], 'note': EIGSH_NOTE,
                                'truncated': a.max_graphs is not None, 'wall_s': round(time.time() - t0, 2),
                                'verdict': {s['group']: s['ORACLE_AFFECTED'] for s in summ},
                                'iid_note': 'ub95 treats the graphs of a group as independent draws'})
    s = summ[0]
    print(f'[orca {a.stratum}] n={s["n_graphs"]} affected={s["n_affected"]} rate={s["rate"]:.4f} ub95={s["ub95"]:.4f} '
          f'{"ORACLE_AFFECTED" if s["ORACLE_AFFECTED"] else "no deviation observed"}')
    C.require(MODE.get(a.stratum, 'dense'), 'one')


if __name__ == '__main__':
    main()
