"""Stage 5 training banks (plan §2, §10-1, §10-4). New directories only; existing banks are read, never written.

  s5train    results/g0bank_r_mlj_s5_bud/   B1 train law (``P.build_entry`` inside ``mlj_stage4.starts.build_context``,
             no filter); target_id = 400 + slot; n = 756 - |eligible s4train of the seed| (so that D64 = train 0-11 +
             (s4train then s5train)[:756] exists for every seed; 576 for 19 seeds, 577 for seed 2), at most 640 draws.
  s5a2train  results/g0bank_r_mlj_s5_bud/   slots in order until 144 targets have W(G0) > 1, at most 600 draws;
             target_id = 1200 + slot. Tight D16 = 12 eligible a2train + s4a2train (36) + these 144.
  s5fa2train results/g0bank_r_mlj_s5_fam/<start>/  per construction (own, deg) and family: slots 1000, 1001, ...
             until n_f = 8 - found_f targets have W(G0) > 1, at most 80 draws per family; target_id = 7 slot + family.
             found_f = the targets of that cell in the Stage 4 mixed tight set (s4fa2train, slot < 20, first 2 —
             exactly mlj_stage4.fam_run). Exhaustion: proceed with what was found (recorded).
Collision slots of the Stage 5 seed registry are skipped (they count as draws). File format, locking and sidecar are
copies of Stage 4's (``mlj_stage5.banks``); the slot builders are Stage 4 functions called unmodified
(``P.build_entry``; ``mlj_stage4.fam_bank.build_slot``).
Each Stage 5 bank is built on ONE filesystem (the NAS, by g2). ``manifest`` lists the sha256 of every bank file and
sidecar after validating them; ``verify`` checks a copy (rtx) against it. ``s4copy-manifest`` / ``verify-s4copy`` do
the same for the copy of rtx's Stage 4 s4a2train bank on the NAS (``results/s5_rtx_copy/g0bank_r_mlj_s4_bud``).
Dev seeds only: ``dev-bench`` / ``dev-fam`` build the Stage 1-4 prerequisite banks of a dev seed with the frozen
builders into a ``g0bank_r_mlj_s5_(pilot|smoke)*`` directory.

CLI (from direction5):
  python -m mlj_stage5.s5_bank build --split s5train --seed 0 --seed-registry results/mlj_s5_r_mlj_s5_seedreg_nas_bundle.json
  python -m mlj_stage5.s5_bank build --split s5fa2train --start own --seed 60000 --seed-registry ...
  python -m mlj_stage5.s5_bank manifest --what bud --out results/mlj_s5_r_mlj_s5_bankman_bud.json
  python -m mlj_stage5.s5_bank verify --manifest results/mlj_s5_r_mlj_s5_bankman_bud.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from mlj_stage4 import bud_bank as BB4
from mlj_stage4 import fam_bank as FB4
from mlj_stage4 import families as FAM
from mlj_stage4 import starts as ST
from mlj_stage5 import banks as B
from mlj_stage5 import common as C
from mlj_stage5 import registry as REG

P = C.P
BUD_DIR = 'g0bank_r_mlj_s5_bud'
FAM_DIR = 'g0bank_r_mlj_s5_fam'
S4_BUD_DIR = 'results/g0bank_r_mlj_s4_bud'
S4_COPY_DIR = 'results/s5_rtx_copy/g0bank_r_mlj_s4_bud'
FAM_STARTS = ('own', 'deg')
MIXED_A2_MAX_SLOT = 20               # mlj_stage4.fam_run.MIXED_A2_MAX_SLOT
MIXED_N = FB4.N_TRAIN                # 2
A2_W0_GT = 1.0
D64_FROM_S4S5 = 12 * 64 - 12         # 756


# ───────────────────────────── bud (copied from mlj_stage4.bud_bank.build / load) ─────────────────────────────
def s4train_found(seed, s4_dir):
    ents, _ = BB4.load('s4train', seed, s4_dir)
    return len(ents)


def bud_rule(split, seed, s4_dir, n=None, max_draws=None):
    if split == 's5train':
        found = s4train_found(seed, s4_dir)
        rule = {'n': D64_FROM_S4S5 - found, 'max_draws': REG.MAX_DRAWS['s5train'], 'filter': 'none', 's4train_found': found}
    elif split == 's5a2train':
        rule = {'n': REG.A2_N, 'max_draws': REG.MAX_DRAWS['s5a2train'], 'filter': 'w0'}
    else:
        raise ValueError(split)
    if n is not None:                                   # dev seeds only (checked by main)
        rule['n'] = int(n); rule['max_draws'] = int(max_draws if max_draws is not None else 4 * n + 4)
    return rule


def eligible_bud(rule, entry):
    return C.w0(entry) > A2_W0_GT if rule['filter'] == 'w0' else True


def build_bud(split, seed, bank_dir, s4_dir, ineligible=frozenset(), registry_id='', n=None, max_draws=None):
    C.require('dense')
    rule = bud_rule(split, seed, s4_dir, n, max_draws)
    bf = B.bank_file(bank_dir, seed, split)
    with B.locked(bf):
        bank, side = B.read_raw(bank_dir, seed, split)
        P._check_bank_oracle(bank, bf)
        if side is not None:
            B.check_side(side, bank, seed, split, f'{Path(bank_dir).name}/{split}/seed{seed}')
            if side.get('rule') != rule:
                raise ValueError('existing bank was built under another rule')
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', [])
        t_s, c_s, built = time.time(), time.process_time(), 0
        while True:
            summ = B.first_eligible(slots, rule['n'])
            if len(summ['eligible_ids']) >= rule['n'] or len(slots) >= rule['max_draws']:
                break
            tid = REG.bud_tid(split, len(slots))
            if tid in ineligible:
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'skipped_collision', 'eligible': False})
            else:
                with ST.build_context(P.derived_seed(split, seed, tid, 'warm')):
                    e = P.build_entry(seed, split, tid)
                P.validate_entry(e, 's5_bank', bank_file_entry=True)
                have[tid] = e; built += 1
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'built', 'eligible': bool(eligible_bud(rule, e)),
                              'connected': bool(e['connected']), 'W0': C.w0(e), 'entry_digest': e['entry_digest'],
                              'ws_p': e['target_cost'].get('ws_p'), 'build_cpu_s': e['build_cpu_s']})
            if len(slots) % 20 == 0 or len(B.first_eligible(slots, rule['n'])['eligible_ids']) >= rule['n']:
                _write_bud(bank_dir, seed, split, have, rule, registry_id, slots, sessions, built, t_s, c_s)
        _write_bud(bank_dir, seed, split, have, rule, registry_id, slots, sessions, built, t_s, c_s)
        if not slots:
            raise RuntimeError('nothing drawn')
    return load_bud(split, seed, bank_dir)


def _write_bud(bank_dir, seed, split, have, rule, registry_id, slots, sessions, built, t_s, c_s):
    B.write(bank_dir, seed, split, have,
            {'kind': 's5', 'rule': rule, 'registry_id': registry_id, 'id_offset': REG.ID_OFFSET[split],
             'stage_rng': 'seeded_stages', 'slots': slots, 'summary': B.first_eligible(slots, rule['n'])},
            {'rng_design': P.BANK_RNG_DESIGN},
            sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built, 'wall_s': round(time.time() - t_s, 3),
                         'cpu_s': round(time.process_time() - c_s, 3)}])


def load_bud(split, seed, bank_dir, n=None):
    """Validated (eligible entries in draw order [first n], record). Never builds."""
    C.require('dense')
    by, side = B.load(bank_dir, seed, split, expect={'kind': 's5'})
    rule = side['rule']
    for s in side['slots']:
        if s['status'] == 'built' and bool(eligible_bud(rule, by[s['target_id']])) != s['eligible']:
            raise ValueError(f'{split}/seed{seed} t{s["target_id"]}: recorded eligibility not reproduced')
    summ = B.first_eligible(side['slots'], rule['n'])
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    require_complete(summ, len(side['slots']), rule['n'], rule['max_draws'], f'{split}/seed{seed}')
    ids = summ['eligible_ids'] if n is None else summ['eligible_ids'][:n]
    if n is not None and len(ids) < n:
        raise ValueError(f'{split} seed {seed}: {len(ids)} eligible targets, {n} required')
    return [by[t] for t in ids], {**summ, 'split': split, 'seed': seed, 'rule': rule, 'n_used': len(ids),
                                  'sidecar_digest': side['digest'], 'registry_id': side.get('registry_id')}


def require_complete(summ, n_slots, n, max_draws, where):
    """Review 2a: a bank is usable only when finished — n eligible found, or all max_draws slots drawn (exhausted).
    A bank of a build still running (or of a failed build) is refused, never used silently with fewer targets."""
    if len(summ['eligible_ids']) < n and n_slots < max_draws:
        raise ValueError(f'{where}: bank incomplete ({len(summ["eligible_ids"])}/{n} eligible after {n_slots} of '
                         f'{max_draws} draws): build not finished')


# ───────────────────────────── famb (adapted copy of mlj_stage4.fam_bank.build / load) ─────────────────────────────
def fam_dir(bank_root, start):
    return Path(bank_root) / start


def s4_mixed(start, seed, s4_root, s4_suffix=''):
    """{family: entries} of the Stage 4 mixed tight training set (mlj_stage4.fam_run: s4fa2train, slot < 20, first 2
    per family) and the Stage 4 record."""
    ents, rec = FB4.load(start, 's4fa2train', seed, s4_root, s4_suffix)
    out = {f: [e for e in ents.get(f, []) if e['target_cost']['slot'] < MIXED_A2_MAX_SLOT][:MIXED_N] for f in FAM.FAMILIES}
    return out, rec


def fam_rules(found, n_cap=None, max_cap=None):
    """{family: (n wanted, max draws)}; found: {family: number of Stage 4 mixed targets}."""
    out = {}
    for f in FAM.FAMILIES:
        n = max(0, REG.FAM_N - int(found.get(f, 0))); md = REG.FAM_MAX_DRAWS
        if n_cap is not None:
            n = min(n, int(n_cap)); md = min(md, int(max_cap) if max_cap is not None else n + 4)
        out[f] = [n, md]
    return out


def summarize_fam(slots, rules):
    return {f: B.first_eligible([s for s in slots if s['family'] == f], rules[f][0]) for f in FAM.FAMILIES}


def sibling_check(bank_root, start, seed, slots):
    """Target digests equal to the other construction's Stage 5 bank of the same seed (targets are shared)."""
    mine = {s['target_id']: s['target_digest'] for s in slots if s['status'] == 'built'}
    for other in FAM_STARTS:
        if other == start:
            continue
        _, side = B.read_raw(fam_dir(bank_root, other), seed, 's5fa2train')
        for s in (side or {}).get('slots', []):
            if s['status'] == 'built' and s['target_id'] in mine and s['target_digest'] != mine[s['target_id']]:
                raise RuntimeError(f's5fa2train/seed{seed}/t{s["target_id"]}: target digest differs between {start} '
                                   f'and {other}')


def build_fam(start, seed, bank_root, s4_root, s4_suffix='', ineligible=frozenset(), registry_id='', n_cap=None,
              max_cap=None):
    C.require('dense-csrell')
    if start not in FAM_STARTS:
        raise ValueError(f'famb constructions are {FAM_STARTS}')
    split = 's5fa2train'
    mixed, mrec = s4_mixed(start, seed, s4_root, s4_suffix)
    found = {f: len(v) for f, v in mixed.items()}
    rules = fam_rules(found, n_cap, max_cap)
    d = fam_dir(bank_root, start); bf = B.bank_file(d, seed, split)
    with B.locked(bf):
        bank, side = B.read_raw(d, seed, split)
        P._check_bank_oracle(bank, bf)
        if side is not None:
            B.check_side(side, bank, seed, split, f'{d.name}/{split}/seed{seed}')
            if side.get('start') != start or side.get('rules') != rules:
                raise ValueError('existing bank was built for another construction / rule')
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', [])
        t_s, c_s, built = time.time(), time.process_time(), 0

        def flush():
            body = {'kind': 's5fam', 'start': start, 'registry_id': registry_id, 'rules': rules, 's4_found': found,
                    's4_mixed_ids': {f: [e['target_id'] for e in v] for f, v in mixed.items()},
                    's4_sidecar_digest': mrec['sidecar_digest'], 's4_suffix': s4_suffix,
                    'stage_caps': ST.STAGE_CAPS, 'max_sweeps': ST.MAX_SWEEPS, 'families': list(FAM.FAMILIES),
                    'slot0': REG.FAM_SLOT0, 'slots': slots, 'summary': summarize_fam(slots, rules)}
            B.write(d, seed, split, have, body, {'start': start},
                    sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built,
                                 'wall_s': round(time.time() - t_s, 3), 'cpu_s': round(time.process_time() - c_s, 3)}])

        for fam in FAM.FAMILIES:
            fi = FAM.INDEX[fam]; n, md = rules[fam]
            while True:
                fs = [s for s in slots if s['family'] == fam]
                if len(B.first_eligible(fs, n)['eligible_ids']) >= n or len(fs) >= md:
                    break
                j = len(fs); tid = REG.fam_tid(j, fi)
                if tid in ineligible:
                    slots.append({'target_id': tid, 'family': fam, 'family_index': fi, 'slot': REG.FAM_SLOT0 + j,
                                  'j': j, 'status': 'skipped_collision', 'eligible': False})
                else:
                    e, rec = FB4.build_slot(start, split, seed, tid, fam)
                    rec['j'] = j
                    rec['eligible'] = bool(rec['status'] == 'built' and rec['W0'] > A2_W0_GT)
                    if rec['status'] == 'built':
                        sibling_check(bank_root, start, seed, [rec])
                    if e is not None:
                        have[tid] = e; built += 1
                    slots.append(rec)
                    P.log.info(f'[s5_bank] {start} seed{seed} {fam} j{j}: {rec["status"]} el={rec["eligible"]} '
                               f'W0={rec.get("W0")}')
                flush()
        if not slots:
            flush()
        sibling_check(bank_root, start, seed, slots)
    return load_fam(start, seed, bank_root)


def load_fam(start, seed, bank_root):
    """Validated ({family: [eligible entries in draw order]}, record). Never builds."""
    C.require('dense-csrell')
    d = fam_dir(bank_root, start)
    by, side = B.load(d, seed, 's5fa2train', expect={'kind': 's5fam', 'start': start})
    import networkx as nx
    for s in side['slots']:
        if s['status'] == 'built':
            e = by[s['target_id']]
            if (C.w0(e) > A2_W0_GT) != s['eligible'] or e['target_cost'].get('family') != s['family']:
                raise ValueError(f'{d}/seed{seed} t{s["target_id"]}: recorded eligibility / family not reproduced')
            src = P.graph_from_record(s['source']); G = P.graph_from_record(e['graph'])
            if P.edge_sha1(src) != s['source_sha1'] or G.number_of_nodes() != src.number_of_nodes() or \
                    [G.degree(i) for i in range(len(src))] != [src.degree(i) for i in range(len(src))] or not nx.is_connected(G):
                raise ValueError(f'{d}/seed{seed} t{s["target_id"]}: start graph does not keep the source degree sequence')
    sibling_check(bank_root, start, seed, side['slots'])
    summ = summarize_fam(side['slots'], side['rules'])
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    for f in FAM.FAMILIES:
        n_f, md_f = side['rules'][f]
        require_complete(summ[f], sum(x['family'] == f for x in side['slots']), n_f, md_f, f'{d}/seed{seed}/{f}')
    ents = {f: [by[t] for t in summ[f]['eligible_ids']] for f in summ}
    return ents, {'start': start, 'seed': seed, 'summary': summ, 'rules': side['rules'], 's4_found': side['s4_found'],
                  's4_mixed_ids': side['s4_mixed_ids'], 's4_sidecar_digest': side['s4_sidecar_digest'],
                  'sidecar_digest': side['digest'], 'registry_id': side.get('registry_id'),
                  'target_digests': {str(s['target_id']): s['target_digest'] for s in side['slots'] if s['status'] == 'built'}}


# ───────────────────────────── manifests / copies ─────────────────────────────
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bank_files(root, what):
    root = Path(root)
    if what == 'bud':
        pats = ['g0bank_r_mlj_seed*_s5train_dense*.json', 'g0bank_r_mlj_seed*_s5a2train_dense*.json']
        return sorted(f for p in pats for f in root.glob(p))
    if what == 'fam':
        return sorted(f for st in FAM_STARTS for f in (root / st).glob('g0bank_r_mlj_seed*_s5fa2train_dense*.json'))
    if what == 's4a2':
        return sorted(root.glob('g0bank_r_mlj_seed*_s4a2train_dense*.json'))
    if what == 'grid':                                   # results/: every g0bank_r_mlj_s5_grid_<cell>/ s5ca2train bank
        return sorted(root.glob('g0bank_r_mlj_s5_grid_*/g0bank_r_mlj_seed*_s5ca2train_dense*.json'))
    raise ValueError(what)


def validate_files(root, what, seeds=None):
    """Load-validate every bank of `root` (what = bud | fam | s4a2). Returns {seed: summary string}."""
    out = {}
    for f in bank_files(root, what):
        if f.name.endswith(('_s4.json', '_s5.json')):
            continue
        m = re.match(r'g0bank_r_mlj_seed(\d+)_(\w+?)_dense\.json$', f.name); s, sp = int(m.group(1)), m.group(2)
        if seeds is not None and s not in seeds:
            continue
        if what == 'bud':
            ents, rec = load_bud(sp, s, root); out[f'{sp}/{s}'] = f'{len(ents)} eligible / {rec["n_drawn"]} drawn'
        elif what == 's4a2':
            ents, rec = BB4.load(sp, s, root); out[f'{sp}/{s}'] = f'{len(ents)} eligible'
        elif what == 'grid':
            from mlj_stage5 import grid_run as GR
            cell = f.parent.name[len('g0bank_r_mlj_s5_grid_'):]
            ents, rec = GR.load_ca2(cell, s, f.parent); out[f'{cell}/{s}'] = f'{len(ents)} eligible'
        else:
            st = f.parent.name
            ents, rec = load_fam(st, s, f.parent.parent); out[f'{st}/{s}'] = {k: len(v) for k, v in ents.items()}
    return out


def write_manifest(root, what, out, seeds=None):
    files = [f for f in bank_files(root, what) if seeds is None or int(re.search(r'seed(\d+)_', f.name).group(1)) in seeds]
    if not files:
        raise SystemExit(f'manifest: no {what} bank files under {root}')
    val = validate_files(root, what, seeds)
    doc = {'what': what, 'root': str(root), 'files': {str(f.relative_to(root)): sha(f) for f in files},
           'validated': val, 'stage5_source': C.source_digest(), 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
           's5_bank_py_sha256': C.file_digest(__file__)}
    P.atomic_write_text(out, json.dumps(doc, indent=1))
    return doc


def verify_copy(manifest, root=None):
    """sha256 of every listed file in `root` (default: the manifest's root) equals the manifest; then load-validate."""
    doc = json.loads(Path(manifest).read_text()); root = Path(root or doc['root'])
    bad = [n for n, h in doc['files'].items() if not (root / n).exists() or sha(root / n) != h]
    if bad:
        raise SystemExit(f'verify: {len(bad)} file(s) missing or different under {root}: {bad[:4]}')
    val = validate_files(root, doc['what'])
    return {'n_files': len(doc['files']), 'validated': len(val)}


# ───────────────────────────── CLI ─────────────────────────────
def _dev_dir_ok(path):
    return bool(re.search(r'g0bank_r_mlj_s5_(pilot|smoke)[A-Za-z0-9_]*$', Path(path).name))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--split', required=True, choices=['s5train', 's5a2train', 's5fa2train'])
    b.add_argument('--seed', type=int, required=True); b.add_argument('--start', choices=FAM_STARTS)
    b.add_argument('--bank-dir', help=f'bud: default results/{BUD_DIR}; fam: the root (default results/{FAM_DIR})')
    b.add_argument('--s4-bud-dir', default=S4_BUD_DIR); b.add_argument('--s4-fam-root', default='results')
    b.add_argument('--s4-suffix', default=''); b.add_argument('--seed-registry')
    b.add_argument('--n', type=int); b.add_argument('--max-draws', type=int)
    d = sub.add_parser('dev-bench', help='dev seeds: eval/train/a2train/s4train/s4a2train prerequisites')
    d.add_argument('--seed', type=int, required=True); d.add_argument('--bank-dir', required=True)
    d.add_argument('--n-eval', type=int, default=3); d.add_argument('--n-train', type=int, default=2)
    d.add_argument('--n-a2', type=int, default=2); d.add_argument('--n-s4', type=int, default=2)
    f = sub.add_parser('dev-fam', help='dev seeds: Stage 4 s4feval / s4fa2train prerequisites of famb')
    f.add_argument('--seed', type=int, required=True); f.add_argument('--start', required=True, choices=FAM_STARTS)
    f.add_argument('--bank-root', required=True); f.add_argument('--n', type=int, default=1)
    m = sub.add_parser('manifest'); m.add_argument('--what', required=True, choices=['bud', 'fam', 's4a2', 'grid'])
    m.add_argument('--root'); m.add_argument('--out', required=True)
    v = sub.add_parser('verify'); v.add_argument('--manifest', required=True); v.add_argument('--root')
    r = sub.add_parser('ready', help='load-validate one finished bank (local stand-in for a mirrored bank job)')
    r.add_argument('--what', required=True, choices=['bud', 'fam', 'grid', 'a7a2'])
    r.add_argument('--seed', type=int, required=True); r.add_argument('--split'); r.add_argument('--start')
    r.add_argument('--cell'); r.add_argument('--root', default='results')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    fam = (a.cmd == 'build' and a.split == 's5fa2train') or a.cmd == 'dev-fam'
    if a.cmd in ('manifest', 'verify'):
        doc_what = a.what if a.cmd == 'manifest' else json.loads(Path(a.manifest).read_text())['what']
        fam = doc_what in ('fam', 'grid')
    if a.cmd == 'ready':
        fam = a.what in ('fam', 'grid', 'a7a2')
    C.init('dense-csrell' if fam else 'dense', 'one')
    P.setup_logging()
    if a.cmd == 'build':
        dev = a.seed in C.DEV_SEEDS
        bd = a.bank_dir or str(Path(C.BANK_ROOT) / (FAM_DIR if fam else BUD_DIR))
        if dev != _dev_dir_ok(bd):
            raise ValueError('dev seeds build into a g0bank_r_mlj_s5_pilot* / _smoke* directory, and only dev seeds do')
        if not dev and Path(bd).name != (FAM_DIR if fam else BUD_DIR):
            raise ValueError(f'Stage 5 builds non-dev banks only into results/{FAM_DIR if fam else BUD_DIR}')
        if (a.n is not None or a.max_draws is not None or a.s4_suffix) and not dev:
            raise ValueError('--n / --max-draws / --s4-suffix are dev-seed options')
        bad, reg_id = REG.ineligible_for(a.seed_registry, a.split, a.seed, dev)
        if fam:
            if not a.start:
                raise ValueError('s5fa2train needs --start')
            ents, rec = build_fam(a.start, a.seed, bd, a.s4_fam_root, a.s4_suffix, bad, reg_id, a.n, a.max_draws)
            print(f'{a.start} s5fa2train seed {a.seed}: ' + ', '.join(
                f'{f} {len(v)}/{rec["rules"][f][0]} (+{rec["s4_found"][f]} s4)' for f, v in ents.items()))
        else:
            ents, rec = build_bud(a.split, a.seed, bd, a.s4_bud_dir, bad, reg_id, a.n, a.max_draws)
            print(f'{a.split} seed {a.seed}: {len(ents)} eligible / n {rec["rule"]["n"]}; drawn {rec["n_drawn"]}, '
                  f'exhausted={rec["exhausted"]} (registry {reg_id[:12]})')
    elif a.cmd == 'dev-bench':
        if a.seed not in C.DEV_SEEDS or not _dev_dir_ok(a.bank_dir):
            raise ValueError('dev-bench: dev seed and a g0bank_r_mlj_s5_pilot* / _smoke* directory only')
        from mlj.stage1 import a2bank
        P.build_bank(a.seed, 'eval', a.n_eval, a.bank_dir); P.build_bank(a.seed, 'train', a.n_train, a.bank_dir)
        a2bank.build(a.seed, a.bank_dir, a.n_a2, max(4 * a.n_a2 + 4, 12))
        for sp in ('s4train', 's4a2train'):
            BB4.build(sp, a.seed, a.bank_dir, frozenset(), 'none(dev)', a.n_s4, 4 * a.n_s4 + 8)
        print(f'dev-bench seed {a.seed}: done in {a.bank_dir}')
    elif a.cmd == 'dev-fam':
        if a.seed not in C.DEV_SEEDS or not _dev_dir_ok(a.bank_root):
            raise ValueError('dev-fam: dev seed and a g0bank_r_mlj_s5_pilot* / _smoke* root only')
        for sp in ('s4feval', 's4fa2train'):
            FB4.build(a.start, sp, a.seed, a.bank_root, frozenset(), 'none(dev)', a.n, '')
        print(f'dev-fam {a.start} seed {a.seed}: done under {a.bank_root}')
    elif a.cmd == 'manifest':
        root = a.root or {'bud': f'results/{BUD_DIR}', 'fam': f'results/{FAM_DIR}', 's4a2': S4_BUD_DIR, 'grid': 'results'}[a.what]
        doc = write_manifest(root, a.what, a.out)
        print(f'manifest {a.what}: {len(doc["files"])} files, {len(doc["validated"])} banks validated -> {a.out}')
    elif a.cmd == 'ready':
        if a.what == 'bud':
            ents, _ = load_bud(a.split, a.seed, Path(a.root) / BUD_DIR)
        elif a.what == 'fam':
            ents, _ = load_fam(a.start, a.seed, Path(a.root) / FAM_DIR)
        elif a.what == 'grid':
            from mlj_stage5 import grid_run as GR
            ents, _ = GR.load_ca2(a.cell, a.seed, GR.grid_dir(a.cell, a.root))
        else:
            from mlj_stage3 import regimes as RG
            from mlj_stage5 import grid_run as GR
            ents, _ = RG.load_bank(a.cell, 'a7a2train', a.seed, GR.a2_root(a.cell, a.root))
        print(f'ready {a.what} seed {a.seed}: {len(ents) if not isinstance(ents, dict) else sum(map(len, ents.values()))} targets')
    elif a.cmd == 'verify':
        r = verify_copy(a.manifest, a.root)
        print(f'verify: {r["n_files"]} files identical, {r["validated"]} banks validated')
    C.require()


if __name__ == '__main__':
    main()
