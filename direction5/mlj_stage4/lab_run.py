"""`lab` job wrapper (plan §2.4; review C-10). Outside the producer digest: it produces nothing itself.

The frozen CLI ``mlj/label_contrast.py`` loads the bank with ``P.load_bank`` defaults (build_if_missing=True) and has
no ``--no-build``. This wrapper makes "existing banks are read only" a checked property without touching it:
  1. BEFORE: the eval / train bank files of the seed exist and hold target ids 0..n-1 for the requested numbers of
     targets (so the frozen loader cannot reach its build branch); their sha256 is recorded. A missing entry fails the
     job before the frozen CLI starts.
  2. the frozen CLI runs UNMODIFIED in a child process with exactly the arguments of the plan;
  3. AFTER: the sha256 of every file in the bank directory that existed before is compared, and no new bank file may
     have appeared. A difference fails the job (non-zero exit, so no DONE marker).
A small record ``results/mlj_c2_<tag>_seed<S>_bankcheck.json`` is written on success.

CLI (from direction5):
  python -m mlj_stage4.lab_run --seed S --arm {d0,d1,d2,d0L} [--bank-dir results/g0bank_r_mlj]
  dev / pilot: --tag-suffix _pilot --train-targets 2 --eval-targets 3 --episodes 20 (dev seeds 19100-19109 only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ARMS = {'d0': ['--depth', '0'], 'd1': ['--depth', '1'], 'd2': ['--depth', '2'],
        'd0L': ['--depth', '0', '--rollout-len', '60', '--rollouts', '8']}
DEV = range(19100, 19110)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bank_state(bank_dir):
    return {p.name: sha(p) for p in sorted(Path(bank_dir).glob('g0bank_r_mlj_seed*_*.json'))}


def require_entries(bank_dir, seed, n_eval, n_train):
    """The frozen loader builds when an id in 0..n-1 is missing: refuse to start in that case."""
    for split, n in (('eval', n_eval), ('train', n_train)):
        f = Path(bank_dir) / f'g0bank_r_mlj_seed{seed}_{split}_dense.json'
        if not f.exists():
            raise SystemExit(f'lab_run: {f} missing — the frozen CLI would build a bank; refusing to start')
        have = {e['target_id'] for e in json.loads(f.read_text())['entries']}
        miss = [i for i in range(n) if i not in have]
        if miss:
            raise SystemExit(f'lab_run: {f.name} lacks target ids {miss[:5]} — the frozen CLI would build; refusing')


def command(a):
    tag = f'r_mlj_s4_lab_{a.arm}{a.tag_suffix}'
    return tag, [sys.executable, '-m', 'mlj.label_contrast', '--seed', str(a.seed), '--tag', tag, *ARMS[a.arm],
                 '--oracle', 'dense', '--train-targets', str(a.train_targets), '--eval-targets', str(a.eval_targets),
                 '--episodes', str(a.episodes), '--T', str(a.T), '--bank-dir', a.bank_dir]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--arm', required=True, choices=sorted(ARMS))
    ap.add_argument('--bank-dir', default='results/g0bank_r_mlj'); ap.add_argument('--tag-suffix', default='')
    ap.add_argument('--train-targets', type=int, default=12); ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--episodes', type=int, default=300); ap.add_argument('--T', type=int, default=60)
    ap.add_argument('--results-dir', default='results')
    a = ap.parse_args(argv)
    dev = a.seed in DEV
    if dev != ('_pilot' in a.tag_suffix or '_smoke' in a.tag_suffix):
        raise SystemExit('lab_run: dev seeds run with --tag-suffix _pilot / _smoke, and only dev seeds do')
    if not dev and (a.train_targets, a.eval_targets, a.episodes, a.T, a.tag_suffix) != (12, 20, 300, 60, ''):
        raise SystemExit('lab_run: the lab recipe is fixed outside dev runs')
    require_entries(a.bank_dir, a.seed, a.eval_targets, a.train_targets)
    before = bank_state(a.bank_dir)
    tag, cmd = command(a)
    r = subprocess.run(cmd)
    after = bank_state(a.bank_dir)
    changed = sorted(k for k in before if after.get(k) != before[k]); new = sorted(set(after) - set(before))
    if changed or new:
        raise SystemExit(f'lab_run: bank directory changed during the run (changed {changed[:3]}, new {new[:3]})')
    if r.returncode != 0:
        return r.returncode
    out = Path(a.results_dir) / f'mlj_c2_{tag}_seed{a.seed}_bankcheck.json'
    out.write_text(json.dumps({'seed': a.seed, 'arm': a.arm, 'command': cmd[1:], 'bank_dir': a.bank_dir,
                               'bank_files_unchanged': len(before), 'lab_run_py_sha256': sha(__file__),
                               'bank_sha256': {k: v for k, v in before.items() if f'_seed{a.seed}_' in k}}, indent=1))
    print(f'lab_run: {tag} seed {a.seed} done; {len(before)} bank files unchanged')
    return 0


if __name__ == '__main__':
    sys.exit(main())
