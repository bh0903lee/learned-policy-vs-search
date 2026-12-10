"""T-retraining (TR) cells, output names and job specifications: the single source for queue, registry, abcheck,
analysis and smoke (plan `journal_MLJ/실험계획_Tretrain_1113.md`, section "개정 1113").

Stdlib only (imported by queue.py / deploy_check paths before torch is available).

Learners (core grid; nominal training episode length T in {60, 120, 240}):
  dagger_tight  A2 online DAgger, tight expert (stop u=0.1), teacher-call budget fixed      T 60 / 120 / 240
  bc_tight      A2 BC, tight expert (stop u=0.1), teacher-call budget fixed                 T 60 / 240
  reinforce     B1 REINFORCE (runner -> R.train -> TB.train_band), 300 episodes fixed       T 60 / 240
  bc            B1 common-setting BC (expert stops at u=1.0), 1 expert rollout / target     T 60 / 120 / 240
References: random, W-greedy K6 (Stage 1 horizon bundles, eval T=240).
T=60 learners reuse the Stage 1 checkpoints (A2: evaluated anew at eval T=240; B1 BC: the Stage 1 horizon bundle).
Value_PE is not an arm: its training does not use T (identity check, 20 seeds, eval T=1, never analysed).
Conditional: dagger_tight_fixep (T=240, quota and budget x4 -> about the T=60 episode / round counts), own gate.

Two specs: 'main' (seeds 0-19, results/, Stage 1 artifacts) and 'smoke' (dev seeds, temp dir, T <= 10, run locally).
"""
from __future__ import annotations

import dataclasses
import math
import shlex

ENV = 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1'
PY = "'$PY'"
GATE_AB, GATE_MAIN, GATE_FIXEP = 'R_GATE_TR_AB', 'R_GATE_TR', 'R_GATE_TR_FIXEP'
GATES = (GATE_AB, GATE_MAIN, GATE_FIXEP)
PRIO_AB, PRIO_MAIN, PRIO_FIXEP = 0, 6, 6
NOMINAL = (60, 120, 240)
LEARNERS = ('dagger_tight', 'bc_tight', 'reinforce', 'bc')
TRAIN_TS = {'dagger_tight': (60, 120, 240), 'bc_tight': (60, 240), 'reinforce': (60, 240), 'bc': (60, 120, 240)}
FAMILY = {'dagger_tight': 'a2', 'bc_tight': 'a2', 'reinforce': 'b1', 'bc': 'b1', 'dagger_tight_fixep': 'a2',
          'value_fiedler': 'b1'}
METHOD = {'dagger_tight': 'dagger', 'bc_tight': 'bc', 'reinforce': 'reinforce', 'bc': 'bc', 'dagger_tight_fixep': 'dagger'}
LABEL = {'dagger_tight': 'dagger-tight', 'bc_tight': 'bc-tight', 'reinforce': 'reinforce', 'bc': 'bc',
         'dagger_tight_fixep': 'dagger-tight'}
REFERENCES = ('random', 'wgreedy')
REF_METHOD = {'random': 'random', 'wgreedy': 'greedy'}
REF_LABEL = {'random': 'random', 'wgreedy': 'greedy-W-K6'}
FIXEP_FACTOR = 4                               # quota / budget multiplier of the conditional fixed-episode arm


@dataclasses.dataclass(frozen=True)
class Spec:
    name: str
    seeds: tuple
    root: str            # TR output prefix root (relative to direction5, or absolute for smoke)
    s1: str              # Stage 1 prefix root (baselines)
    bank_dir: str
    done_dir: str        # where R_tr_*.DONE go (relative to direction5 for main)
    tag: str             # runner / a2bank tag (must start with r_mlj_s1_)
    T: dict              # nominal -> actual training episode length
    eval_T: int
    value_eval_T: int
    train_targets: int
    eval_targets: int
    quota: int
    episodes: int
    updates: int
    value_rollout_len: int
    smoke: bool

    @property
    def teacher_budget(self):
        return self.quota * self.train_targets

    @property
    def prefixes(self):
        return tuple(self.T[t] for t in NOMINAL)


def main_spec():
    return Spec(name='main', seeds=tuple(range(20)), root='results/mlj_tr_r_mlj_tr', s1='results/mlj_s1_r_mlj_s1',
                bank_dir='results/g0bank_r_mlj', done_dir='results', tag='r_mlj_s1_tr',
                T={60: 60, 120: 120, 240: 240}, eval_T=240, value_eval_T=1, train_targets=12, eval_targets=20,
                quota=10000, episodes=300, updates=300, value_rollout_len=10, smoke=False)


def smoke_spec(tmp):
    tmp = str(tmp).rstrip('/')
    return Spec(name='smoke', seeds=(9000, 9001), root=f'{tmp}/mlj_tr_r_mlj_s1_smoke_tr',
                s1=f'{tmp}/mlj_s1_r_mlj_s1_smoke_s1', bank_dir=f'{tmp}/bank', done_dir=tmp, tag='r_mlj_s1_smoke_tr',
                T={60: 4, 120: 6, 240: 8}, eval_T=10, value_eval_T=1, train_targets=2, eval_targets=2,
                quota=40, episodes=3, updates=5, value_rollout_len=2, smoke=True)


def get_spec(name='main', smoke_dir=None):
    if name == 'main':
        return main_spec()
    if name == 'smoke':
        if not smoke_dir:
            raise ValueError('smoke spec requires --smoke-dir')
        return smoke_spec(smoke_dir)
    raise ValueError(f'unknown spec {name}')


# ───────────────────────────── output names ─────────────────────────────
def a2train_prefix(spec, learner, T, seed, ab=False):
    """A2 training bundle. Nominal T=60 (not AB) is the Stage 1 bundle."""
    if T == 60 and not ab and learner != 'dagger_tight_fixep':
        return f'{spec.s1}_a2train_{learner}_seed{seed}'
    tl = 'T240fixep' if learner == 'dagger_tight_fixep' else f'T{T}'
    base = 'dagger_tight' if learner == 'dagger_tight_fixep' else learner
    return f'{spec.root}_{"ab_" if ab else ""}a2train_{base}_{tl}_seed{seed}'


def eval_prefix(spec, learner, T, seed, ab=False):
    """Evaluated bundle at eval T (= spec.eval_T) for a learner / nominal T. B1 BC T=60 is the Stage 1 horizon bundle."""
    if learner == 'bc' and T == 60 and not ab:
        return f'{spec.s1}_horizon_bc_seed{seed}'
    if learner in ('reinforce', 'bc') and (T != 60 or ab):
        return f'{spec.root}_{"ab_" if ab else ""}b1_{learner}_T{T}_seed{seed}'
    if learner == 'dagger_tight_fixep':
        return f'{spec.root}_eval_dagger_tight_T240fixep_seed{seed}'
    return f'{spec.root}_{"ab_" if ab else ""}eval_{learner}_T{T}_seed{seed}'


def ref_prefix(spec, ref, seed):
    return f'{spec.s1}_horizon_{REF_METHOD[ref]}_seed{seed}'


def s1_checkpoint(spec, learner, seed):
    """Stage 1 (train T=60) checkpoint of a learner."""
    if FAMILY[learner] == 'a2':
        return f'{spec.s1}_a2train_{learner}_seed{seed}_model.pt'
    return f'{spec.s1}_b1_{learner}_seed{seed}_model.pt'


def s1_eval_T60(spec, learner, seed):
    """Stage 1 evaluation at eval T=60 of the T=60 model (AB prefix reference)."""
    if FAMILY[learner] == 'a2':
        return f'{spec.s1}_a2eval_{learner}_seed{seed}'
    return f'{spec.s1}_b1_{learner}_seed{seed}'


def checkpoint_for(spec, learner, T, seed, ab=False):
    """Checkpoint that the evaluated bundle of (learner, T) must reference."""
    fam = FAMILY[learner]
    if fam == 'a2':
        if T == 60 and not ab and learner != 'dagger_tight_fixep':
            return s1_checkpoint(spec, learner, seed)
        return a2train_prefix(spec, learner, T, seed, ab) + '_model.pt'
    if T == 60 and not ab:
        return s1_checkpoint(spec, learner, seed)
    return eval_prefix(spec, learner, T, seed, ab) + '_model.pt'


def value_ab_prefix(spec, seed):
    return f'{spec.root}_ab_value_T240L{spec.value_rollout_len}_seed{seed}'


def abcheck_path(spec):
    return f'{spec.root}_abcheck.json'


def registry_path(spec, fixep=False):
    return f'{spec.root}_registry{"_fixep" if fixep else ""}.json'


def analysis_prefix(spec, fixep=False):
    return f'{spec.root}_analysis{"_fixep" if fixep else ""}'


# ───────────────────────────── commands ─────────────────────────────
def _cd(spec):
    return 'cd direction5 && ' + ENV + ' ' + PY


def _done(spec, jid):
    return f'{spec.done_dir}/{jid}.DONE'


def done_file(spec, jid):
    return f'direction5/{spec.done_dir}/{jid}.DONE' if not spec.smoke else f'{spec.done_dir}/{jid}.DONE'


def _q(x):
    return shlex.quote(str(x))


def imitation_cmd(spec, learner, T, seed, ab=False):
    method = METHOD[learner]
    factor = FIXEP_FACTOR if learner == 'dagger_tight_fixep' else 1
    actual_T = spec.T[T]
    quota = spec.quota * factor
    args = ['-m', 'mlj.stage1.imitation', '--seed', seed, '--method', method, '--stop-band', '0.1',
            '--train-targets', spec.train_targets, '--train-T', actual_T, '--quota', quota,
            '--teacher-budget', quota * spec.train_targets, '--updates', spec.updates, '--batch-size', 32,
            '--bank-dir', spec.bank_dir, '--out-prefix', a2train_prefix(spec, learner, T, seed, ab)]
    if spec.smoke:
        args.append('--smoke')
    return ' '.join(_q(a) for a in args)


def runner_cmd(spec, learner_or_ref, T, seed, *, kind, checkpoint=None, out_prefix, eval_T=None, method=None,
               value_rollout_len=None):
    method = method or METHOD.get(learner_or_ref, REF_METHOD.get(learner_or_ref))
    actual_T = spec.T[T] if T in spec.T else T
    args = ['-m', 'mlj.stage1.runner', '--seed', seed, '--method', method, '--tag', spec.tag, '--out-prefix', out_prefix,
            '--kind', kind, '--bank-dir', spec.bank_dir, '--no-build', '--train-T', actual_T,
            '--eval-T', spec.eval_T if eval_T is None else eval_T, '--train-targets', spec.train_targets,
            '--eval-targets', spec.eval_targets, '--episodes', spec.episodes, '--K', 6, '--score', 'W']
    if value_rollout_len is not None:
        args += ['--value-rollout-len', value_rollout_len]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if spec.smoke:
        args.append('--smoke')
    return ' '.join(_q(a) for a in args)


def tr_cmd(spec, module, *extra):
    args = ['-m', f'mlj_tretrain.{module}', '--spec', spec.name]
    if spec.smoke:
        args += ['--smoke-dir', spec.done_dir]
    return ' '.join(_q(a) for a in list(args) + list(extra))


# ───────────────────────────── runtime estimates (raw CPU-h, rtxnode0) ─────────────────────────────
# Stage 1 measurements (rtxnode0, seed means): A2 training 11.2-11.6 ks (teacher 120k + student-state ~15k dense calls,
# independent of T under the fixed budget); A2 evaluation at T=60 103 s; policy evaluation at T=240 406 s (B1 BC
# horizon); B1 BC training 97 s (max 143 s; 1,156 calls mean, max 1,704); REINFORCE training 1.37 ks (16,317 calls,
# about 54 steps per episode -> about 4x at T=240 with 300 episodes); value_fiedler training 0.95 ks (max 1.10 ks).
EST_H = {
    'a2train': 11.6e3 / 3600, 'a2train_fixep': FIXEP_FACTOR * 11.6e3 / 3600, 'eval240': 0.41e3 / 3600,
    'b1_bc': (0.25e3 + 0.41e3) / 3600, 'b1_reinforce_T240': (4 * 1.37e3 + 0.41e3) / 3600,
    'b1_reinforce_T60': (1.37e3 + 0.41e3) / 3600, 'value_identity': 1.1e3 / 3600 + 0.01,
    'abcheck': 0.3, 'registry': 0.3, 'analysis': 0.8, 'unittest': 0.1,
}


def timeout_h(est):
    return max(2, math.ceil(1.5 * est))


def retries_for(est):
    return 1 if est < 6.0 else 0
