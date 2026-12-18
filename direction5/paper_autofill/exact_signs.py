import numpy as np
from mlj_stage4 import reanalysis as _RA

TIE = 1e-9
_orig = _RA.effect


def effect(per_seed_values, idx=None):
    out = _orig(per_seed_values, idx)
    v = np.asarray(per_seed_values, float)
    out['n_pos'] = int((v > TIE).sum())
    out['n_tie'] = int((np.abs(v) <= TIE).sum())
    out['n_neg'] = int((v < -TIE).sum())
    return out


if not getattr(_RA.effect, '_exact_signs', False):
    effect._exact_signs = True
    _RA.effect = effect
