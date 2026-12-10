"""Run the unmodified mlj_stage5x.replay CLI with the bundle-link validator completed for Stage 5 kinds (11-29;
journal_MLJ/stage5_pilot_fix_1127.md §20).

mlj_stage5x.common.validate_any sends every bundle that is not mlj_s5x_* to the Stage 4 -> Stage 1 chain, which does
not know the Stage 5 kinds (mlj_s5_*): a replay whose --arm-bundle is a Stage 5 sat arm (D8, D16) computes its result
and then raises ValueError('mlj_s5_arm') while validating the linked input. This launcher routes mlj_s5_* to
mlj_stage5.common.validate_any (the Stage 5 schema / source digest / fingerprint check, which itself recurses into its
own links and hands non-Stage-5 kinds to Stage 4) and leaves every other kind on the original path; then it calls
mlj_stage5x.replay.main with the same arguments.

No producer file is changed: the Stage 5x and Stage 5 source digests are checked below and stay the values every
other Stage 5x / Stage 5 output carries, so the replay bundles written here are of the same form and provenance as the
D4 / 1x replays. Usage: python -m mlj_stage5xr.replay_s5arm <the mlj_stage5x.replay arguments, unchanged>.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mlj_stage5 import common as C5
from mlj_stage5x import common as CX

EXPECT_S5X = '862b3fe8d1d305944eff6147be9a0d8e788261a2b9ecaf01a41191a6b6f0f12e'
EXPECT_S5 = 'bbd5ee30a222bced53ee1a2ebecee5705387580e907a79b78157ebc80902c2a0'

_ORIGINAL = CX.validate_any


def validate_any(path, _seen=None):
    kind = json.loads(Path(path).read_text()).get('kind', '')
    if kind.startswith('mlj_s5_'):
        return C5.validate_any(path, _seen)
    return _ORIGINAL(path, _seen)


def install():
    if CX.source_digest() != EXPECT_S5X or C5.source_digest() != EXPECT_S5:
        raise SystemExit(f'producer digest mismatch: stage5x {CX.source_digest()[:12]} stage5 {C5.source_digest()[:12]}')
    CX.validate_any = validate_any   # validate_bundle resolves validate_any as a module global of mlj_stage5x.common


def main(argv=None):
    install()
    from mlj_stage5x import replay
    return replay.main(argv if argv is not None else sys.argv[1:])


if __name__ == '__main__':
    sys.exit(main())
