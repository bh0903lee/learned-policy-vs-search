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
    CX.validate_any = validate_any


def main(argv=None):
    install()
    from mlj_stage5x import replay
    return replay.main(argv if argv is not None else sys.argv[1:])


if __name__ == '__main__':
    sys.exit(main())
