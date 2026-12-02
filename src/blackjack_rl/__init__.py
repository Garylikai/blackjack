"""Shared blackjack simulator, reinforcement learning methods, and analysis."""

import sys

# CPython 3.12.9 fixes ZIP member seeking used when SB3 reloads PyTorch models.
if not (3, 12, 9) <= sys.version_info[:3] < (3, 13, 0):
    raise RuntimeError(
        "blackjack requires Python >=3.12.9,<3.13. Earlier Python 3.12 patches "
        "can fail when reloading SB3 model archives. Recreate the environment "
        "with a supported Python patch before running the study."
    )
