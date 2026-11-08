"""The 12-node validation graph: a tiny "downtown" with a spider trap and a dead end.

    Core (0-7)    an 8-intersection ring with two cross streets, all two-way.
                  Strongly connected: from any core node you can reach any other.
    Trap (8-10)   entered by the one-way street 5 -> 8. Inside: 8 <-> 9 two-way,
                  then one-way 9 -> 10 -> 8. No street leads back out.
                  This is a spider trap: a random walker that enters never leaves.
    Dead end (11) the one-way stub 3 -> 11 with no way out at all.
                  Like a street cut off at the edge of the downloaded map.

Expected behaviour (checked in tests/test_pagerank.py):
    * d = 1 (no teleport): the trap ends up with all the rank.
    * d = 0.85: the trap still holds more rank than its size alone would give it.
    * amplification A = PR(0.99) / PR(0.85) is > 1 only for the trap nodes.
"""
from __future__ import annotations

import numpy as np

N = 12

TWO_WAY = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0),  # ring
           (0, 4), (2, 6),                                                  # cross streets
           (8, 9)]                                                          # inside the trap
ONE_WAY = [(5, 8),            # the way into the trap
           (9, 10), (10, 8),  # one-way loop inside the trap
           (3, 11)]           # the dead-end stub

CORE = list(range(8))
TRAP = [8, 9, 10]
DEAD_END = [11]

ROLE = {**{v: "core" for v in CORE}, **{v: "trap" for v in TRAP}, **{v: "dead end" for v in DEAD_END}}

# Fixed drawing positions (x, y) for figures.
POS = {0: (0, 2), 1: (1, 3), 2: (2, 3), 3: (3, 2), 4: (3, 1), 5: (2, 0), 6: (1, 0), 7: (0, 1),
       8: (2.6, -1.1), 9: (3.6, -1.6), 10: (2.4, -2.2), 11: (4.3, 2.6)}


def edges() -> tuple[np.ndarray, np.ndarray]:
    """Return (src, dst) arrays; each two-way street becomes two directed edges."""
    pairs = [(u, v) for u, v in TWO_WAY] + [(v, u) for u, v in TWO_WAY] + ONE_WAY
    src, dst = zip(*pairs)
    return np.array(src), np.array(dst)
