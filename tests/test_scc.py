import numpy as np

import toy_graph as toy
from scc import can_reach, hard_traps, strong_components

SRC, DST = toy.edges()


def test_toy_scc_structure():
    labels, sizes = strong_components(toy.N, SRC, DST)
    assert len(set(labels[toy.CORE])) == 1 and sizes[0] == 8
    assert len(set(labels[toy.TRAP])) == 1 and sizes[8] == 3
    assert sizes[11] == 1


def test_toy_hard_traps_are_trap_and_dead_end():
    out = hard_traps(toy.N, SRC, DST)
    assert np.flatnonzero(out["hard_trap"]).tolist() == toy.TRAP + toy.DEAD_END


def test_study_area_mask_filters_hard_traps():
    study = np.zeros(toy.N, dtype=bool)
    study[toy.TRAP] = True  # pretend the dead end lies in the outer buffer
    out = hard_traps(toy.N, SRC, DST, in_study_area=study)
    assert np.flatnonzero(out["hard_trap"]).tolist() == toy.TRAP


def test_can_reach_simple_chain():
    # 0 -> 1 -> 2, 3 -> 2, 4 isolated
    mask = can_reach(5, [0, 1, 3], [1, 2, 2], targets=[2])
    assert mask.tolist() == [True, True, True, True, False]
