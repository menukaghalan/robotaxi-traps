import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trap_tags import case_roles  # noqa: E402


def case(**kw):
    base = {"hard_trap_nodes": "3", "enterable": "True", "has_sink": "True", "end_type": "dead end",
            "end_node_ids": "", "node_ids": "1 2 3"}
    return pd.Series({**base, **kw})


def test_isolated_fragment_when_no_way_in():
    assert case_roles(case(enterable="False", has_sink="False")) == (0, 0, 3)


def test_all_feeders_when_sink_outside_study_area():
    assert case_roles(case(has_sink="False")) == (0, 3, 0)


def test_dead_end_sinks_are_the_end_nodes_inside_the_case():
    # end node 9 lies outside the study area, so only node 3 is a sink here
    assert case_roles(case(end_node_ids="3 9")) == (1, 2, 0)


def test_enterable_closed_loop_is_all_sink():
    assert case_roles(case(end_type="closed loop", hard_trap_nodes="2", node_ids="1 2")) == (2, 0, 0)
