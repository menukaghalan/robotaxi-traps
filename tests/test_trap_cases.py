import pandas as pd

from city_pagerank import analyse_city
from test_city_pagerank import LAT0, LON0, grid_city
from trap_cases import box_edge_gap_m, find_cases, write_worksheet


def city_with_two_cases():
    nodes, edges, trap = grid_city()  # closed loop 1-2-3 hanging off the centre
    stub = pd.DataFrame({"osmid": [7], "x": [LON0 + 0.002], "y": [LAT0 + 0.0015]})
    extra = pd.DataFrame({"u": [nodes["osmid"].iloc[200]], "v": [7], "key": 0, "length": 100.0, "oneway": True})
    return pd.concat([nodes, stub]), pd.concat([edges, extra], ignore_index=True), trap


def test_cases_group_connected_traps_and_name_their_ends():
    nodes, edges, trap = city_with_two_cases()
    df = analyse_city(nodes, edges, LON0, LAT0, radius_m=600)
    cases = find_cases(df, edges, LON0, LAT0)
    assert sorted(c["end_type"] for c in cases) == ["closed loop", "dead end"]
    assert sum(c["n_hard_trap_nodes"] for c in cases) == 4
    loop = next(c for c in cases if c["end_type"] == "closed loop")
    assert set(map(int, loop["node_ids"].split())) == set(trap)
    assert [c["case_id"] for c in cases] == list(range(1, len(cases) + 1))


def test_box_edge_gap():
    # 0.01 degrees of latitude north of centre is about 1112 m from the centre
    assert abs(box_edge_gap_m([LON0], [LAT0 + 0.01], LON0, LAT0, 4000.0)[0] - 2888) < 5


def test_rerun_keeps_hand_entered_tags(tmp_path):
    path = tmp_path / "sheet.csv"
    rows = [{"stem": "a", "node_ids": "1 2"}, {"stem": "b", "node_ids": "3"}]
    first = write_worksheet(rows, path)
    first.loc[0, "tag"] = "map error"
    first.loc[0, "notes"] = "OSM gap"
    first.to_csv(path, index=False, encoding="utf-8-sig")
    again = write_worksheet(rows, path)
    assert again.loc[0, "tag"] == "map error" and again.loc[0, "notes"] == "OSM gap"
    assert again.loc[1, "tag"] == ""
