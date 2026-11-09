"""End-to-end check of the real-city runner on a synthetic grid 'city'."""
import numpy as np
import pandas as pd

from city_pagerank import analyse_city, distance_m, summarise

LON0, LAT0 = -71.06, 42.36
STEP = 0.001  # degrees, roughly 80-110 m


def grid_city(k=21):
    """k x k two-way grid plus a 3-node one-way trap hanging off the centre."""
    ids = np.arange(k * k).reshape(k, k) + 1000
    xs, ys = np.meshgrid(LON0 + STEP * (np.arange(k) - k // 2), LAT0 + STEP * (np.arange(k) - k // 2))
    nodes = pd.DataFrame({"osmid": ids.ravel(), "x": xs.ravel(), "y": ys.ravel()})
    rows = []
    for i in range(k):
        for j in range(k):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < k and j + dj < k:
                    a, b = ids[i, j], ids[i + di, j + dj]
                    rows += [(a, b), (b, a)]
    centre = ids[k // 2, k // 2]
    trap = [1, 2, 3]
    nodes = pd.concat([nodes, pd.DataFrame({"osmid": trap, "x": LON0 + 0.0003 * np.arange(1, 4),
                                            "y": LAT0 - 0.0004})])
    rows += [(centre, 1), (1, 2), (2, 1), (2, 3), (3, 1)]
    edges = pd.DataFrame(rows, columns=["u", "v"])
    edges["key"], edges["length"], edges["oneway"] = 0, 100.0, False
    return nodes, edges, trap


def test_distance_is_about_right():
    # 0.01 degrees of latitude is about 1.11 km
    assert abs(distance_m([LON0], [LAT0 + 0.01], LON0, LAT0)[0] - 1112) < 5


def test_runner_finds_the_trap():
    nodes, edges, trap = grid_city()
    df = analyse_city(nodes, edges, LON0, LAT0, radius_m=600)
    flagged = set(df.loc[df["hard_trap"], "osmid"])
    assert flagged == set(trap)
    amp = df.set_index("osmid")["amplification"]
    assert amp.loc[trap].min() > amp.drop(trap).max()
    s = summarise(df, "grid")
    assert s["hard_traps"] == 3 and s["nodes_study"] < s["nodes_total"]


def test_dead_ends_are_self_loops_by_default():
    nodes, edges, _ = grid_city()
    stub = pd.DataFrame({"osmid": [7], "x": [LON0 + 0.002], "y": [LAT0 + 0.0015]})
    extra = pd.DataFrame({"u": [nodes["osmid"].iloc[200]], "v": [7], "key": 0, "length": 100.0, "oneway": True})
    nodes, edges = pd.concat([nodes, stub]), pd.concat([edges, extra], ignore_index=True)
    amp = analyse_city(nodes, edges, LON0, LAT0, radius_m=600).set_index("osmid")["amplification"]
    alt = analyse_city(nodes, edges, LON0, LAT0, radius_m=600, dangling="teleport").set_index("osmid")["amplification"]
    assert amp.loc[7] > 1 and alt.loc[7] < 1
