import numpy as np
import pandas as pd
import pytest

from evaluate import paired, per_city_auc, summarise, verdict
from train import BASELINE_NAMES, BEST_SINGLE, DETECTORS, MAIN_MODEL, MODELS


def _scores():
    """Two held-out cities, 4 nodes each. Every detector scores y exactly except
    'low degree', which ranks city b backwards."""
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    d = pd.DataFrame({"fold": [0] * 4 + [1] * 4, "stem": ["a"] * 4 + ["b"] * 4,
                      "osmid": range(8), "y": y, "hard_trap": False})
    for k in DETECTORS:
        d[f"score_{k}"] = y.astype(float)
        d[f"pred_{k}"] = y
    d.loc[d["stem"] == "b", "score_low degree"] = -y[4:]
    # predictions for F1: flag nodes 0, 1, 4  ->  TP = 2 (nodes 0, 4), flagged 3, positives 3
    d[f"pred_{MAIN_MODEL}"] = [1, 1, 0, 0, 1, 0, 0, 0]
    return d


def test_per_city_auc_each_city_once():
    pc = per_city_auc(_scores(), "trap-like 5%")
    assert len(pc) == 2 * len(DETECTORS)
    low = pc[pc["detector"] == "low degree"].set_index("stem")["auc"]
    assert low["a"] == 1.0 and low["b"] == 0.0


def test_summarise_f1_by_hand():
    s = _scores()
    summ = summarise(s, per_city_auc(s, "trap-like 5%"), "trap-like 5%").set_index("detector")
    row = summ.loc[MAIN_MODEL]
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["f1"] == pytest.approx(2 * 2 / (3 + 3))
    assert row["kind"] == "model" and summ.loc["low out-degree", "kind"] == "baseline"
    assert summ.loc["low degree", "macro_auc"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert summ.loc[BEST_SINGLE, "kind"] == "baseline"
    # AP per city, then averaged: perfect ranking -> 1 in both cities
    assert summ.loc[MAIN_MODEL, "macro_ap"] == pytest.approx(1.0)
    # low degree: city a perfect (AP 1); city b reversed, its 2 positives tied last and
    # flagged together with everything: precision 2/4 at full recall, AP 0.5
    assert summ.loc["low degree", "macro_ap"] == pytest.approx((1.0 + 0.5) / 2)


def test_paired_differences_by_city():
    pc = pd.DataFrame({
        "label": "L", "stem": ["a", "b", "a", "b"],
        "detector": [MAIN_MODEL, MAIN_MODEL, "low out-degree", "low out-degree"],
        "auc": [0.9, 0.8, 0.7, 0.8]})
    p = paired(pc).set_index(["model", "baseline"]).loc[(MAIN_MODEL, "low out-degree")]
    assert p["mean_auc_diff"] == pytest.approx(0.1)
    assert (p["wins"], p["ties"], p["losses"]) == (1, 1, 0)


def _verdict_inputs(lo_auc, diff_lo):
    summ = pd.DataFrame([{"label": "trap-like 5%", "detector": MAIN_MODEL, "macro_auc": 0.8,
                          "macro_auc_lo": lo_auc, "macro_auc_hi": 0.85}])
    pairs = pd.DataFrame([{"label": "trap-like 5%", "model": MAIN_MODEL, "baseline": b,
                           "mean_auc_diff": 0.02, "diff_lo": diff_lo, "diff_hi": 0.04}
                          for b in BASELINE_NAMES])
    return summ, pairs


def test_verdict_supported_only_if_beats_out_degree_and_chance():
    assert verdict(*_verdict_inputs(lo_auc=0.75, diff_lo=0.01))["h3_supported"].item()
    assert not verdict(*_verdict_inputs(lo_auc=0.75, diff_lo=-0.01))["h3_supported"].item()
    assert not verdict(*_verdict_inputs(lo_auc=0.45, diff_lo=0.01))["h3_supported"].item()


def test_verdict_marks_the_main_label():
    v = verdict(*_verdict_inputs(0.75, 0.01))
    assert v["role"].item() == "main (chosen before results)"
    assert set(MODELS) >= {MAIN_MODEL}


def test_figure_is_written(tmp_path):
    from evaluate import figure
    s = _scores()
    pc = per_city_auc(s, "trap-like 5%")
    out = tmp_path / "h3_auc.png"
    figure(summarise(s, pc, "trap-like 5%"), pc, "trap-like 5%", out)
    assert out.exists() and out.stat().st_size > 10_000


def test_breakdown_splits_positives_by_kind():
    from evaluate import breakdown
    s = _scores()
    s.loc[0, "hard_trap"] = True                      # node 0 (a positive in city a) is a hard trap
    s.loc[0, f"score_{MAIN_MODEL}"] = -5.0            # ...and the SVM ranks it last
    dist = pd.Series(np.r_[[500.0] * 4, [2800.0] * 4], index=s.index)
    b = breakdown(s, "trap-like 5%", dist).set_index(["subset", "detector"])
    # hard traps vs all negatives: only city a has one; the SVM puts it below all 3 negatives
    assert b.loc[("hard traps", MAIN_MODEL), "macro_auc"] == 0.0
    assert b.loc[("hard traps", MAIN_MODEL), "cities"] == 1
    # detour-only positives: node 4 and 5 in city b (node 0 is excluded as a hard trap)
    assert b.loc[("detour only", MAIN_MODEL), "positives"] == 2
    # distance bands: city a lies in the 0-1.5 km band, city b in 2.5-3 km
    assert b.loc[("0-1.5 km from centre", MAIN_MODEL), "cities"] == 1
    assert b.loc[("2.5-3 km from centre", MAIN_MODEL), "positive_rate"] == pytest.approx(0.5)


def test_win_note_separates_near_ties():
    from evaluate import win_note
    diff = pd.Series({"a_x": 0.05, "raleigh_nc": 0.0008, "c_z": 0.02})
    note = win_note(diff, {"raleigh_nc": "Raleigh"})
    assert note.splitlines()[0] == "SVM clearly better in 2 of 3 cities"
    assert "1 near-tie: Raleigh (+0.001)" in note


def test_win_note_plain_when_every_city_is_clear():
    from evaluate import win_note
    note = win_note(pd.Series({"a": 0.05, "b": 0.03}))
    assert note.splitlines()[0] == "SVM better in 2 of 2 cities"
    assert "near-tie" not in note


def test_win_note_counts_losses():
    from evaluate import win_note
    note = win_note(pd.Series({"a": 0.05, "b": -0.03, "c": 0.001}))
    assert note.splitlines()[0] == "SVM clearly better in 1 of 3 cities, worse in 1"
    assert "1 near-tie: c (+0.001)" in note
