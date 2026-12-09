"""H3 evaluation: do the streaming models beat the degree baselines on unseen cities?

Run src/train.py first, then:
    python src/evaluate.py
    python src/evaluate.py --final-weights   the first run (train.py --final-weights):
                                             same tables with a _final_weights suffix
        -> outputs/tables/h3_results.csv    per label x detector: macro AUC (+ CI), macro
                                            average precision, pooled AUC / AP, and
                                            precision / recall / F1 at the training-chosen cut
           outputs/tables/h3_city_auc.csv   AUC and AP of every detector in every held-out city
           outputs/tables/h3_paired.csv     each model vs each baseline, paired by city
           outputs/tables/h3_verdict.csv    the H3 decision per label
           outputs/tables/h3_weights.csv    linear SVM weights (5% label), mean over folds
           outputs/tables/h3_breakdown.csv  5% label: which positives each detector finds
                                            (hard traps vs detour-only) and results by
                                            distance from the city centre
           outputs/figures/h3_auc.png

Scored exactly like H2 (src/detection.py), so the two can sit side by side:
AUC per held-out city, averaged over the 50 cities ("macro AUC"), with a
bootstrap CI that resamples whole cities. Average precision is also taken per
city and averaged ("macro AP"): pooled numbers mix scores from five fold
models on different scales and cities with different shares of positives, so
they are kept only as a secondary, clearly named column.

H3 decision (fixed before seeing results): for the 5% label, H3 is supported
if the linear SVM beats chance (macro-AUC CI above 0.5) AND beats the low
out-degree baseline (CI of the paired per-city AUC difference above 0). The
1% and 10% labels are reported the same way, as checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from cities import load_cities
from detection import average_precision, bootstrap_mean_ci, roc_auc
from features import FEATURES
from pagerank_figures import INK, INK2, ROLE_COLOR, SURFACE  # shared style and palette
from train import BASELINE_NAMES, BEST_SINGLE, DETECTORS, MAIN_MODEL, MODELS, PCTS

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data" / "h3"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
MAIN_PCT = 5
MAIN_BASELINE = "low out-degree"
MODEL_COLOR, BASELINE_COLOR = ROLE_COLOR["core"], "#9a9890"  # blue = our models, grey = baselines (as in H1)
NEAR_TIE = 0.005  # a per-city AUC gap smaller than this is reported as a near-tie, not a win


def label_name(pct) -> str:
    return f"trap-like {pct}%"


def per_city_auc(scores: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for (fold, stem), g in scores.groupby(["fold", "stem"], sort=False):
        y = g["y"].to_numpy()
        for k in DETECTORS:
            s = g[f"score_{k}"].to_numpy()
            rows.append({"label": label, "detector": k, "fold": fold, "stem": stem,
                         "positives": int(y.sum()), "nodes": len(y),
                         "auc": roc_auc(y, s), "ap": average_precision(y, s)})
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame, per_city: pd.DataFrame, label: str) -> pd.DataFrame:
    y = scores["y"].to_numpy().astype(bool)
    rows = []
    for k in DETECTORS:
        s = scores[f"score_{k}"].to_numpy()
        pred = scores[f"pred_{k}"].to_numpy().astype(bool)
        pc = per_city[per_city["detector"] == k]
        mean, lo, hi = bootstrap_mean_ci(pc["auc"])
        has_pos = pc["positives"] > 0
        macro_ap = float(pc.loc[has_pos, "ap"].mean())
        macro_prev = float((pc.loc[has_pos, "positives"] / pc.loc[has_pos, "nodes"]).mean())
        tp, flagged = int((pred & y).sum()), int(pred.sum())
        rows.append({
            "label": label, "detector": k, "kind": "model" if k in MODELS else "baseline",
            "positives": int(y.sum()), "nodes": len(y), "prevalence": float(y.mean()),
            "cities": int(pc["auc"].notna().sum()),
            "macro_auc": mean, "macro_auc_lo": lo, "macro_auc_hi": hi,
            "macro_ap": macro_ap, "macro_ap_lift": macro_ap / macro_prev,
            "pooled_auc": roc_auc(y, s), "pooled_ap": average_precision(y, s),
            "flagged": flagged,
            "precision": tp / flagged if flagged else np.nan,
            "recall": tp / y.sum(),
            "f1": 2 * tp / (flagged + y.sum()),
        })
    return pd.DataFrame(rows)


def paired(per_city: pd.DataFrame) -> pd.DataFrame:
    """Every model vs every baseline, paired by city: AUC difference, CI, Wilcoxon."""
    wide = per_city.pivot_table(index=["label", "stem"], columns="detector", values="auc")
    rows = []
    for label, g in wide.groupby(level="label", sort=False):
        for m in [c for c in MODELS if c in g]:
            for b in [c for c in BASELINE_NAMES if c in g]:
                diff = (g[m] - g[b]).dropna().to_numpy()
                mean, lo, hi = bootstrap_mean_ci(diff)
                nonzero = diff[np.abs(diff) > 1e-12]
                p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else np.nan
                rows.append({"label": label, "model": m, "baseline": b, "cities": len(diff),
                             "mean_auc_diff": mean, "diff_lo": lo, "diff_hi": hi,
                             "wins": int((diff > 1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
                             "losses": int((diff < -1e-12).sum()), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def verdict(summary: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in summary["label"].unique():
        a = summary[(summary["label"] == label) & (summary["detector"] == MAIN_MODEL)].iloc[0]
        vs = pairs[(pairs["label"] == label) & (pairs["model"] == MAIN_MODEL)].set_index("baseline")
        main = vs.loc[MAIN_BASELINE]
        beats_chance = bool(a["macro_auc_lo"] > 0.5)
        beats_out = bool(main["diff_lo"] > 0)
        rows.append({
            "label": label,
            "role": "main (chosen before results)" if label == label_name(MAIN_PCT) else "check",
            "model": MAIN_MODEL, "macro_auc": a["macro_auc"],
            "ci": f"[{a['macro_auc_lo']:.3f}, {a['macro_auc_hi']:.3f}]",
            "better_than_chance": beats_chance,
            **{f"auc_diff_vs_{b.replace(' ', '_')}": float(vs.loc[b, "mean_auc_diff"]) for b in vs.index},
            "diff_ci_vs_out_degree": f"[{main['diff_lo']:.3f}, {main['diff_hi']:.3f}]",
            "better_than_out_degree": beats_out,
            "h3_supported": beats_chance and beats_out,
        })
    return pd.DataFrame(rows)


BANDS = [(0, 1500, "0-1.5 km from centre"), (1500, 2500, "1.5-2.5 km from centre"),
         (2500, 3001, "2.5-3 km from centre")]


def breakdown(scores: pd.DataFrame, label: str, dist: pd.Series) -> pd.DataFrame:
    """Where does each detector's advantage come from? (added after the review)

    "hard traps" / "detour only": positives restricted to one kind, against
    all negatives. Distance bands: every node in the band, all labels. Distance
    to the centre is used only to split the evaluation, never as a feature.
    """
    y = scores["y"].astype(bool)
    hard = scores["hard_trap"].astype(bool)
    subsets = {"hard traps": (~y | hard), "detour only": ~hard}
    subsets.update({name: (dist >= lo) & (dist < hi) for lo, hi, name in BANDS})
    rows = []
    for name, keep in subsets.items():
        sub = scores[keep.to_numpy()]
        per = {k: [] for k in (MAIN_MODEL, MAIN_BASELINE, BEST_SINGLE)}
        for _, g in sub.groupby("stem", sort=False):
            for k in per:
                per[k].append(roc_auc(g["y"].to_numpy(), g[f"score_{k}"].to_numpy()))
        diff = np.array(per[MAIN_MODEL]) - np.array(per[MAIN_BASELINE])
        d_mean, d_lo, d_hi = bootstrap_mean_ci(diff)
        for k, aucs in per.items():
            mean, lo, hi = bootstrap_mean_ci(aucs)
            rows.append({"label": label, "subset": name, "detector": k,
                         "positives": int(sub["y"].sum()), "nodes": len(sub),
                         "positive_rate": float(sub["y"].mean()) if len(sub) else np.nan,
                         "cities": int(np.sum(~np.isnan(aucs))),
                         "macro_auc": mean, "macro_auc_lo": lo, "macro_auc_hi": hi,
                         "svm_minus_out_degree": d_mean, "diff_lo": d_lo, "diff_hi": d_hi})
    return pd.DataFrame(rows)


def weights_table(info: pd.DataFrame, pct: int = MAIN_PCT) -> pd.DataFrame:
    """Linear SVM weight per (standardised) feature: mean and spread over the 5 folds."""
    w = info.loc[info["pct"] == pct, [f"svm_w_{f}" for f in FEATURES]]
    w.columns = FEATURES
    out = pd.DataFrame({"feature": FEATURES, "mean_weight": w.mean().to_numpy(),
                        "min_weight": w.min().to_numpy(), "max_weight": w.max().to_numpy()})
    out["same_sign_all_folds"] = (np.sign(out["min_weight"]) == np.sign(out["max_weight"]))
    return out.reindex(out["mean_weight"].abs().sort_values(ascending=False).index)


def win_note(diff: pd.Series, names: dict | None = None) -> str:
    """Figure note for per-city AUC gaps (SVM minus baseline, indexed by city stem).
    A gap within NEAR_TIE counts as a near-tie, named so the reader can find it."""
    names = names or {}
    better = int((diff > NEAR_TIE).sum())
    worse = int((diff < -NEAR_TIE).sum())
    ties = diff[diff.abs() <= NEAR_TIE]
    if worse == 0 and ties.empty:
        lines = [f"SVM better in {better} of {len(diff)} cities"]
    else:
        lines = [f"SVM clearly better in {better} of {len(diff)} cities" + (f", worse in {worse}" if worse else "")]
        if not ties.empty:
            who = ", ".join(f"{names.get(k, k)} ({v:+.3f})" for k, v in ties.items())
            lines.append(f"{len(ties)} near-tie{'s' if len(ties) > 1 else ''}: {who}")
    lines.append("(dashed line: equal AUC)")
    return "\n".join(lines)


def figure(summary: pd.DataFrame, per_city: pd.DataFrame, label: str, path: Path) -> None:
    """Left: macro AUC with 95% CI per detector. Right: every held-out city,
    linear SVM vs low out-degree; a dot above the diagonal is a city where the
    SVM ranks trap-like intersections better."""
    summ = summary[summary["label"] == label].set_index("detector").loc[list(DETECTORS)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

    rows = np.arange(len(summ))[::-1]  # first detector on top
    for r, (name, row) in zip(rows, summ.iterrows()):
        color = MODEL_COLOR if row["kind"] == "model" else BASELINE_COLOR
        ax.plot([row["macro_auc_lo"], row["macro_auc_hi"]], [r, r], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(row["macro_auc"], r, s=60, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(row["macro_auc_hi"] + 0.008, r, f"{row['macro_auc']:.3f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(rows, [f"{n} (main)" if n == MAIN_MODEL else n for n in summ.index])
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(rows.min() - 0.6, rows.max() + 0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("macro AUC on unseen cities (0.5 = chance), 95% CI")
    ax.set_title(f"All 50 cities, {label}", loc="left")

    wide = per_city[per_city["label"] == label].pivot_table(index="stem", columns="detector", values="auc")
    x, y = wide[MAIN_BASELINE], wide[MAIN_MODEL]
    lo = min(float(np.floor(min(x.min(), y.min()) * 20) / 20), 0.9)
    bx.plot([lo, 1], [lo, 1], color=INK2, lw=1.2, ls="--", zorder=1)
    bx.scatter(x, y, s=40, color=MODEL_COLOR, edgecolors=SURFACE, linewidths=1, zorder=3)
    names = dict(zip(load_cities()["stem"], load_cities()["city"]))
    diff = y - x
    for stem in diff[diff.abs() <= NEAR_TIE].index:  # name near-ties on the plot
        bx.annotate(names.get(stem, stem), (x[stem], y[stem]), xytext=(7, -11), textcoords="offset points",
                    fontsize=9, color=INK)
    # below the diagonal is (nearly) empty when the SVM wins: the note goes there
    bx.text(0.97, 0.04, win_note(diff, names),
            transform=bx.transAxes, ha="right", va="bottom", fontsize=10, color=INK)
    bx.set_xlim(lo, 1)
    bx.set_ylim(lo, 1)
    bx.set_aspect("equal")
    bx.set_xlabel(f"AUC of {MAIN_BASELINE}, per city")
    bx.set_ylabel(f"AUC of {MAIN_MODEL}, per city")
    bx.set_title("Each dot is one unseen city", loc="left")

    fig.suptitle("H3: a streaming linear model on local features beats out-degree on cities it never saw",
                 x=0.01, ha="left", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final-weights", action="store_true", help="evaluate the first run (no averaging)")
    a = p.parse_args(argv)
    src, tag = (SCORES / "final_weights", "_final_weights") if a.final_weights else (SCORES, "")
    summaries, cities = [], []
    for pct in PCTS:
        scores = pd.read_parquet(src / f"scores_{pct}.parquet")
        pc = per_city_auc(scores, label_name(pct))
        cities.append(pc)
        summaries.append(summarise(scores, pc, label_name(pct)))
    per_city = pd.concat(cities, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    pairs = paired(per_city)
    v = verdict(summary, pairs)
    w = weights_table(pd.read_csv(TAB / f"h3_fold_info{tag}.csv"))
    main_scores = pd.read_parquet(src / f"scores_{MAIN_PCT}.parquet")
    dist = pd.concat([pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet", columns=["osmid", "dist_m"])
                      .assign(stem=stem) for stem in main_scores["stem"].unique()])
    dist = main_scores[["stem", "osmid"]].merge(dist, on=["stem", "osmid"], how="left", validate="1:1")["dist_m"]
    if dist.isna().any():
        raise ValueError("some scored nodes have no distance to the centre")
    br = breakdown(main_scores, label_name(MAIN_PCT), dist)

    TAB.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TAB / f"h3_results{tag}.csv", index=False)
    per_city.to_csv(TAB / f"h3_city_auc{tag}.csv", index=False)
    pairs.to_csv(TAB / f"h3_paired{tag}.csv", index=False)
    v.to_csv(TAB / f"h3_verdict{tag}.csv", index=False)
    w.to_csv(TAB / f"h3_weights{tag}.csv", index=False)
    br.to_csv(TAB / f"h3_breakdown{tag}.csv", index=False)

    cols = ["label", "detector", "macro_auc", "macro_auc_lo", "macro_auc_hi", "macro_ap", "f1"]
    print(summary[cols].round(3).to_string(index=False))
    print()
    print(v.to_string(index=False))
    if not a.final_weights:
        FIG.mkdir(parents=True, exist_ok=True)
        figure(summary, per_city, label_name(MAIN_PCT), FIG / "h3_auc.png")
        print(f"wrote {FIG / 'h3_auc.png'}")
    if (summary["f1"] > 0.95).any():
        print("WARNING: F1 > 0.95 - check the features for leakage")


if __name__ == "__main__":
    main()
