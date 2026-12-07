"""What the hard traps really are: hand tags x trap roles.

Run after src/h2_amplification.py and the hand tagging:
    python src/trap_tags.py

Reads only CSV outputs (no graph data needed):
    outputs/tables/hard_trap_tagging.csv    one row per case, hand `tag`
    outputs/tables/hard_trap_evidence.csv   end nodes of each case
    outputs/tables/h2_cases.csv             enterable / has_sink per case
    outputs/tables/h2_roles.csv             node counts per role (used as a check)
Writes:
    outputs/tables/hard_trap_tags_by_role.csv
    outputs/figures/hard_trap_tags.png

Roles per case, from the H2 definitions (src/h2_amplification.py):
    not enterable                     -> every node is an isolated fragment
    enterable, sink outside the study -> every node is a trap feeder
    enterable, dead end, sink inside  -> the dead-end nodes are sinks, the rest feeders
    enterable, closed loop, sink inside -> the loop is the sink
The totals are checked against h2_roles.csv, which counts roles node by node.
"""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from pagerank_figures import FIG, INK, INK2, ROLE_COLOR, SURFACE  # shared style and palette

TAB = FIG.parent / "tables"
TAGS = ["real", "map error", "boundary artifact", "filter artifact"]
ROLES = [("sink", "trap sink", "Trap sink (can drive in, never out)", ROLE_COLOR["trap"]),
         ("feeder", "trap feeder", "Trap feeder (road into a sink)", ROLE_COLOR["core"]),
         ("isolated", "isolated fragment", "Isolated fragment (no way in or out)", ROLE_COLOR["dead end"])]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / name, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def case_roles(case: pd.Series) -> tuple[int, int, int]:
    """(sinks, feeders, isolated) hard-trap nodes in one case."""
    n = int(case["hard_trap_nodes"])
    if case["enterable"] != "True":
        return 0, 0, n
    if case["has_sink"] != "True":
        return 0, n, 0
    if case["end_type"] == "closed loop":
        return n, 0, 0
    sinks = len(set(case["end_node_ids"].split()) & set(case["node_ids"].split()))
    return sinks, n - sinks, 0


def build() -> pd.DataFrame:
    tags = _read("hard_trap_tagging.csv")[["stem", "case_id", "tag", "node_ids"]]
    ends = _read("hard_trap_evidence.csv")[["stem", "case_id", "end_node_ids"]]
    cases = _read("h2_cases.csv").merge(tags, on=["stem", "case_id"], validate="1:1") \
                                 .merge(ends, on=["stem", "case_id"], validate="1:1")
    missing = sorted(set(cases["tag"]) - set(TAGS))
    if missing:
        raise ValueError(f"untagged or unknown tags in the worksheet: {missing}")
    cases[["sink", "feeder", "isolated"]] = cases.apply(case_roles, axis=1, result_type="expand")

    check = _read("h2_roles.csv").set_index("role")["nodes"].astype(int)
    for col, role, _, _ in ROLES:
        if cases[col].sum() != check[role]:
            raise ValueError(f"{role}: {cases[col].sum()} from cases, {check[role]} node by node")

    out = cases.groupby("tag").agg(cases=("case_id", "size"), sink=("sink", "sum"),
                                   feeder=("feeder", "sum"), isolated=("isolated", "sum"))
    out = out.reindex(TAGS).fillna(0).astype(int)
    out["nodes"] = out[["sink", "feeder", "isolated"]].sum(axis=1)
    out["share_of_nodes"] = (out["nodes"] / out["nodes"].sum()).round(4)
    return out.reset_index()


def figure(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.9))
    rows = table.set_index("tag")
    total = int(rows["nodes"].sum())
    labels = {"real": "Real", "map error": "Map error",
              "boundary artifact": "Boundary artifact", "filter artifact": "Filter artifact"}
    for i, tag in enumerate(TAGS):
        left = 0
        for col, _, _, color in ROLES:
            v = int(rows.loc[tag, col])
            if v:
                ax.barh(i, v, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
                if v >= 9:   # label only segments wide enough to hold the number
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=9.5,
                            color="white", fontweight="bold")
            left += v
        ax.text(left + 3, i, f"{left}", va="center", fontsize=10, color=INK)
        ax.text(-4, i, f"{labels[tag]}\n{rows.loc[tag, 'cases']} cases", ha="right", va="center",
                fontsize=10, color=INK)
    genuine = int(rows.loc[["real", "map error"], "nodes"].sum())
    ax.axhline(1.5, color=INK2, lw=1, ls="--")
    ax.text(rows["nodes"].max() + 14, 0.5, f"genuine:\n{genuine} of {total}\n({genuine / total:.0%})",
            va="center", fontsize=9.5, color=INK2)
    ax.text(rows["nodes"].max() + 14, 2.5, f"download\nartifacts:\n{total - genuine} of {total}",
            va="center", fontsize=9.5, color=INK2)
    ax.set_yticks([])
    ax.set_ylim(len(TAGS) - 0.4, -0.6)
    ax.set_xlim(0, rows["nodes"].max() + 60)
    ax.set_xticks(range(0, int(rows["nodes"].max()) + 1, 25))   # no gridlines under the notes
    ax.set_xlabel("Hard-trap intersections")
    ax.grid(axis="y", visible=False)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, _, c in ROLES]
    ax.legend(handles, [lab for _, _, lab, _ in ROLES], loc="lower center", bbox_to_anchor=(0.45, 1.0),
              ncol=3, frameon=False, fontsize=9, handlelength=1.2)
    ax.set_title("Only one in five hard-trap intersections is a genuine trap", pad=30)
    fig.tight_layout()
    fig.savefig(FIG / "hard_trap_tags.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    table = build()
    table.to_csv(TAB / "hard_trap_tags_by_role.csv", index=False)
    figure(table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
