"""Make the Chapter 5 figures and table for the 12-node spider-trap graph.

    python src/pagerank_figures.py            -> outputs/figures/*.png, outputs/tables/*.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

import toy_graph as toy
from pagerank import amplification, pagerank, trap_mass

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"

# Palette (validated reference palette): categorical slots 1-3 for node roles,
# a single-hue blue ramp for ordered values of d.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ROLE_COLOR = {"core": "#2a78d6", "trap": "#eb6834", "dead end": "#1baf7a"}
D_RAMP = {0.5: "#86b6ef", 0.85: "#3987e5", 0.95: "#256abf", 0.99: "#104281"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})

SRC, DST = toy.edges()
NODES = np.arange(toy.N)
COLORS = [ROLE_COLOR[toy.ROLE[v]] for v in NODES]


def role_legend(ax, **kw):
    for role, c in ROLE_COLOR.items():
        ax.bar([np.nan], [np.nan], color=c, label=role)
    ax.legend(**kw)


def fig_graph():
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.grid(False)
    ax.set_axis_off()
    pairs = set(zip(SRC.tolist(), DST.tolist()))
    for u, v in pairs:
        two_way = (v, u) in pairs
        if two_way and u > v:
            continue
        a = FancyArrowPatch(toy.POS[u], toy.POS[v], arrowstyle="<|-|>" if two_way else "-|>",
                            mutation_scale=14, lw=1.6, color=INK2 if two_way else ROLE_COLOR["trap"],
                            shrinkA=13, shrinkB=13)
        ax.add_patch(a)
    for v in NODES:
        x, y = toy.POS[v]
        ax.scatter(x, y, s=520, color=COLORS[v], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(x, y, str(v), ha="center", va="center", color="white", weight="bold", zorder=4)
    ax.set_title("12-node test graph")
    for role, c in ROLE_COLOR.items():
        ax.scatter([], [], s=120, color=c, label=role)
    ax.plot([], [], color=ROLE_COLOR["trap"], lw=1.6, label="one-way street")
    ax.plot([], [], color=INK2, lw=1.6, label="two-way street")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(-0.6, 4.8)
    ax.set_ylim(-2.7, 3.5)
    fig.tight_layout()
    fig.savefig(FIG / "toy_graph.png", dpi=200)
    plt.close(fig)


def fig_with_without_teleport(r_no, r_85):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, r, title in [(axes[0], r_no, "Without teleportation (d = 1)"),
                         (axes[1], r_85, "With teleportation (d = 0.85)")]:
        ax.bar(NODES, r, color=COLORS, width=0.7, edgecolor=SURFACE, linewidth=2)
        ax.set_title(title)
        ax.set_xticks(NODES)
        ax.set_xlabel("node")
        ax.grid(axis="x", visible=False)
        m = trap_mass(r, toy.TRAP)
        ax.text(0.02 if r is r_no else 0.98, 0.95, f"trap holds {m:.0%} of all rank",
                transform=ax.transAxes, ha="left" if r is r_no else "right", va="top", color=INK)
    axes[0].set_ylabel("PageRank")
    role_legend(axes[1], loc="upper left")
    fig.suptitle("The spider trap swallows all rank until teleportation is added",
                 x=0.01, ha="left", weight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "toy_pagerank_with_without_teleport.png", dpi=200)
    plt.close(fig)


def fig_damping_sweep():
    ds = np.round(np.arange(0.50, 1.0001, 0.01), 2)
    mass = [trap_mass(pagerank(toy.N, SRC, DST, d=d).ranks, toy.TRAP) for d in ds]
    fair = len(toy.TRAP) / toy.N
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ds, mass, color=ROLE_COLOR["trap"], lw=2)
    ax.axhline(fair, color=INK2, lw=1, ls="--")
    ax.text(0.70, fair - 0.06, f"fair share for 3 of 12 nodes = {fair:.0%}", color=INK2, fontsize=9)
    for d in (0.85, 0.99):
        m = mass[int(round((d - 0.5) * 100))]
        ax.scatter(d, m, s=50, color=ROLE_COLOR["trap"], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(f"d = {d}: {m:.0%}", (d, m), xytext=(-10, 8), textcoords="offset points",
                    ha="right", fontsize=9)
    ax.set_xlabel("damping factor d  (teleport probability = 1 - d)")
    ax.set_ylabel("share of rank inside the trap")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Weaker teleportation lets the trap take more rank")
    fig.tight_layout()
    fig.savefig(FIG / "toy_trap_mass_vs_damping.png", dpi=200)
    plt.close(fig)


def fig_convergence():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for d, c in D_RAMP.items():
        res = pagerank(toy.N, SRC, DST, d=d, tol=1e-12).residuals
        ax.semilogy(np.arange(1, len(res) + 1), res, color=c, lw=2,
                    label=f"d = {d}  ({len(res)} iterations)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("L1 change between iterations")
    ax.set_title("Power iteration converges more slowly as d approaches 1")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "toy_convergence.png", dpi=200)
    plt.close(fig)


def fig_amplification(a):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(NODES, a, color=COLORS, width=0.7, edgecolor=SURFACE, linewidth=2)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.text(-0.3, 1.04, "A = 1 (no change)", color=INK2, fontsize=9, ha="left")
    ax.set_xticks(NODES)
    ax.set_xlabel("node")
    ax.set_ylabel("A(v) = PR(d=0.99) / PR(d=0.85)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Amplification is above 1 only inside the trap")
    role_legend(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "toy_amplification.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    r_no = pagerank(toy.N, SRC, DST, d=1.0, tol=1e-12).ranks
    r_85 = pagerank(toy.N, SRC, DST, d=0.85).ranks
    r_99 = pagerank(toy.N, SRC, DST, d=0.99).ranks
    a = amplification(r_99, r_85)

    pd.DataFrame({"node": NODES, "role": [toy.ROLE[v] for v in NODES],
                  "pr_d1": r_no, "pr_085": r_85, "pr_099": r_99, "amplification": a}
                 ).round(6).to_csv(TAB / "toy_pagerank.csv", index=False)

    fig_graph()
    fig_with_without_teleport(r_no, r_85)
    fig_damping_sweep()
    fig_convergence()
    fig_amplification(a)
    print(f"wrote figures to {FIG} and table to {TAB / 'toy_pagerank.csv'}")


if __name__ == "__main__":
    main()
