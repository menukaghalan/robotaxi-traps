# PageRank, validation, SCC findings and H2 (Member 2)

**Key findings**
- Our own PageRank matches NetworkX, an exact solve, and a direct sparse solve on all 50 cities (relative error ≤ 6×10⁻⁷).
- 323 study-area intersections (0.33%) in 47 cities cannot reach the main network. After checking every case against OpenStreetMap, only **67 (21%) are genuine traps or map errors**; the rest come from the map edge or from the `drive` filter.
- **Pre-registered H2 is not supported:** amplification beats chance on hard traps (AUC 0.655) but loses to low out-degree (0.933), and it is below chance on the trap-like labels.
- **Exploratory:** amplification is a *sink* detector. It ranks every enterable trap sink above every normal intersection in all 42 cities that have one, and it finds closed-loop spider traps that degree misses.

## 1. PageRank implementation (MMDS Chapter 5)

We wrote our own PageRank (`src/pagerank.py`): sparse power iteration on the column-stochastic transition matrix *M*, with teleportation,

$$ r_{t+1} = d\,M r_t + (1-d)\,t , $$

where *d* is the damping factor (MMDS's β) and *t* is the teleport distribution (uniform unless given). Parallel OSM edges are summed. We stop when ‖r<sub>t+1</sub> − r<sub>t</sub>‖₁ < 10⁻¹⁰.

Dead ends (nodes with no out-edge) are handled in three ways:
- **teleport** — the textbook fix, which NetworkX also uses;
- **leak** — MMDS's dead-end problem: the total rank falls below 1;
- **self** — each dead end gets a self-loop.

Real cities use **self**, because a car at a dead end stays there; it does not jump elsewhere in the city. This turns every dead end into a one-node spider trap, which is exactly the behaviour we want PageRank to expose.

**Amplification** compares the rank with almost no teleportation to the rank with the usual amount:

$$ A(v) = \frac{PR(v;\,d=0.99)}{PR(v;\,d=0.85)} . $$

## 2. Validation

- **12-node spider-trap graph** (`src/toy_graph.py`): an 8-node two-way core, a 3-node one-way spider trap, and a one-way dead-end stub. Without teleportation (d = 1) the trap absorbs all the rank. At d = 0.85 it still holds more than its share, and A > 1 only for the trap nodes (`outputs/figures/toy_*.png`).
- **Unit tests (43 for PageRank):**
  - Results match NetworkX (used only in tests) on the toy graph and on random multigraphs with parallel edges, self-loops and dead ends.
  - Results match an exact dense linear solve in all three dead-end modes.
  - The Chapter 5 behaviours hold: trap mass grows with *d*, leak mode loses rank, and an undirected graph without teleportation gives each node its degree share.
- **Real cities:** we added a sparse direct solver (`pagerank_sparse_solve`; Sherman–Morrison for the teleport dead-end term). In all 50 cities and at every damping factor (0.85, 0.95, 0.99, 0.999, plus the teleport dead-end runs), power iteration agrees with the direct solve to a relative error of at most 6×10⁻⁷ (`outputs/tables/pagerank_solver_check.csv`).
  - The error shrinks by at least a factor *d* per step, so the worst case at our tolerance is ln(10⁻¹⁰)/ln *d* = 142 / 449 / 2,291 / 23,015 iterations at d = 0.85 / 0.95 / 0.99 / 0.999. The observed means (108 / 327 / 1,613 / 15,039) stay below that bound, at 65–76% of it.

## 3. Strongly connected components and hard traps

PageRank and SCCs are computed on the full 4 km download. Only intersections inside the inner 3 km circle are analysed (96,852 intersections in 50 cities), which keeps most fake dead ends at the map edge out of the study. It does not remove them all (see below). A **hard trap** is a study-area intersection that cannot reach the largest SCC (`src/scc.py`).

- **Overall:** the largest SCC covers a median 99.5% of each study area (minimum 97.5%, San Diego).
- **Hard traps:** **323 intersections (0.33%) in 47 of 50 cities.** Charleston, Detroit and Asheville have none.
- **Cases:** connected trap intersections are grouped into **202 cases** for hand tagging (`src/trap_cases.py`, `outputs/tables/hard_trap_tagging.csv`). 156 end in a dead end and 46 in a closed loop.

We sort each trap intersection into a **role** by whether a car in the main network can drive into it at all ("enterable" = reachable from the largest SCC):

| Role | Intersections | Cases | What it is |
|---|---:|---:|---|
| Trap sink | 130 (119 dead ends, 11 closed loops) | 119 | Enterable; the strongly connected piece the trap ends in |
| Trap feeder | 84 | 46 | Enterable; on the way into a sink |
| Isolated fragment | 109 | 49 | Cannot be entered from the main network, nor left |

*A case with both a sink and feeders in the circle counts in both rows, so the case column sums to more than 202.*

One third of hard-trap intersections (109 of 323) are fragments no car could ever drive into. **41 of the 46 closed-loop cases are such fragments, not spider traps.** Only 5 closed-loop cases are true spider traps a car could enter. For 34 enterable cases the sink lies outside the 3 km circle (16 m to 2.1 km beyond it, median 859 m), so only their feeders are in the study area.

**The 4 km buffer does not remove every boundary artifact.** 17 cases (32 hard-trap intersections, 29 of them feeders) end within 250 m of the download box edge. Section 4 reports H2 with these cases removed.

### 3.1 Hard-trap tagging

**Method (`src/trap_evidence.py`).** To support the hand tagging, we fetched the current OpenStreetMap data around every case end:
- 202 cases;
- read-only OSM API calls, cached so the analysis re-runs offline in about 10 s;
- for each case, every way touching its end nodes, the barriers on those nodes, and the way's edit history since our download (Nov 6, 2026).

We then replay OSMnx's `drive` filter on each way leaving the trap, and suggest a tag using transparent rules (listed in the module docstring). The suggestion sits next to the `tag` column in the worksheet and never fills it in.

**Tagging.** Every case was then reviewed and tagged individually against this OSM evidence; the `notes` column records the reason for each. All 47 *real*, *map error* and *unclear* suggestions were checked one by one, as were the 34 filter artifacts with no confirmed reconnection; the remaining 121 clear artifacts were checked for any contradicting evidence (barriers, OSM changes, closed roads). The hand tags agree with the suggestions everywhere except the two unclear motorway cases, which are tagged boundary artifact: the Massachusetts Turnpike (Boston 3) and I-80 (Oakland 1) continue past the box edge with no junction. The review used OSM data, not street-level imagery.

| Tag | Cases | Hard-trap intersections | Typical evidence |
|---|---:|---:|---|
| Filter artifact | 111 | 158 | The road continues on a public service road, alley, parking aisle or garage entrance that the `drive` filter drops |
| Boundary artifact | 46 | 98 | Ends near the box edge, or a motorway whose next junction is outside the box |
| Real | 39 | 58 | A gate on the end node, or only private or closed (under construction) continuations |
| Map error | 6 | 9 | Fixed in OSM since our download, a one-way street ending at a pedestrian mall, or a disconnected fragment |

*"Filter artifact" is a fourth tag added to the plan's three. It is neither real (a car can drive on) nor a map error (OSM is correct): the trap comes from our choice of the `drive` network type. In summaries, boundary and filter artifacts can be grouped as download artifacts.*

**Two artifacts explain most of what we flagged:**
- **Motorways and the box edge.** OSMnx simplifies the graph *before* clipping it to the box. If a motorway has no junction between the trap and the box edge, its whole edge disappears, even several kilometres inside the box. 44 of the 48 motorway cases are of this kind.
- **The `drive` filter.** Most residential "traps" are one-way streets that continue as a service road, alley or parking aisle. A real car can use these, but the drive network leaves them out.

**What remains genuine is small:** only **67 of 323 hard-trap intersections (21%)** are tagged *real* or *map error* (`hard_trap_tags.png`, `outputs/tables/hard_trap_tags_by_role.csv`, built by `src/trap_tags.py`). Among the real ones, 26 are closed fragments, such as gated areas.

| Tag | Trap sinks | Trap feeders | Isolated fragments | Total |
|---|---:|---:|---:|---:|
| Real | 31 | 1 | 26 | 58 |
| Map error | 2 | 0 | 7 | 9 |
| Boundary artifact | 12 | 80 | 6 | 98 |
| Filter artifact | 85 | 3 | 70 | 158 |
| **All** | **130** | **84** | **109** | **323** |

**This matters for H2.** 80 of the 84 feeders belong to boundary-artifact cases, and 70 of the 109 isolated fragments to filter-artifact cases. So most of the intersections A ranks low are artifacts.

*Example: Tampa case 6 (Eastport Drive) was `access=permissive` at download and became `access=private` on Nov 29, 2026, so the filter replay is right.*

## 4. H2: does amplification flag trap-like intersections?

**Pre-registered test (team plan).** We score every study-area intersection with A and ask whether it ranks trap-like intersections above the others better than chance and better than degree.

- **Labels:** hard traps, and trap-like at 1/5/10%, where trap-like = hard trap or escape ratio ε in the top *p*%. The ε cutoff is pooled over all 50 cities, because H2 has no training step.
- **Detector directions, fixed in advance:** high A, high PageRank, low out-degree, low total degree.
- **Statistics** (cities, not intersections, are the independent units):
  - per-city ROC AUC, averaged over cities;
  - a 95% CI from resampling whole cities (2,000 resamples);
  - a paired Wilcoxon signed-rank test over cities for A against each baseline.
- **Code:** `src/detection.py` (our own AUC, average precision and top-k with fair tie handling, checked against scikit-learn in tests) and `src/h2_amplification.py`.

| Label (pre-registered) | A | Low out-degree | Low degree | PageRank, d = 0.85 |
|---|---|---|---|---|
| Hard trap (323) | **0.655** [0.591, 0.721] | 0.933 | 0.926 | 0.658 |
| Trap-like 1% (1,230) | 0.271 [0.237, 0.306] | 0.857 | 0.849 | 0.368 |
| Trap-like 5% (4,858) | 0.268 [0.239, 0.299] | 0.778 | 0.775 | 0.341 |
| Trap-like 10% (9,392) | 0.303 [0.279, 0.330] | 0.744 | 0.739 | 0.356 |

*Macro-average ROC AUC over cities, with the 95% city-bootstrap CI for A.*

**Verdict: H2 is not supported.**
- **Hard traps:** A beats chance (CI above 0.5) but loses to low out-degree by 0.28 AUC [0.22, 0.34]. It wins in only 1 of 47 cities (6 ties, 40 losses; Wilcoxon p = 2×10⁻¹¹).
- **Trap-like labels:** A is *below* chance at every cutoff, and degree beats it in all 50 cities.
- **Robustness:**
  - Setting the ε cutoff per city instead of pooled changes no conclusion (e.g. trap-like 5%: 0.276).
  - Removing the 17 box-edge cases raises A's hard-trap AUC to 0.709 [0.647, 0.771]. Low out-degree is at 0.939, so the verdict is unchanged.
  - Keeping only traps tagged *real* or *map error* (67 intersections, 24 cities; §3.1):
    - A rises to 0.845 [0.780, 0.906], and A at d = 0.999 reaches 0.969;
    - low out-degree scores 0.962 and low degree 0.971;
    - A at d = 0.99 still loses to degree (0 wins, 10 ties, 14 losses), so the verdict stands.
    - The gap shrinks sharply, because most of A's misses are artifacts.
- **A caveat on the degree baseline:** a study-area node with out-degree 0 cannot reach the largest SCC, so it is a hard trap by definition. "Better than degree" is therefore a very high bar for the hard-trap label.

Figures: `h2_detector_auc.png`, `h2_city_auc.png`.

## 5. Why: amplification is a sink detector (exploratory)

The role breakdown explains the result (`h2_amplification_by_role.png`, `outputs/tables/h2_roles.csv`).

With self-loop dead ends, the PageRank equation gives closed forms for three kinds of node:
- **Nothing drives into it:** its rank is only its teleport share, r = (1 − d)/n, so **A = 0.01/0.15 = 1/15 exactly.** Observed for all 146 such study-area nodes.
- **Isolated fragment** (no way in or out): if nothing flows in or out, the fragment *as a whole* keeps its teleport share (|S|/n) at every *d*. Individual nodes sit near **A = 1**: the median is exactly 1.00 and 61 of 109 are exactly 1. A node is exactly 1 only when the fragment returns to it what it sends, e.g. a single two-way street.
- **Enterable sink:** for a one-node sink with a self-loop, r<sub>s</sub> = 1/n + d·f<sub>s</sub>/(1 − d), where f<sub>s</sub> is the flow arriving from the rest of the graph (for a multi-node sink this holds for its total). The flow term grows like 1/(1 − d), which is why sinks gain rank as teleportation weakens. f<sub>s</sub> itself changes with *d*, so A > 1 is an observation here (every sink: A ≥ 2.35), not a guarantee.

**Feeders.** A feeder passes its rank on to the sink, and as teleportation weakens more of the walk ends up trapped downstream. In our data every feeder has A < 1 (0.26–0.77). This is observed, not proved: a feeder fed by a high-A hub could exceed 1.

Against this background, A is an excellent detector of the part of a trap it is designed for:

| Exploratory label (vs all non-trap intersections) | A | Low out-degree | Low degree |
|---|---|---|---|
| Trap sink (130) | **1.000** | 0.991 | 0.980 |
| Closed-loop sink (11, 5 cities) | **1.000** | 0.870 | 0.833 |
| Trap feeder (84) | 0.086 | 0.892 | 0.851 |
| Isolated fragment (109) | 0.676 | 0.905 | 0.932 |
| Soft trap: top-5% ε, not hard (4,535) | 0.233 | 0.767 | 0.763 |

- **Sinks:** in every one of the 42 cities that contain an enterable sink, *every* sink has a higher A than *every* non-trap intersection (pooled over cities: lowest sink 2.351, highest normal intersection 2.339).
- **Where A adds something degree can't:** closed-loop spider traps, where the trapped car still has an out-edge. A flags all 5 enterable closed-loop cases in their city's top 1%; low out-degree flags none.
- **Where degree is enough:** for dead ends, out-degree 0 is a perfect rule by definition.
- **At a practical operating point the two are close for hard traps.** If each city flags its top 1% of intersections, A finds 40% of hard traps and low out-degree 42% (AP lift 122 vs 121). A at d = 0.999 finds 50%. The AUC gap comes from the bottom of A's ranking, where the feeders sit.

**Why A misses "slow to leave" intersections.** The escape ratio measures *driving distance* to leave. PageRank measures where flow *accumulates*. A node on a one-way street that forces a long detour is transient: the walk passes through it, and its rank falls as d → 1. Across non-trap intersections, A and ε are negatively correlated (Spearman −0.23, `h2_escape_vs_amplification.png`). Among normal intersections A also rises with degree (Spearman 0.59), the "PageRank tracks degree" effect the plan anticipated: rank concentrates on hubs as teleportation weakens.

**The highest-A normal intersections are "near traps" at network scale** (`outputs/tables/h2_near_traps.csv`; road names checked in the GraphML):
- **South Ferry, Manhattan** (Peter Minuit Plaza / South Street and State Street), including the highest normal intersection, A = 2.34.
- **Paulus Hook, Jersey City.** Inside the 4 km box it connects to Manhattan only through the Holland Tunnel; removing the tunnel's edges disconnects the two.
- **Charlestown Navy Yard and the North End waterfront** (Commercial Street) in Boston.
- **Atwells Avenue / Hewett Street** in Providence.

These are areas the random walk drifts into easily and is slow to leave. Yet a car can usually drive out without a detour: ε is about 1 for most of them (one has ε = 1.56; three lie within 200 m of an exit and are skipped).

**Sensitivity.**
- **Damping:** A(0.95/0.85) and A(0.999/0.85) give the same sink result (AUC 1.000). For hard traps, A(0.999) scores higher (AUC 0.740, top-1% recall 50%) but still loses to degree. Most of that gain comes from isolated fragments (AUC 0.676 → 0.940), not better sink detection: as d → 1, normal nodes lose rank to the sinks while closed fragments keep theirs.
- **Dead-end handling:** with the textbook teleport dead ends, dead-end sinks are no longer amplified (AUC 0.08); closed-loop sinks still are (1.000). The self-loop choice is what makes dead ends visible to PageRank.

## 6. Limitations

- **Label definition:** hard traps depend on OSM data and on OSMnx's `drive` filter, which drops service roads, alleys and parking aisles. Many dead ends may continue on roads the filter removed (§3.1).
- **Box-edge artifacts:** some traps sit at the edge of the 4 km download box, despite the buffer (§3, sensitivity in §4).
- **City weighting:** the city-mean AUC weights every city equally, including cities with only 1–2 traps, whose AUC is noisy. The pooled AUC (`h2_detection.csv`) weights by intersection and agrees with it.
- **Small sample of true spider traps:** closed-loop sinks are rare (11 intersections in 5 cities), so their perfect AUC rests on few cases.
- **The ε label partly reflects geometry:** freeway ramp geometry and position relative to the circle influence it (reviewed with Member 3).
- **Exploratory, not confirmatory:** the role analysis was designed after seeing the pre-registered result, so we report it as exploratory.

## Reproduce

```bash
python src/city_pagerank.py --all     # PageRank, amplification, SCC labels (about 5 s)
python src/h2_amplification.py        # H2 node table + tables (about 30 s)
python src/h2_figures.py              # H2 figures
python src/trap_cases.py              # tagging worksheet + numbered city maps (needs data/raw_graphs)
python src/trap_evidence.py --offline # OSM evidence from the cache (first run online: about 20 min)
python src/trap_tags.py               # tags x roles table and figure (CSV inputs only)
python -m pytest                      # all tests
```

## Figures for the final report

| Figure | File | Shows |
|---|---|---|
| Spider trap on the validation graph | `outputs/figures/toy_trap_mass_vs_damping.png` | PageRank behaves as Chapter 5 predicts |
| What the hard traps are | `outputs/figures/hard_trap_tags.png` | Tags x roles: 67 of 323 genuine |
| H2 result | `outputs/figures/h2_detector_auc.png` | AUC with city-bootstrap CIs, A vs degree |
| Why | `outputs/figures/h2_amplification_by_role.png` | Amplification separates trap sinks from everything else |
| One city | `outputs/figures/city_traps/boston_traps_amplification.png` | Hard traps and amplification on the Boston map |
