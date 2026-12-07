# robotaxi-traps

**Where would a robotaxi get stuck?** Measuring escape difficulty in directed urban road networks across 50 US downtowns.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest              # run all tests
```

## Layout

```
configs/            cities.csv (download metadata)
data/               raw_graphs/, parquet/, pagerank/   (git-ignored, see Google Drive)
src/                pipeline code
tests/              unit tests
notebooks/          explanation and figures only
outputs/figures/    charts and maps
outputs/tables/     summary tables
report/
```

## Ch5 PageRank and SCC analysis

| File | What it does |
|---|---|
| `src/pagerank.py` | Our own PageRank: sparse power iteration with teleportation, three dead-end modes (`teleport`, `leak`, `self`), exact dense and sparse linear solves for checking, amplification A(v) = PR(0.99) / PR(0.85) |
| `src/toy_graph.py` | 12-node validation graph: two-way core, one-way spider trap, dead end |
| `src/scc.py` | Strongly connected components and hard-trap labels (cannot reach the largest SCC) |
| `src/pagerank_figures.py` | Spider-trap figures and `outputs/tables/toy_pagerank.csv` |
| `src/cities.py` | Looks up each city's centre (configs/cities.csv) and Parquet files |
| `src/city_pagerank.py` | PageRank + amplification + hard traps for real cities from the Parquet tables |
| `src/trap_cases.py` | Hard-trap tagging worksheet and numbered city maps |
| `src/trap_evidence.py` | OSM evidence for each hard-trap case (cached OSM API calls) and a suggested tag for the hand review |
| `src/detection.py` | Detection metrics for H2: ROC AUC, average precision, top-k (fair with ties), city bootstrap CI |
| `src/h2_amplification.py` | H2 test: amplification vs chance and degree on all 50 cities, trap roles, sensitivity |
| `src/h2_figures.py` | H2 figures (`outputs/figures/h2_*.png`) |
| `tests/` | Checks against NetworkX and the exact solve, Chapter 5 behaviour, SCC labels |

NetworkX PageRank (and scikit-learn's metrics) are used **only** in `tests/`, as reference answers.

```bash
python src/pagerank_figures.py

python src/city_pagerank.py --city Boston --plot
python src/city_pagerank.py --city Portland --state OR
python src/city_pagerank.py --all          # all 50 cities, about 5 seconds
```

`city_pagerank.py` reads `data/parquet/{nodes,edges}/city=<stem>/data.parquet` (copy the shared Drive data into `data/`), writes `data/pagerank/<stem>.parquet` (one row per node), `outputs/tables/pagerank_city_summary.csv` with `--all`, and with `--plot` a map in `outputs/figures/city_traps/`.

Real-city runs give dead ends a self-loop (`--dangling self`, the default): a car at a dead end stays there. The 12-node validation figures use the textbook `teleport` handling, which is what NetworkX implements.

### Tagging hard traps

```bash
python src/city_pagerank.py --all
python src/trap_cases.py          # about 2 minutes; needs data/raw_graphs
```

`outputs/tables/hard_trap_tagging.csv` has one row per case (connected hard-trap nodes grouped together) with road names, OSM tags and a map link. All 202 cases are tagged in `tag` with one of `real`, `map error`, `boundary artifact` or `filter artifact`, and `notes` gives the OSM evidence behind each tag; re-running keeps tags and notes already entered.

`python src/trap_evidence.py` (first run about 20 minutes of polite OSM API calls, cached in `data/osm_cache/`; `--offline` re-runs in about 10 s) writes `outputs/tables/hard_trap_evidence.csv`. It replays OSMnx's `drive` filter on every way leaving each trap and suggests a tag; the next `trap_cases.py` run shows `suggested_tag` and `suggested_reason` beside `tag`. The suggestion never fills in `tag`. `filter artifact` (the road continues on a service road, alley or parking aisle the drive filter drops) is a fourth tag added to the plan's three. Case numbers match the labels on `outputs/figures/city_traps/<city>_traps_amplification.png`.

### H2: does amplification flag trap-like intersections?

```bash
python src/city_pagerank.py --all     # if data/pagerank is missing
python src/h2_amplification.py        # about 30 s: data/h2/nodes.parquet + outputs/tables/h2_*.csv
python src/h2_figures.py              # outputs/figures/h2_*.png
```

| Output | Contents |
|---|---|
| `outputs/tables/h2_verdict.csv` | Pre-registered H2 decision per label (hard trap, trap-like 1/5/10%) |
| `outputs/tables/h2_detection.csv` | Every label x detector: city-mean AUC with 95% city-bootstrap CI, pooled AUC, average precision, top-1% precision/recall |
| `outputs/tables/h2_paired.csv` | A vs each baseline, paired by city: AUC difference, CI, wins/ties/losses, Wilcoxon p |
| `outputs/tables/h2_roles.csv` | Trap roles (sink, feeder, isolated fragment, no way in, normal) and their amplification |
| `outputs/tables/h2_cities.csv`, `h2_city_auc.csv` | Per-city results |
| `outputs/tables/h2_cases.csv` | Per hard-trap case: flagged in the city's top 1% by A / by low out-degree? |
| `outputs/tables/h2_near_traps.csv` | Highest-amplification intersections that are not hard traps |
| `outputs/tables/pagerank_solver_check.csv` | Power iteration vs direct sparse solve, every city and damping factor |

Labels never use PageRank. Detector directions are fixed in advance, and cities (not intersections) are the unit for CIs and paired tests. The write-up is in `report/pagerank_scc_h2.md`.
