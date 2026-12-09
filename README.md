# Where Would a Robotaxi Get Stuck?

### Analyzing Urban Road Networks Using PageRank and Graph Connectivity

**Course:** CS6100 — Big Data

## Project Overview

This project investigates whether the structure of urban road networks can reveal potential routing difficulties for autonomous vehicles.

We analyze directed road networks from 50 US cities using PageRank, graph connectivity, and machine learning.

The project focuses on three research questions:

- **H1:** Are one-way street patterns associated with greater escape difficulty?
- **H2:** Can PageRank amplification help identify trap-like intersections?
- **H3:** Can local road-network features predict potential routing difficulties in unseen cities?

## Data Collection

Road-network data was collected using OpenStreetMap and OSMnx.

The dataset contains:

- 50 US cities
- 188,408 nodes
- 489,307 directed edges
- GraphML and Parquet datasets

Each city was analyzed within an inner 3 km study area, using a larger downloaded graph to provide surrounding connectivity.

## Project Components

### Member 1 — Data Engineering

Notebooks 01–06 cover:

- City selection and data collection
- GraphML and Parquet preparation
- Road-network exploratory analysis
- One-way road statistics
- Performance and memory benchmarking

### Member 2 — PageRank and Connectivity

- Custom PageRank implementation
- PageRank amplification
- Strongly connected components
- Reachability and candidate hard-trap detection

### Member 3 — Escape Analysis and Machine Learning

- Escape difficulty analysis
- Local graph features
- Predictive modeling
- Cross-city evaluation

## Repository Structure

- `notebooks/` — Data engineering and benchmarking notebooks
- `configs/` — City selection and configuration files
- `data/parquet/` — Road-network node and edge datasets
- `outputs/tables/` — Analysis and benchmark results
- `outputs/figures/` — Charts and visualizations
- `src/` — Graph algorithms and predictive methods
- `tests/` — Algorithm validation tests

Some components are maintained on separate development branches until integration.

## Data Engineering Results

The 50-city data collection and exploratory analysis are complete.

Philadelphia and New York showed the highest one-way directed-edge shares in the selected study areas.

These percentages describe network characteristics, not confirmed physical routing traps.

## Advanced Python Benchmarks

We compared pandas, Polars, and DuckDB on the original 50-city dataset.

| Tool | Median Time | Peak Memory |
|---|---:|---:|
| pandas | 0.303 s | 174.13 MiB |
| Polars | 0.062 s | 116.73 MiB |
| DuckDB | 0.042 s | 134.37 MiB |

DuckDB was approximately 7.18 times faster than pandas for this workload.

A separate experiment used 19.6 million replicated edge records to evaluate processing scalability.

These replicated records are synthetic benchmark data, not additional real-world road observations.

## Important Limitations

- Graph-based routing restrictions are not necessarily real-world Robotaxi traps.
- OpenStreetMap may contain missing or inaccurate road connections.
- PageRank is a network-analysis tool, not a replacement for navigation.
- Synthetic benchmark results do not establish real-world traffic performance.
- Benchmark measurements depend on the tested workload and environment.

## Reproducibility

The data engineering workflow is documented in the six numbered notebooks.

Notebook 06 contains the benchmark setup, validation, performance measurements, and output-generation code.

The notebooks were developed using Python and Google Colab.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest              # run all tests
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
| `src/trap_tags.py` | Hand tags x trap roles: `outputs/tables/hard_trap_tags_by_role.csv` and `outputs/figures/hard_trap_tags.png` (CSV inputs only) |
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

## Ch12 escape ratio, H1 and H3

| File | What it does |
|---|---|
| `src/escape.py` | Escape ratio ε(v): legal driving distance to the nearest exit divided by the same distance with every street two-way (two multi-source Dijkstra runs from the exits). ε = ∞ exactly for the hard traps; nodes within 200 m of an exit are skipped |
| `src/escape_figures.py` | Escape-ratio histogram and map for one city |
| `src/features.py` | The ten local features (within two hops) and the trap-like labels (hard trap, or ε in the top 1/5/10%) |
| `src/h1_city_summary.py` | H1 table: one-way share and hard-to-leave share for each city |
| `src/h1_figures.py` | H1 test (Spearman ρ across the 50 cities) and figure |
| `src/perceptron.py` | Our own perceptron, plain and averaged, trained online with class weights |
| `src/train.py` | H3 training: streaming linear SVM and two perceptrons, five folds of ten whole cities, ε cutoff and feature scaling set on the training cities only |
| `src/evaluate.py` | H3 scoring with `src/detection.py` (as for H2): macro AUC with city-bootstrap CI, paired tests against the degree and best-single-feature baselines, breakdown by hard trap / detour-only and by distance |

```bash
python src/city_pagerank.py --all     # if data/pagerank is missing
python src/escape.py --all            # data/escape/<stem>.parquet
python src/features.py --all          # data/features/<stem>.parquet
python src/h1_city_summary.py         # outputs/tables/h1_city_escape.csv
python src/h1_figures.py              # outputs/tables/h1_{correlation,thirds}.csv + outputs/figures/h1_oneway_vs_escape.png
python src/train.py                   # data/h3/scores_{1,5,10}.parquet + outputs/tables/h3_{folds,fold_info}.csv
python src/evaluate.py                # outputs/tables/h3_*.csv + outputs/figures/h3_auc.png
python src/escape_figures.py --city Boston
```

`python src/train.py --final-weights` and then `python src/evaluate.py --final-weights` reproduce the first H3 run, in which every model kept its last weights instead of the average. They write the same tables with a `_final_weights` suffix.

| Output | Contents |
|---|---|
| `outputs/tables/h1_correlation.csv` | H1 test: Spearman ρ and p for the main measure (ε at or above the pooled 95th percentile) and the check (ε ≥ 1.5) |
| `outputs/tables/h1_city_escape.csv`, `h1_thirds.csv` | Per-city H1 values, and the median city in each third by one-way share |
| `outputs/tables/h3_verdict.csv` | H3 decision per label (trap-like 1/5/10%; 5% is the main label) |
| `outputs/tables/h3_results.csv` | Every label x detector: macro AUC with CI, macro AP, pooled AUC / AP, precision / recall / F1 at a training-chosen cut |
| `outputs/tables/h3_paired.csv` | Each model vs each baseline, paired by city: AUC difference, CI, wins/ties/losses, Wilcoxon p |
| `outputs/tables/h3_breakdown.csv` | 5% label: hard traps vs detour-only positives, and results by distance from the city centre |
| `outputs/tables/h3_city_auc.csv`, `h3_weights.csv` | Per-city AUC and AP, and the SVM weights averaged over folds |
| `outputs/tables/h3_folds.csv`, `h3_fold_info.csv` | Test cities in each fold, and each fold's cutoff, class counts, class weights and F1 thresholds |

Features are strictly local (within two hops) and never use SCC membership, ε, distance to an exit or to the centre, PageRank or amplification. Train and test are split by whole city, and nothing from a test city is used to set the cutoff, the scaling or the class weights. The write-up is the Member 3 section of the final report.
