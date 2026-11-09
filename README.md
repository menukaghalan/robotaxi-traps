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
| `src/pagerank.py` | Our own PageRank: sparse power iteration with teleportation, three dead-end modes (`teleport`, `leak`, `self`), exact linear solve for checking, amplification A(v) = PR(0.99) / PR(0.85) |
| `src/toy_graph.py` | 12-node validation graph: two-way core, one-way spider trap, dead end |
| `src/scc.py` | Strongly connected components and hard-trap labels (cannot reach the largest SCC) |
| `src/pagerank_figures.py` | Spider-trap figures and `outputs/tables/toy_pagerank.csv` |
| `src/cities.py` | Looks up each city's centre (configs/cities.csv) and Parquet files |
| `src/city_pagerank.py` | PageRank + amplification + hard traps for real cities from the Parquet tables |
| `src/trap_cases.py` | Hard-trap tagging worksheet and numbered city maps |
| `tests/` | Checks against NetworkX and the exact solve, Chapter 5 behaviour, SCC labels |

NetworkX PageRank is used **only** in `tests/`, as a reference answer.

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

`outputs/tables/hard_trap_tagging.csv` has one row per case (connected hard-trap nodes grouped together) with road names, OSM tags and a map link. Fill in `tag` with `real`, `map error` or `boundary artifact`; re-running keeps tags and notes already entered. Case numbers match the labels on `outputs/figures/city_traps/<city>_traps_amplification.png`.
