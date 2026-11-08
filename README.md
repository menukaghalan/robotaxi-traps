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
| `tests/` | Checks against NetworkX and the exact solve, Chapter 5 behaviour, SCC labels |

NetworkX PageRank is used **only** in `tests/`, as a reference answer.

```bash
python src/pagerank_figures.py

python src/city_pagerank.py --city Boston --plot
python src/city_pagerank.py --city Portland --state OR
python src/city_pagerank.py --all          # all 50 cities, about 5 seconds
```

`city_pagerank.py` reads `data/parquet/{nodes,edges}/city=<stem>/data.parquet` (copy the shared Drive data into `data/`), writes `data/pagerank/<stem>.parquet` (one row per node), `outputs/tables/pagerank_city_summary.csv` with `--all`, and with `--plot` a map in `outputs/figures/city_traps/`.
