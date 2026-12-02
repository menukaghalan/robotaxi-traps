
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
