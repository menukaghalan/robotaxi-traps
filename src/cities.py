"""Find each city's metadata and Parquet files.

Parquet tables live at data/parquet/{nodes,edges}/city=<stem>/data.parquet.
The data-collection notebooks used two naming rules for <stem>, so we follow
the same lookup: try "<city>_<state>" first (e.g. albany_ny), then "<city>"
(e.g. boston). Plain "portland" belongs to Portland, ME only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "parquet"
CITIES_CSV = ROOT / "configs" / "cities.csv"


def load_cities() -> pd.DataFrame:
    df = pd.read_csv(CITIES_CSV)
    df["stem"] = [city_stem(c, s) for c, s in zip(df["city"], df["state"])]
    return df


def _exists(stem: str) -> bool:
    return all((PARQUET / t / f"city={stem}" / "data.parquet").exists() for t in ("nodes", "edges"))


def city_stem(city: str, state: str) -> str:
    old = city.strip().lower().replace(" ", "_")
    new = f"{old}_{state.strip().lower()}"
    if _exists(new):
        return new
    if _exists(old) and (old != "portland" or state.strip().upper() == "ME"):
        return old
    raise FileNotFoundError(f"no Parquet data for {city}, {state}")


def city_tables(stem: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_parquet(PARQUET / "nodes" / f"city={stem}" / "data.parquet")
    edges = pd.read_parquet(PARQUET / "edges" / f"city={stem}" / "data.parquet")
    return nodes, edges


def find_city(name: str, state: str | None = None) -> pd.Series:
    """Look up one row of configs/cities.csv by city name (and state if ambiguous)."""
    df = load_cities()
    m = df["city"].str.lower() == name.strip().lower()
    if state:
        m &= df["state"].str.upper() == state.strip().upper()
    if m.sum() != 1:
        options = ", ".join(f"{c} {s}" for c, s in zip(df.loc[m, "city"], df.loc[m, "state"]))
        raise ValueError(f"{name!r} matched {int(m.sum())} cities ({options}); pass --state")
    return df[m].iloc[0]
