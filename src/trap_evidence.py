"""Collect OpenStreetMap evidence for every hard-trap case and suggest a tag.

Run `python src/trap_cases.py` first, then:
    python src/trap_evidence.py              # fetch what is missing, then analyse
    python src/trap_evidence.py --offline    # analyse from the cache only
    python src/trap_evidence.py --city Boston --case 3 --verbose

For each case of outputs/tables/hard_trap_tagging.csv (same case ids, rebuilt
with trap_cases.find_cases) we ask the OSM API (read-only, about one request
per second) for:
    nodes?nodes=...       tags of every case node (barriers, access, deleted?)
    node/<id>/ways        every way that uses a case node, with its tags
    map?bbox=...          a small box around each end of the trap, so we also
                          see the inside nodes of closed loops, barriers on the
                          continuation and where the continuation leads
    ways?ways=...         the ways the graph was built from, to spot edits
    way/<id>/history      only for ways edited after the download date
    way/<id>/full         only to follow a drivable exit the graph lacks
Raw responses are cached (gzipped XML) under data/osm_cache/, so a re-run
makes no network calls.

The "drive" network that OSMnx 2.x downloads keeps a way only if it passes
DRIVE_FILTER below (every `!~` is an unanchored regex non-match, and a missing
key passes). A trap's END is its terminal SCC: one node with no out-edges
("dead end") or a group with no edge leaving it ("closed loop"); the end set
also holds the OSM nodes inside the loop's edges. From every node of the end
set we list each legal move (respecting oneway) along a way to a node outside
the set. Such a "continuation" is either a way that passes the filter, or one
the filter dropped, put in one category:
    private          car access no/private/... , service=private/emergency_access
    closed           highway=construction/proposed/abandoned/...
    non_car          footway, pedestrian, cycleway, path, steps, ... (no car permit)
    public_drivable  anything else a car may use (service roads, alleys,
                     parking aisles, driveways, tracks, ...)
A blocking barrier (gate, bollard, ...) within 60 m along a continuation
makes it count as private.

Suggested tag for each end, first rule that applies:
    1. boundary artifact  end within 250 m of the download box edge, or a
                          drivable way leaves the end and reaches the box edge
                          before any junction (see "Simplified edges" below)
    2. map error          OSM changed since the download in a way that matters
                          (end node deleted, oneway/highway changed, way split
                          off, a new drivable exit) -> "since fixed" map error
    3. unclear            the API returned nothing for an end node
    4. filter artifact    the road into the end is not open to cars (busway,
                          access=no, ...): the filter kept a road cars cannot use;
                          also "islands" no road leads into, made only of
                          non-roads such as highway=bus_stop platforms
    5. filter artifact    the end node is a parking-garage entrance
                          (amenity=parking_entrance): the garage interior is
                          not part of the drive network
    5b. real              a blocking barrier sits on an end node
    6. download gap       current OSM has a drivable exit, unchanged since before
                          the download, that the graph lacks and that is not
                          explained by the box cut (proposed tag; check by hand)
    7. filter artifact    a public_drivable continuation exists: a real car can
                          drive on, but the drive filter dropped that way
    8. real               only private or closed continuations
    9. map error          only non_car continuations (one-way street ending at
                          a footpath: wrong oneway tag or missing link)
   10. map error          no continuation at all (the one-way road just stops,
                          or an isolated road fragment nothing connects to)
Ways without a highway tag (building or parking outlines sharing a node) are
ignored, and a drivable exit that only loops back into the trap is not an exit.
A case with several ends gets the common tag, or `unclear` if they disagree.
`filter artifact` and `download gap` are proposed extra tags; the person
tagging decides whether to keep them or merge them. The suggestion never overwrites the worksheet.

Simplified edges: OSMnx 2.x (graph_from_polygon) downloads a buffered box,
SIMPLIFIES the graph and only then drops the nodes outside the box. A
simplified edge runs from one junction to the next, so if a road has no
junction between the trap end and the box edge, the whole edge disappears,
even when the end is kilometres inside the box (typical for motorways). For
every drivable exit the graph lacks we therefore walk along the road in OSM
(way/<id>/full and node/<id>/ways) until it reaches a graph node, a junction
or the box edge.

Writes outputs/tables/hard_trap_evidence.csv (UTF-8 with BOM, one row per case).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

from cities import city_tables, load_cities
from city_pagerank import distance_m
from trap_cases import WORKSHEET, NEAR_BOX_EDGE_M, _values, box_edge_gap_m, find_cases

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "osm_cache"
EVIDENCE = ROOT / "outputs" / "tables" / "hard_trap_evidence.csv"
API = "https://api.openstreetmap.org/api/0.6"
USER_AGENT = "robotaxi-traps-course-project/0.1"
MAP_PAD_M = 60.0
BARRIER_LOOKAHEAD_M = 60.0

# OSMnx 2.x network_type="drive": a way is dropped if any (key, regex) matches (`!~`).
DRIVE_FILTER = [
    ("area", "yes"),
    ("access", "private"),
    ("highway", "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|"
                "escalator|footway|no|path|pedestrian|planned|platform|proposed|raceway|razed|"
                "service|steps|track"),
    ("motor_vehicle", "no"),
    ("motorcar", "no"),
    ("service", "alley|driveway|emergency_access|parking|parking_aisle|private"),
]
OSMNX_ONEWAY = {"yes", "true", "1", "-1", "reverse", "T", "F"}
CLOSED_HIGHWAYS = {"construction", "proposed", "planned", "abandoned", "razed", "disused", "no"}
NON_CAR_HIGHWAYS = {"footway", "path", "pedestrian", "cycleway", "steps", "bridleway", "corridor",
                    "elevator", "escalator", "platform", "bus_guideway", "busway", "raceway",
                    "bus_stop"}
NO_CAR = {"no", "private", "agricultural", "forestry", "delivery", "permit", "emergency",
          "bus", "psv", "military", "use_sidepath"}
CAR_OK = {"yes", "permissive", "destination", "designated", "customers"}
BLOCKING_BARRIERS = {"gate", "lift_gate", "swing_gate", "sliding_gate", "bollard", "block", "chain",
                     "jersey_barrier", "fence", "wall", "kissing_gate", "turnstile", "planter",
                     "full-height_turnstile", "cycle_barrier", "log", "rope", "debris", "yes",
                     "bus_trap", "sump_buster", "barrier_board", "motorcycle_barrier", "wedge",
                     "hampshire_gate", "spikes", "guard_rail", "retaining_wall"}
HIGHWAY_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                "residential", "living_street", "service", "busway"]


# ---------------------------------------------------------------- OSM API

class OsmApi:
    """Polite, cached GET client for the OSM API v0.6."""

    def __init__(self, cache: Path = CACHE, offline: bool = False, min_interval: float = 1.1):
        self.cache, self.offline, self.min_interval = cache, offline, min_interval
        self.requests = 0
        self._last = 0.0

    def get(self, path: str, name: str) -> tuple[int, bytes]:
        """Return (status, body) for API path, e.g. 'node/1/ways', caching on disk."""
        body_file = self.cache / f"{name}.xml.gz"
        status_file = self.cache / f"{name}.status"
        if body_file.exists():
            return 200, gzip.decompress(body_file.read_bytes())
        if status_file.exists():
            return int(status_file.read_text().strip()), b""
        if self.offline:
            return -1, b""
        status, body = self._fetch(f"{API}/{path}")
        body_file.parent.mkdir(parents=True, exist_ok=True)
        if status == 200:
            body_file.write_bytes(gzip.compress(body))
        elif status in (400, 404, 410):
            status_file.write_text(str(status))
        return status, body

    def _fetch(self, url: str, tries: int = 6) -> tuple[int, bytes]:
        for attempt in range(tries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code in (400, 404, 410):
                    return e.code, b""
                if e.code != 429 and e.code < 500:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(min(2 ** (attempt + 1), 60))
        raise RuntimeError(f"giving up on {url}")


def parse_osm(xml: bytes) -> dict:
    """Parse OSM API XML into {'nodes': {id: {...}}, 'ways': {id: {...}}}."""
    out = {"nodes": {}, "ways": {}}
    if not xml:
        return out
    for el in ET.fromstring(xml):
        if el.tag not in ("node", "way"):
            continue
        item = {"tags": {t.get("k"): t.get("v") for t in el.findall("tag")},
                "visible": el.get("visible", "true") == "true",
                "version": int(el.get("version", 0)), "timestamp": el.get("timestamp", "")}
        if el.tag == "node":
            if el.get("lat") is not None:
                item["lat"], item["lon"] = float(el.get("lat")), float(el.get("lon"))
            out["nodes"][int(el.get("id"))] = item
        else:
            item["nodes"] = [int(nd.get("ref")) for nd in el.findall("nd")]
            out["ways"][int(el.get("id"))] = item
    return out


def parse_history(xml: bytes) -> list[dict]:
    """All versions of one element, oldest first."""
    if not xml:
        return []
    versions = []
    for el in ET.fromstring(xml):
        versions.append({"version": int(el.get("version", 0)), "timestamp": el.get("timestamp", ""),
                         "visible": el.get("visible", "true") == "true",
                         "tags": {t.get("k"): t.get("v") for t in el.findall("tag")},
                         "nodes": [int(nd.get("ref")) for nd in el.findall("nd")]})
    return sorted(versions, key=lambda v: v["version"])


class Store:
    """Everything fetched so far, plus where we know a node's full way list."""

    def __init__(self):
        self.nodes: dict[int, dict] = {}
        self.ways: dict[int, dict] = {}
        self.ways_of: dict[int, set[int]] = {}
        self.complete: set[int] = set()
        self.boxes: list[tuple[float, float, float, float]] = []
        self.missing: set[int] = set()

    def add(self, data: dict) -> None:
        for kind in ("nodes", "ways"):
            mine = getattr(self, kind)
            for i, item in data[kind].items():
                if i not in mine or item["version"] >= mine[i]["version"]:
                    mine[i] = item
        for wid, w in data["ways"].items():
            if w["visible"]:
                for n in w["nodes"]:
                    self.ways_of.setdefault(n, set()).add(wid)

    def knows_all_ways(self, nid: int) -> bool:
        if nid in self.complete:
            return True
        node = self.nodes.get(nid)
        if not node or "lat" not in node:
            return False
        return any(b[0] <= node["lon"] <= b[2] and b[1] <= node["lat"] <= b[3] for b in self.boxes)


# ---------------------------------------------------------------- tag logic

def drive_filter_failures(tags: dict) -> list[str]:
    """Clauses of the OSMnx drive filter a way fails ([] = kept in the graph)."""
    if "highway" not in tags:
        return ["no highway tag"]
    return [f"{k}={tags[k]}" for k, pattern in DRIVE_FILTER
            if k in tags and re.search(pattern, tags[k])]


def passes_drive_filter(tags: dict) -> bool:
    return not drive_filter_failures(tags)


def osmnx_oneway(tags: dict) -> bool:
    """OSMnx's own oneway rule (used to build the downloaded graph)."""
    return tags.get("oneway") in OSMNX_ONEWAY or tags.get("junction") == "roundabout"


def directions(tags: dict) -> tuple[bool, bool]:
    """(forward, backward) travel allowed along the way's node order, by OSM rules."""
    ow = tags.get("oneway", "")
    if ow in ("yes", "true", "1"):
        return True, False
    if ow in ("-1", "reverse"):
        return False, True
    if ow == "no" or ow in ("reversible", "alternating"):
        return True, True
    if tags.get("junction") in ("roundabout", "circular") or tags.get("highway") in ("motorway", "motorway_link"):
        return True, False
    return True, True


def car_access(tags: dict) -> str | None:
    """Most specific car access value (motorcar > motor_vehicle > vehicle > access)."""
    for key in ("motorcar", "motor_vehicle", "vehicle", "access"):
        if key in tags:
            return tags[key]
    return None


def _restricted(value: str | None) -> bool:
    if value is None:
        return False
    parts = {p.strip() for p in value.split(";")}
    return bool(parts) and parts <= NO_CAR


def way_category(tags: dict) -> str:
    """private / closed / non_car / public_drivable, ignoring the drive filter."""
    hw = tags.get("highway", "")
    if hw in CLOSED_HIGHWAYS or "highway" not in tags or tags.get("abandoned") == "yes" \
            or tags.get("disused") == "yes":
        return "closed"
    if _restricted(car_access(tags)) or tags.get("service") in ("private", "emergency_access"):
        return "private"
    if hw in NON_CAR_HIGHWAYS and car_access(tags) not in CAR_OK:
        return "non_car"
    return "public_drivable"


def car_legal(tags: dict) -> bool:
    return way_category(tags) == "public_drivable"


def blocking_barrier(tags: dict) -> str | None:
    """Text like 'barrier=gate access=private' if the node stops a car, else None."""
    b = tags.get("barrier")
    if b is None:
        return None
    acc = car_access(tags)
    if b not in BLOCKING_BARRIERS or (acc in CAR_OK and not _restricted(acc)):
        return None
    return f"barrier={b}" + (f" access={acc}" if acc else "")


def way_text(wid: int, tags: dict) -> str:
    """Compact description, e.g. 'w123 service=parking_aisle access=-'."""
    hw = tags.get("highway", "?")
    parts = [f"w{wid}", hw if hw != "service" else f"service={tags.get('service', '-')}"]
    if hw != "service" and "service" in tags:
        parts.append(f"service={tags['service']}")
    acc = car_access(tags)
    if hw == "service" or acc:
        parts.append(f"access={acc or '-'}")
    for key in ("oneway", "junction", "area", "abandoned", "disused"):
        if key in tags:
            parts.append(f"{key}={tags[key]}")
    if tags.get("name"):
        parts.append(f'"{tags["name"]}"')
    return " ".join(parts)


# ---------------------------------------------------------------- graph side

def end_mask(df: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    """Same rule as find_cases: a node is an end if its SCC has no edge out."""
    idx = pd.Series(np.arange(len(df)), index=df["osmid"].to_numpy())
    known = edges["u"].isin(idx.index) & edges["v"].isin(idx.index)
    src = idx.loc[edges.loc[known, "u"].to_numpy()].to_numpy()
    dst = idx.loc[edges.loc[known, "v"].to_numpy()].to_numpy()
    scc = df["scc_label"].to_numpy()
    crossing = scc[src] != scc[dst]
    return ~np.isin(scc, np.unique(scc[src[crossing]]))


def parse_linestring(wkt: str | None) -> list[tuple[float, float]]:
    """'LINESTRING (x y, x y)' -> [(x, y), ...]; [] for a straight edge."""
    if not wkt or "(" not in wkt:
        return []
    inside = wkt[wkt.index("(") + 1:wkt.rindex(")")]
    return [tuple(map(float, pt.split())) for pt in inside.split(",")]


def graphml_edges(path: Path, wanted: set[int]) -> tuple[str, list[dict]]:
    """Download date and the GraphML edges touching any wanted node."""
    keys, created, found = {}, "", []
    for _, el in ET.iterparse(path, events=("end",)):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "key":
            keys[el.get("id")] = el.get("attr.name")
        elif tag == "data" and keys.get(el.get("key")) == "created_date":
            created = el.text or ""
        elif tag == "edge":
            u, v = int(el.get("source")), int(el.get("target"))
            if u in wanted or v in wanted:
                attrs = {keys.get(d.get("key")): d.text for d in el if d.tag.endswith("data")}
                found.append({"u": u, "v": v, "ways": [int(w) for w in _values(attrs.get("osmid"))],
                              "highway": _values(attrs.get("highway")),
                              "oneway": _values(attrs.get("oneway")),
                              "name": _values(attrs.get("name")),
                              "geometry": parse_linestring(attrs.get("geometry"))})
            el.clear()
        elif tag == "node":
            el.clear()
    return created, found


def load_city(row) -> dict | None:
    """Cases of one city (ids as in the worksheet) with their ends and edges."""
    stem = row["stem"]
    df = pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet").reset_index(drop=True)
    _, edges = city_tables(stem)
    lon0, lat0, half = float(row["longitude"]), float(row["latitude"]), float(row["download_radius_m"])
    cases = find_cases(df, edges, lon0, lat0, half)
    if not cases:
        return None
    is_end = end_mask(df, edges)
    osmid, scc = df["osmid"].to_numpy().astype(np.int64), df["scc_label"].to_numpy()
    for c in cases:
        m = c["members"]
        ends = m[is_end[m]]
        c["member_ids"] = set(map(int, osmid[m]))
        c["end_groups"] = [sorted(map(int, osmid[ends[scc[ends] == s]])) for s in np.unique(scc[ends])]
    wanted = set().union(*(c["member_ids"] for c in cases))
    created, g_edges = graphml_edges(ROOT / "data" / "raw_graphs" / f"{stem}.graphml.xml", wanted)
    for c in cases:
        c["edges"] = [e for e in g_edges if e["u"] in c["member_ids"] or e["v"] in c["member_ids"]]
    coords = dict(zip(osmid, zip(df["x"].to_numpy(), df["y"].to_numpy())))
    return {"row": row, "stem": stem, "cases": cases, "frame": (lon0, lat0, half),
            "created": created, "coords": coords,
            "main": dict(zip(osmid, df["reaches_largest_scc"].to_numpy()))}


# ---------------------------------------------------------------- fetching

def group_bbox(city: dict, group: list[int], pad_m: float = MAP_PAD_M) -> tuple[float, float, float, float]:
    xs, ys = zip(*(city["coords"][n] for n in group))
    lat = float(np.mean(ys))
    dlat = pad_m / 111_320.0
    dlon = dlat / max(np.cos(np.radians(lat)), 0.1)
    return (round(min(xs) - dlon, 6), round(min(ys) - dlat, 6), round(max(xs) + dlon, 6), round(max(ys) + dlat, 6))


def _key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def fetch_city(city: dict, api: OsmApi, store: Store) -> None:
    """Fetch (or read from cache) all evidence for one city's cases."""
    members = sorted(set().union(*(c["member_ids"] for c in city["cases"])))
    for i in range(0, len(members), 100):
        ids = ",".join(map(str, members[i:i + 100]))
        store.add(parse_osm(api.get(f"nodes?nodes={ids}", f"nodes/{_key(ids)}")[1]))
    way_ids = sorted({w for c in city["cases"] for e in c["edges"] for w in e["ways"]})
    for i in range(0, len(way_ids), 100):
        ids = ",".join(map(str, way_ids[i:i + 100]))
        status, body = api.get(f"ways?ways={ids}", f"ways/{_key(ids)}")
        if status == 200:
            store.add(parse_osm(body))
        else:  # one missing id fails the batch; fall back to single ways
            for w in way_ids[i:i + 100]:
                store.add(parse_osm(api.get(f"way/{w}", f"way/{w}")[1]))
    for n in members:
        status, body = api.get(f"node/{n}/ways", f"node_ways/{n}")
        if status == 200:
            store.add(parse_osm(body))
            store.complete.add(n)
        elif status in (404, 410):
            store.missing.add(n)
    for c in city["cases"]:
        for group in c["end_groups"]:
            for pad in (MAP_PAD_M, 20.0):
                box = group_bbox(city, group, pad)
                text = ",".join(f"{v:.6f}" for v in box)
                status, body = api.get(f"map?bbox={text}", f"map/{_key(text)}")
                if status == 200:
                    store.add(parse_osm(body))
                    store.boxes.append(box)
                    break


class Histories:
    """Way histories, fetched on first use (only for ways edited after the download)."""

    def __init__(self, api: OsmApi):
        self.api, self.seen = api, {}

    def get(self, wid: int) -> list[dict]:
        if wid not in self.seen:
            self.seen[wid] = parse_history(self.api.get(f"way/{wid}/history", f"way_history/{wid}")[1])
        return self.seen[wid]


def version_at(history: list[dict], when: str) -> dict | None:
    """The version of an element that was current at ISO time `when` (None = not yet created)."""
    old = [v for v in history if v["timestamp"] <= when]
    return old[-1] if old else None


# ---------------------------------------------------------------- analysis

def edge_inside_nodes(edge: dict, store: Store, at: dict | None = None) -> list[int]:
    """OSM nodes strictly between the edge's graph nodes u and v.

    Uses the edge geometry (matched to OSM node coordinates via `at`, a
    {(lon, lat): node id} index); falls back to the shortest path along the
    edge's ways when the geometry cannot be matched.
    """
    inner = edge.get("geometry", [])[1:-1]
    if at is not None:
        found = [at.get((round(x, 7), round(y, 7))) for x, y in inner]
        if all(found):
            return found
    u, v, way_ids = edge["u"], edge["v"], edge["ways"]
    adj: dict[int, set[int]] = {}
    for w in way_ids:
        nodes = store.ways.get(w, {}).get("nodes", [])
        for a, b in zip(nodes, nodes[1:]):
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    prev, todo = {u: None}, deque([u])
    while todo:
        a = todo.popleft()
        if a == v:
            path = []
            while prev[a] is not None and prev[a] != u:
                a = prev[a]
                path.append(a)
            return path
        for b in adj.get(a, ()):
            if b not in prev:
                prev[b] = a
                todo.append(b)
    return []


def moves(nid: int, store: Store):
    """Every legal one-step move from nid: (way id, step +1/-1, next node, index of nid)."""
    for wid in sorted(store.ways_of.get(nid, ())):
        way = store.ways[wid]
        fwd, bwd = directions(way["tags"])
        nodes = way["nodes"]
        for i in (j for j, n in enumerate(nodes) if n == nid):
            if fwd and i + 1 < len(nodes):
                yield wid, 1, nodes[i + 1], i
            if bwd and i > 0:
                yield wid, -1, nodes[i - 1], i


def barrier_ahead(wid: int, i: int, step: int, store: Store, limit_m: float = BARRIER_LOOKAHEAD_M) -> str | None:
    """First blocking barrier within limit_m along way wid from index i in direction step."""
    nodes = store.ways[wid]["nodes"]
    walked, j = 0.0, i
    while 0 <= j + step < len(nodes):
        a, b = store.nodes.get(nodes[j], {}), store.nodes.get(nodes[j + step], {})
        if "lat" not in a or "lat" not in b:
            return None
        walked += float(distance_m([b["lon"]], [b["lat"]], a["lon"], a["lat"])[0])
        if walked > limit_m:
            return None
        j += step
        found = blocking_barrier(b.get("tags", {}))
        if found:
            return f"n{nodes[j]} {found}"
    return None


def reconnects(start: set[int], store: Store, main: dict, limit: int = 3000) -> tuple[bool, list[int]]:
    """Can a car leave `start` on public ways and reach the main network? (yes, way ids used)."""
    prev, todo = {n: None for n in start}, deque(start)
    while todo and len(prev) < limit:
        a = todo.popleft()
        if a not in start and main.get(a, False):
            used = []
            while prev[a] is not None:
                a, wid = prev[a]
                used.append(wid)
            return True, list(dict.fromkeys(reversed(used)))
        for wid, _, b, _ in moves(a, store):
            if b in prev or not car_legal(store.ways[wid]["tags"]):
                continue
            if blocking_barrier(store.nodes.get(b, {}).get("tags", {})):
                continue
            prev[b] = (a, wid)
            todo.append(b)
    return False, []


def trace_exit(city: dict, api: OsmApi, store: Store, nid: int, wid: int, step: int,
               max_ways: int = 40) -> tuple[str, str, int | None]:
    """Follow a drivable exit until a graph node, a junction or the box edge.

    Returns (kind, detail, node) with kind 'outside', 'graph node',
    'junction', 'stops' or 'unknown', and the node where the walk ended.
    """
    lon0, lat0, half = city["frame"]
    graph_nodes = city["coords"]
    walked, prev = 0.0, nid
    for _ in range(max_ways):
        if len(store.ways.get(wid, {}).get("nodes", [])) and not all(
                "lat" in store.nodes.get(n, {}) for n in store.ways[wid]["nodes"]):
            store.add(parse_osm(api.get(f"way/{wid}/full", f"way_full/{wid}")[1]))
        nodes = store.ways[wid]["nodes"]
        i = nodes.index(prev)
        j = i + step
        while 0 <= j < len(nodes):
            a, b = store.nodes.get(nodes[j - step], {}), store.nodes.get(nodes[j], {})
            if "lat" not in a or "lat" not in b:
                return "unknown", f"no coordinates near n{nodes[j]}", None
            walked += float(distance_m([b["lon"]], [b["lat"]], a["lon"], a["lat"])[0])
            if box_edge_gap_m([b["lon"]], [b["lat"]], lon0, lat0, half)[0] < 0:
                return "outside", f"{walked:.0f} m", nodes[j]
            if nodes[j] in graph_nodes:
                return "graph node", f"n{nodes[j]} after {walked:.0f} m", nodes[j]
            j += step
        prev = nodes[j - step]
        if prev not in store.complete:
            status, body = api.get(f"node/{prev}/ways", f"node_ways/{prev}")
            if status == 200:
                store.add(parse_osm(body))
                store.complete.add(prev)
        nxt = [(w, st) for w, st, _, _ in moves(prev, store)
               if w != wid and passes_drive_filter(store.ways[w]["tags"])]
        if not nxt:
            return "stops", f"n{prev} after {walked:.0f} m", prev
        if len(nxt) > 1:
            return "junction", f"n{prev} after {walked:.0f} m", prev
        wid, step = nxt[0]
    return "unknown", f"gave up after {walked:.0f} m", None


def end_evidence(city: dict, case: dict, group: list[int], store: Store, histories: Histories,
                 trace=None) -> dict:
    """Evidence for one end (terminal SCC) of a case."""
    lon0, lat0, half = city["frame"]
    when = city["created"].replace(" ", "T") + "Z"
    group_set = set(group)
    inner = [e for e in case["edges"] if e["u"] in group_set and e["v"] in group_set]
    end_set = set(group)
    at = {(round(d["lon"], 7), round(d["lat"], 7)): i for i, d in store.nodes.items() if "lat" in d}
    for e in inner:
        end_set.update(edge_inside_nodes(e, store, at))
    graph_ways = {w for e in case["edges"] for w in e["ways"]}
    into = [e for e in case["edges"] if e["v"] in group_set and e["u"] not in group_set]
    island = not any(e["u"] not in case["member_ids"] for e in case["edges"])
    ev = {"end_nodes": group, "gap_m": float(min(box_edge_gap_m([city["coords"][n][0]], [city["coords"][n][1]],
                                                                  lon0, lat0, half)[0] for n in group)),
          "deleted": [n for n in group if n in store.missing or not store.nodes.get(n, {}).get("visible", True)],
          "unchecked": [n for n in end_set if not store.knows_all_ways(n)],
          "box_cut": [], "changes": [], "edited": [], "drive_exits": [], "continuations": [],
          "end_barriers": [], "incoming": [], "incoming_car_legal": True, "island": island}
    ev["near_box_edge"] = ev["gap_m"] <= NEAR_BOX_EDGE_M
    ev["parking_entrances"] = []
    for n in sorted(end_set):
        b = store.nodes.get(n, {}).get("tags", {})
        if b.get("amenity") == "parking_entrance":
            extra = " ".join(f"{k}={b[k]}" for k in ("parking", "access") if k in b)
            ev["parking_entrances"].append(f"n{n} amenity=parking_entrance {extra}".strip())
        if blocking_barrier(b):
            ev["end_barriers"].append(f"n{n} {blocking_barrier(b)}")
        elif "barrier" in b:
            ev["edited"].append(f"n{n} barrier={b['barrier']} (not blocking)")
    # incoming roads as downloaded vs. now
    legal = []
    for e in into + inner:
        for w in e["ways"]:
            cur = store.ways.get(w)
            if cur is None or not cur["visible"]:
                ev["changes"].append(f"w{w} deleted since download")
                continue
            if e in into:
                ev["incoming"].append(way_text(w, cur["tags"]))
                legal.append(car_legal(cur["tags"]))
            if len(e["ways"]) == 1 and e["oneway"] and str(osmnx_oneway(cur["tags"])) not in e["oneway"]:
                ev["changes"].append(f"w{w} oneway was {'/'.join(e['oneway'])} in graph, now "
                                     f"oneway={cur['tags'].get('oneway', '-')}")
            if len(e["ways"]) == 1 and e["highway"] and cur["tags"].get("highway") not in e["highway"]:
                ev["changes"].append(f"w{w} highway was {'/'.join(e['highway'])}, now {cur['tags'].get('highway')}")
            if not passes_drive_filter(cur["tags"]):
                ev["changes"].append(f"w{w} now fails the drive filter ({', '.join(drive_filter_failures(cur['tags']))})")
            if e["v"] in group_set and e["v"] not in cur["nodes"] and len(e["ways"]) == 1:
                ev["changes"].append(f"w{w} no longer uses end node n{e['v']}")
    if island:  # nothing leads in: judge the case's own ways
        ev["incoming"] = [way_text(w, store.ways[w]["tags"]) for w in sorted(graph_ways) if w in store.ways]
        legal = [car_legal(store.ways[w]["tags"]) for w in graph_ways if w in store.ways]
    ev["incoming_car_legal"] = any(legal) if legal else True
    # every legal move out of the end set
    seen = set()
    for n in sorted(end_set):
        for wid, step, nxt, i in moves(n, store):
            if nxt in end_set or (wid, nxt) in seen or "highway" not in store.ways[wid]["tags"]:
                continue
            seen.add((wid, nxt))
            way = store.ways[wid]
            tags = way["tags"]
            edited = way["timestamp"] > when
            old = version_at(histories.get(wid), when) if edited else way
            if edited:
                ev["edited"].append(f"w{wid} edited {way['timestamp'][:10]}")
            if passes_drive_filter(tags):
                node = store.nodes.get(nxt, {})
                outside = "lat" in node and box_edge_gap_m([node["lon"]], [node["lat"]], lon0, lat0, half)[0] < 0
                if outside:
                    ev["box_cut"].append(f"{way_text(wid, tags)} -> n{nxt} outside download box")
                elif edited and (old is None or not passes_drive_filter(old["tags"])
                                                  or n not in old["nodes"]
                                                  or directions(old["tags"]) != directions(tags)):
                    what = "created" if old is None else "changed"
                    ev["changes"].append(f"{way_text(wid, tags)} {what} {way['timestamp'][:10]}, now leaves the trap")
                else:
                    kind, detail, last = trace(n, wid, step) if trace else ("unknown", "not traced", None)
                    if last in case["member_ids"]:
                        continue  # the road loops back into the trap: not an exit
                    if kind == "outside":
                        ev["box_cut"].append(f"{way_text(wid, tags)} has no junction for {detail} "
                                             f"until the box edge (edge dropped by the box cut)")
                    else:
                        known = "graph way" if wid in graph_ways else "way not in graph"
                        ev["drive_exits"].append(f"{way_text(wid, tags)} -> n{nxt} ({known}; "
                                                 f"reaches {kind} {detail})")
                continue
            cat = way_category(tags)
            barrier = barrier_ahead(wid, i, step, store)
            if barrier and cat == "public_drivable":
                cat = "private"
            reason = drive_filter_failures(tags)[0]
            if edited and old is not None and passes_drive_filter(old["tags"]):
                ev["changes"].append(f"{way_text(wid, tags)} was in the drive filter at download "
                                     f"(highway={old['tags'].get('highway')}), retagged {way['timestamp'][:10]}")
            ev["continuations"].append({"way": wid, "category": cat, "excluded_by": reason,
                                        "text": way_text(wid, tags), "barrier": barrier})
    ok, used = reconnects(end_set, store, city["main"])
    ev["reconnects"], ev["reconnect_ways"] = ok, used
    return ev


def suggest(ev: dict) -> tuple[str, str]:
    """Suggested tag and a one-line reason for one end (see module docstring)."""
    cont = ev.get("continuations", [])
    cats = Counter(c["category"] for c in cont)

    def listing(cat: str) -> str:
        return "; ".join(dict.fromkeys(c["text"] + (f" [{c['barrier']}]" if c.get("barrier") else "")
                                       for c in cont if c["category"] == cat))

    if ev.get("near_box_edge"):
        return "boundary artifact", f"end is {ev.get('gap_m', 0):.0f} m from the download box edge"
    if ev.get("box_cut"):
        return "boundary artifact", "road continues outside the download box: " + "; ".join(ev["box_cut"])
    if ev.get("deleted"):
        return "map error", "changed in OSM since download: end node deleted " + \
            " ".join(f"n{n}" for n in ev["deleted"])
    if ev.get("changes"):
        return "map error", "changed in OSM since download: " + "; ".join(ev["changes"])
    if ev.get("unchecked") and set(ev["unchecked"]) & set(ev.get("end_nodes", [])):
        return "unclear", "no OSM way data for end node(s) " + " ".join(f"n{n}" for n in ev["unchecked"])
    if not ev.get("incoming_car_legal", True):
        if ev.get("island"):
            return "filter artifact", "isolated non-road kept by the drive filter (no road leads in): " + \
                "; ".join(ev.get("incoming", []))
        return "filter artifact", "road into the trap is not open to cars but the drive filter keeps it: " + \
            "; ".join(ev.get("incoming", []))
    if ev.get("parking_entrances") and not ev.get("drive_exits"):
        return "filter artifact", "road ends at a parking-garage entrance (garage interior is not in the " \
            "drive network): " + "; ".join(ev["parking_entrances"])
    if ev.get("end_barriers"):
        return "real", "barrier on the end node: " + "; ".join(ev["end_barriers"])
    if ev.get("drive_exits"):
        return "download gap", "OSM had a drivable exit at download time that the graph lacks: " +             "; ".join(ev["drive_exits"])
    if cats["public_drivable"]:
        how = "reconnects to the main network" if ev.get("reconnects") else \
            "no reconnection found within ~60 m"
        return "filter artifact", f"continues into public way(s) the drive filter drops ({how}): " + \
            listing("public_drivable")
    if cats["private"] or cats["closed"]:
        parts = [p for p in (listing("private"), listing("closed")) if p]
        kind = "closed road" if cats["closed"] and not cats["private"] else "private/no access"
        return "real", f"only continuation is {kind}: " + "; ".join(parts)
    if cats["non_car"]:
        return "map error", "one-way road ends at a non-car way (wrong oneway or missing link?): " + listing("non_car")
    if ev.get("island"):
        return "map error", "isolated road fragment: no other road connects to it: " + "; ".join(ev.get("incoming", []))
    return "map error", "road just stops: no way continues from the end node(s)"


def combine(results: list[tuple[str, str]]) -> tuple[str, str]:
    """One tag per case: the common tag of its ends, else unclear."""
    tags = [t for t, _ in results]
    if len(set(tags)) == 1:
        reasons = list(dict.fromkeys(r for _, r in results))
        return tags[0], (" | ".join(reasons) if len(reasons) <= 2 else f"{reasons[0]} | (+{len(reasons) - 1} similar ends)")
    return "unclear", "ends disagree: " + " | ".join(f"{t}: {r}" for t, r in results)


def highway_class(values: list[str]) -> str:
    """Highest road class among values, links folded in (e.g. 'motorway')."""
    base = {v.replace("_link", "") for v in values}
    for hw in HIGHWAY_RANK:
        if hw in base:
            return hw
    return sorted(base)[0] if base else "?"


def case_row(city: dict, case: dict, store: Store, histories: Histories, trace=None) -> dict:
    evs = [end_evidence(city, case, g, store, histories, trace) for g in case["end_groups"]]
    tag, reason = combine([suggest(ev) for ev in evs])
    incoming_hw = sorted({hw for e in case["edges"] if e["v"] in case["member_ids"] for hw in e["highway"]})
    changes = [c for ev in evs for c in ev["changes"]] + \
        [f"end node n{n} deleted" for ev in evs for n in ev["deleted"]]
    row = city["row"]

    def joined(key: str) -> str:
        return " ; ".join(dict.fromkeys(x for ev in evs for x in ev[key]))

    return {"city": row["city"], "state": row["state"], "stem": city["stem"], "case_id": case["case_id"],
            "node_ids": case["node_ids"], "end_type": case["end_type"],
            "n_hard_trap_nodes": case["n_hard_trap_nodes"], "near_box_edge": case["near_box_edge"],
            "incoming_highway": "; ".join(incoming_hw), "highway_class": highway_class(incoming_hw),
            "suggested_tag": tag, "suggested_reason": reason,
            "end_node_ids": " | ".join(" ".join(map(str, ev["end_nodes"])) for ev in evs),
            "incoming_ways": joined("incoming"),
            "continuation_ways": " ; ".join(dict.fromkeys(f"{c['text']} [{c['category']}]" + (
                f" [{c['barrier']}]" if c["barrier"] else "") for ev in evs for c in ev["continuations"])),
            "drivable_exits_now": joined("drive_exits") or joined("box_cut"),
            "reconnects_via_public_way": " | ".join("yes " + " ".join(f"w{w}" for w in ev["reconnect_ways"])
                                                    if ev["reconnects"] else "no" for ev in evs),
            "barrier_tags": joined("end_barriers"),
            "parking_entrance": joined("parking_entrances"),
            "island_no_road_leads_in": any(ev["island"] for ev in evs),
            "osm_changed_since_download": bool(changes),
            "osm_change_detail": " ; ".join(dict.fromkeys(changes)),
            "osm_edits_after_download": joined("edited"),
            "unchecked_nodes": " ".join(str(n) for ev in evs for n in ev["unchecked"]),
            "osm_url": f"https://www.openstreetmap.org/?mlat={case['lat']}&mlon={case['lon']}"
                       f"#map=19/{case['lat']}/{case['lon']}"}


# ---------------------------------------------------------------- driver

def summarise(table: pd.DataFrame) -> None:
    t = table.assign(n=table["n_hard_trap_nodes"].astype(int))
    print(f"\n{len(t)} cases, {t['n'].sum()} hard-trap nodes")
    both = t.groupby("suggested_tag").agg(cases=("case_id", "size"), hard_trap_nodes=("n", "sum"))
    print("\nsuggested tag (cases and hard-trap nodes):\n" + both.to_string())
    for col in ("end_type", "highway_class"):
        print(f"\nby {col}:\n" + pd.crosstab(t[col], t["suggested_tag"], margins=True).to_string())
    print("\nchanged in OSM since download:", int(t["osm_changed_since_download"].sum()), "cases")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offline", action="store_true", help="use the cache only, no network calls")
    p.add_argument("--city", help="only this city (for checking)")
    p.add_argument("--case", type=int, help="with --city: print the evidence of one case")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    api = OsmApi(offline=a.offline)
    histories = Histories(api)
    cities = load_cities()
    if a.city:
        cities = cities[cities["city"].str.lower() == a.city.lower()]
    rows = []
    for _, row in cities.iterrows():
        city = load_city(row)
        if city is None:
            continue
        store = Store()
        fetch_city(city, api, store)
        for case in city["cases"]:
            if a.case and case["case_id"] != a.case:
                continue
            trace = (lambda n, w, st, city=city, store=store: trace_exit(city, api, store, n, w, st))
            rows.append(case_row(city, case, store, histories, trace))
            if a.verbose:
                for k, v in rows[-1].items():
                    print(f"  {k}: {v}")
        print(f"{row['city']}, {row['state']}: {len(city['cases'])} cases ({api.requests} API requests so far)")
    table = pd.DataFrame(rows)
    if not a.city:
        sheet = pd.read_csv(WORKSHEET, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        keys = set(zip(sheet["stem"], sheet["node_ids"]))
        if set(zip(table["stem"], table["node_ids"])) != keys:
            print("warning: cases differ from the worksheet; re-run src/trap_cases.py")
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(EVIDENCE, index=False, encoding="utf-8-sig")
        print(f"wrote {EVIDENCE}")
    summarise(table)
    print(f"\nAPI requests this run: {api.requests} (everything else came from {CACHE})")


if __name__ == "__main__":
    main()
