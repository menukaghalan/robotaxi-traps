from trap_evidence import (Store, blocking_barrier, combine, directions, drive_filter_failures, end_evidence,
                           parse_history, parse_osm, passes_drive_filter, suggest, version_at, way_category)

LON0, LAT0 = -71.0589, 42.3601

TINY = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" visible="true" version="2" timestamp="2024-01-01T00:00:00Z" lat="42.3600" lon="-71.0600"/>
  <node id="2" visible="true" version="1" timestamp="2024-01-01T00:00:00Z" lat="42.3601" lon="-71.0590"/>
  <node id="3" visible="true" version="1" timestamp="2024-01-01T00:00:00Z" lat="42.3602" lon="-71.0580"/>
  <node id="4" visible="true" version="3" timestamp="2024-01-01T00:00:00Z" lat="42.3603" lon="-71.0570">
    <tag k="barrier" v="gate"/>
  </node>
  <node id="9" visible="false" version="4" timestamp="2026-11-20T00:00:00Z"/>
  <way id="10" visible="true" version="5" timestamp="2024-01-01T00:00:00Z">
    <nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="residential"/><tag k="oneway" v="yes"/><tag k="name" v="Main Street"/>
  </way>
  <way id="11" visible="true" version="1" timestamp="2024-01-01T00:00:00Z">
    <nd ref="2"/><nd ref="3"/>
    <tag k="highway" v="service"/><tag k="service" v="parking_aisle"/>
  </way>
</osm>"""


def test_drive_filter_matches_osmnx_clauses():
    assert passes_drive_filter({"highway": "residential"})
    assert passes_drive_filter({"highway": "motorway", "oneway": "yes"})
    assert passes_drive_filter({"highway": "busway"})  # not in the OSMnx exclusion list
    assert passes_drive_filter({"highway": "tertiary", "access": "no"})  # only "private" is dropped
    assert drive_filter_failures({"highway": "service", "service": "parking_aisle"})[0] == "highway=service"
    assert drive_filter_failures({"highway": "residential", "access": "private"}) == ["access=private"]
    assert drive_filter_failures({"highway": "pedestrian", "area": "yes"})[0] == "area=yes"
    assert drive_filter_failures({"highway": "unclassified", "motor_vehicle": "no"}) == ["motor_vehicle=no"]
    assert drive_filter_failures({"highway": "construction"}) == ["highway=construction"]
    assert drive_filter_failures({"building": "yes"}) == ["no highway tag"]
    # unanchored regex: "private;customers" still matches "private"
    assert not passes_drive_filter({"highway": "residential", "access": "private;customers"})


def test_way_categories():
    assert way_category({"highway": "service", "service": "parking_aisle"}) == "public_drivable"
    assert way_category({"highway": "service", "service": "driveway", "access": "private"}) == "private"
    assert way_category({"highway": "service", "service": "emergency_access"}) == "private"
    assert way_category({"highway": "construction", "construction": "motorway_link"}) == "closed"
    assert way_category({"highway": "footway"}) == "non_car"
    assert way_category({"highway": "pedestrian", "motor_vehicle": "destination"}) == "public_drivable"
    assert way_category({"highway": "busway"}) == "non_car"
    assert way_category({"highway": "residential", "motor_vehicle": "private;delivery"}) == "private"


def test_oneway_directions_and_barriers():
    assert directions({"highway": "residential", "oneway": "yes"}) == (True, False)
    assert directions({"highway": "residential", "oneway": "-1"}) == (False, True)
    assert directions({"highway": "motorway_link"}) == (True, False)  # implied oneway
    assert directions({"highway": "motorway", "oneway": "no"}) == (True, True)
    assert directions({"highway": "tertiary", "junction": "roundabout"}) == (True, False)
    assert blocking_barrier({"barrier": "gate", "access": "private"}) == "barrier=gate access=private"
    assert blocking_barrier({"barrier": "bollard"}) == "barrier=bollard"
    assert blocking_barrier({"barrier": "gate", "access": "yes"}) is None
    assert blocking_barrier({"barrier": "toll_booth"}) is None


def test_parse_osm_and_history():
    data = parse_osm(TINY)
    assert set(data["nodes"]) == {1, 2, 3, 4, 9}
    assert data["nodes"][4]["tags"] == {"barrier": "gate"}
    assert not data["nodes"][9]["visible"] and "lat" not in data["nodes"][9]
    assert data["ways"][10]["nodes"] == [1, 2]
    assert data["ways"][11]["tags"]["service"] == "parking_aisle"
    assert parse_osm(b"") == {"nodes": {}, "ways": {}}
    hist = parse_history(b"""<osm>
      <way id="5" version="2" timestamp="2026-12-01T00:00:00Z" visible="true"><nd ref="1"/>
        <tag k="highway" v="service"/></way>
      <way id="5" version="1" timestamp="2020-01-01T00:00:00Z" visible="true"><nd ref="1"/><nd ref="2"/>
        <tag k="highway" v="residential"/></way></osm>""")
    assert [v["version"] for v in hist] == [1, 2]
    assert version_at(hist, "2026-11-06T21:08:04Z")["tags"]["highway"] == "residential"
    assert version_at(hist, "2019-01-01T00:00:00Z") is None


def ev(**kw):
    base = {"end_nodes": [1], "gap_m": 2000.0, "near_box_edge": False, "box_cut": [], "deleted": [],
            "changes": [], "unchecked": [], "incoming_car_legal": True, "incoming": [], "end_barriers": [],
            "drive_exits": [], "continuations": [], "reconnects": False}
    base.update(kw)
    return base


def cont(category, text="w5 x"):
    return {"way": 5, "category": category, "excluded_by": "", "text": text, "barrier": None}


def test_suggestion_rules():
    assert suggest(ev(near_box_edge=True, gap_m=120))[0] == "boundary artifact"
    assert suggest(ev(box_cut=["w1 motorway -> n2 outside download box"]))[0] == "boundary artifact"
    tag, why = suggest(ev(changes=["w7 oneway was True in graph, now oneway=-"]))
    assert tag == "map error" and "changed in OSM since download" in why
    assert suggest(ev(deleted=[1]))[0] == "map error"
    assert suggest(ev(end_barriers=["n1 barrier=gate"]))[0] == "real"
    assert suggest(ev(drive_exits=["w8 residential -> n3"]))[0] == "download gap"
    assert suggest(ev(continuations=[cont("public_drivable"), cont("private")]))[0] == "filter artifact"
    assert suggest(ev(continuations=[cont("private")]))[0] == "real"
    assert suggest(ev(continuations=[cont("closed")]))[0] == "real"
    assert suggest(ev(continuations=[cont("non_car")]))[0] == "map error"
    tag, why = suggest(ev())
    assert tag == "map error" and "just stops" in why
    assert suggest(ev(incoming_car_legal=False, incoming=["w3 busway"]))[0] == "filter artifact"
    assert suggest(ev(unchecked=[1]))[0] == "unclear"


def test_combine_ends():
    assert combine([("real", "a"), ("real", "b")]) == ("real", "a | b")
    assert combine([("real", "a"), ("map error", "b")])[0] == "unclear"


def test_end_evidence_finds_parking_aisle_continuation():
    # one-way Main Street 1 -> 2 stops at node 2; a parking aisle 2 - 3 carries on to node 3,
    # which is part of the main network
    store = Store()
    store.add(parse_osm(TINY))
    store.complete.update({1, 2})
    city = {"frame": (LON0, LAT0, 4000.0), "created": "2026-11-06 21:08:04",
            "coords": {1: (-71.06, 42.36), 2: (-71.059, 42.3601), 3: (-71.058, 42.3602)},
            "main": {1: False, 2: False, 3: True}}
    case = {"member_ids": {1, 2},
            "edges": [{"u": 1, "v": 2, "ways": [10], "highway": ["residential"], "oneway": ["True"], "name": []}]}
    out = end_evidence(city, case, [2], store, histories=None)
    assert [c["category"] for c in out["continuations"]] == ["public_drivable"]
    assert out["reconnects"] and out["reconnect_ways"] == [11]
    assert out["incoming"] == ['w10 residential oneway=yes "Main Street"'] and not out["changes"]
    assert suggest(out)[0] == "filter artifact"
