"""
Represents the simulated city as a set of "zones" connected by drainage
channels. This is the shared foundation that every agent reads from and
writes to.
"""

import copy

# Each zone is one area of the city.

ZONES = {
    "A": {
        "name": "Downtown Main Road",
        "criticality": "main_road",      # main_road | residential | open_area
        "capacity": 100,                  # max water the zone can hold before it floods
        "water_level": 0,                 # current water level (starts empty)
        "drains_to": ["F"],                # zone IDs this zone can send water to
    },
    "B": {
        "name": "Hospital Access Road",
        "criticality": "main_road",       # treat as highest priority even though it's a road
        "capacity": 70,
        "water_level": 0,
        "drains_to": ["F"],
    },
    "C": {
        "name": "Residential North",
        "criticality": "residential",
        "capacity": 90,
        "water_level": 0,
        "drains_to": ["A"],
    },
    "D": {
        "name": "Residential South",
        "criticality": "residential",
        "capacity": 90,
        "water_level": 0,
        "drains_to": ["B"],
    },
    "E": {
        "name": "Industrial Park",
        "criticality": "open_area",
        "capacity": 120,
        "water_level": 0,
        "drains_to": ["G"],
    },
    "F": {
        "name": "Central Storage Basin",
        "criticality": "open_area",
        "capacity": 400,                  # storage zones have much bigger capacity
        "water_level": 0,
        "drains_to": [],                   # end of the line — nowhere left to drain
    },
    "G": {
        "name": "Secondary Storage Pond",
        "criticality": "open_area",
        "capacity": 250,
        "water_level": 0,
        "drains_to": [],
    },
    "H": {
        "name": "Market Street",
        "criticality": "main_road",
        "capacity": 80,
        "water_level": 0,
        "drains_to": ["F"],
    },
    "I": {
        "name": "School District",
        "criticality": "residential",
        "capacity": 85,
        "water_level": 0,
        "drains_to": ["H"],
    },
    "J": {
        "name": "Coastal Park",
        "criticality": "open_area",
        "capacity": 100,
        "water_level": 0,
        "drains_to": ["G"],
    },
}

# A snapshot of the city's starting state, taken once at import time, so we
# can reset back to it between evaluation trials without restarting Python.
_INITIAL_ZONES = copy.deepcopy(ZONES)

# -----------------------------------------------------------------------
# Drainage GRAPH: every physically possible connection between zones, not
# just the single "currently selected" pipe in drains_to. drains_to is the
# route that's actually in use right now; GRAPH is everything the Route /
# Drainage agent is allowed to search over when a connection closes and it
# needs to find an alternative. Without this, there would be nothing for
# A* to plan a *different* path through.
# -----------------------------------------------------------------------
EDGE_LIST = [
    ("A", "F"), ("A", "C"), ("A", "H"),
    ("B", "F"), ("B", "D"), ("B", "A"),
    ("E", "G"), ("E", "J"),
    ("H", "F"), ("H", "I"),
    ("J", "G"),
]

GRAPH = {}
for _u, _v in EDGE_LIST:
    GRAPH.setdefault(_u, []).append(_v)
    GRAPH.setdefault(_v, []).append(_u)

# Connections currently closed (e.g. a flooded/blocked road). Stored as
# frozenset({u, v}) so direction doesn't matter.
CLOSED_EDGES = set()

# Zones that overflowed with nowhere to go during the current run.
FLOODED_ZONES = set()


def get_zone(zone_id):
    """Look up a single zone by its ID."""
    return ZONES[zone_id]


def all_zones():
    """Return every zone ID in the city."""
    return list(ZONES.keys())


def add_water(zone_id, amount):
    """Add rainfall/runoff to a zone. Returns the zone's new water level."""
    ZONES[zone_id]["water_level"] += amount
    return ZONES[zone_id]["water_level"]


def is_near_capacity(zone_id, threshold=0.8):
    """True if a zone has crossed `threshold` (default 80%) of its capacity."""
    zone = ZONES[zone_id]
    return zone["water_level"] >= zone["capacity"] * threshold

def fill_ratio(zone_id):
    """How full a zone is, as a fraction (0.0 = empty, 1.0 = at capacity)."""
    zone = ZONES[zone_id]
    return zone["water_level"] / zone["capacity"]


def is_storage_zone(zone_id):
    """Storage/collection zones are the ones with nowhere further to drain."""
    return len(ZONES[zone_id]["drains_to"]) == 0

def storage_zone_ids():
    """All zone IDs that act as final storage/collection points."""
    return [zid for zid in ZONES if is_storage_zone(zid)]

def redirect(zone_id, new_target_id):
    """
    Change which zone `zone_id` drains into. This is how an agent
    performs a 'reroute water elsewhere' decision.
    """
    ZONES[zone_id]["drains_to"] = [new_target_id]


# -----------------------------------------------------------------------
# Connection open/close — this is how a storm "blocks a road" in the sim.
# -----------------------------------------------------------------------

def close_connection(u, v):
    CLOSED_EDGES.add(frozenset((u, v)))


def open_connection(u, v):
    CLOSED_EDGES.discard(frozenset((u, v)))


def reset_connections():
    CLOSED_EDGES.clear()


def edge_open(u, v):
    if u is None or v is None:
        return False
    return frozenset((u, v)) not in CLOSED_EDGES


def neighbors(zone_id):
    """Zones reachable from `zone_id` over connections that are currently open."""
    return [n for n in GRAPH.get(zone_id, []) if edge_open(zone_id, n)]


def reset_zones():
    """Restore every zone to its starting water level / drains_to, and clear
    flood/closure tracking. Call this between evaluation trials so each run
    starts from the same clean city instead of carrying over the last one's
    flooding."""
    ZONES.clear()
    ZONES.update(copy.deepcopy(_INITIAL_ZONES))
    CLOSED_EDGES.clear()
    FLOODED_ZONES.clear()


def propagate_overflow(max_passes=10):
    """
    Moves any water above a zone's capacity along its drainage edge(s)
    into whatever it currently drains to. Call this once per tick,
    after rainfall is added, so water actually flows through the city
    instead of just piling up in place.

    Runs multiple passes so overflow correctly cascades through
    multi-step chains (e.g. a residential zone overflowing into a
    road zone that is itself now overflowing) within the same tick.

    If a zone's current route is blocked (the connection to its
    drains_to target is closed) the overflow has nowhere to go this
    tick — that zone is flooding, and we track it as such instead of
    silently discarding or clipping the water.
    """
    for _ in range(max_passes):
        any_progress = False
        for zone_id, zone in ZONES.items():
            if zone["water_level"] > zone["capacity"]:
                overflow = zone["water_level"] - zone["capacity"]
                target_id = zone["drains_to"][0] if zone["drains_to"] else None
                if target_id and edge_open(zone_id, target_id):
                    zone["water_level"] = zone["capacity"]
                    add_water(target_id, overflow)
                    any_progress = True
                else:
                    # Nowhere to go right now (no route, or the edge is
                    # closed) -- this is exactly what the Emergency
                    # Response agent should react to.
                    FLOODED_ZONES.add(zone_id)
        if not any_progress:
            break


def print_city_state():
    """Quick way to see every zone's current status — useful for demos."""
    print(f"{'Zone':<6}{'Name':<24}{'Level/Capacity':<18}{'Status'}")
    for zid, z in ZONES.items():
        status = "⚠ NEAR CAPACITY" if is_near_capacity(zid) else "ok"
        if zid in FLOODED_ZONES:
            status = "🌊 FLOODED"
        level_str = f"{z['water_level']:.1f}/{z['capacity']}"
        print(f"{zid:<6}{z['name']:<24}{level_str:<18}{status}")


if __name__ == "__main__":
    print_city_state()
