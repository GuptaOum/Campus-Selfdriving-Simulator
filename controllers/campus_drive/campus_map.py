"""Road graph, destinations and parking slots of the AITD campus world (same coordinates as build_campus.py).

Everything is written in sketch pixels (u right, v down) and converted to world metres by W().
"""
import math

S, U0, V0 = 0.25, 190, 1205


def W(u, v):
    return ((u - U0) * S, (V0 - v) * S)


ROAD_HALF = 3.0          # every campus road is 6 m wide
LANE_OFFSET = 1.5        # keep left: drive 1.5 m left of the centre line (middle of the left lane)

# graph nodes on road centre lines (px)
NODES_PX = {
    "OUT": (185, 1440),  # outside the Main Gate
    "MG": (185, 1205),   # Main Gate
    "G2": (185, 521),    # Gate 2
    "J1": (185, 505),    # main road meets the bottom ring
    "J0": (165, 505),    # bottom ring meets the left ring (square step)
    "LT": (165, 60),     # left ring meets the top ring
    "TE": (750, 60),     # top ring end
    "BE": (848, 505),    # bottom ring meets the faculty road
    "FT": (848, 156),    # faculty road end (girls hostel)
}
EDGES = [("OUT", "MG"), ("MG", "G2"), ("G2", "J1"), ("J1", "J0"), ("J0", "LT"), ("LT", "TE"),
         ("J1", "BE"), ("BE", "FT")]

# gates: the left (west) leaf is closed, so through a gate the bot keeps to the open east half
GATES = [  # (y of the gate line in metres, x to drive at, half length of the zone)
    (W(185, 1205)[1], 0.27, 12.0),
    (W(185, 521)[1], 0.27, 12.0),
]

# where the bot stops for each destination: a point next to the entrance (px). Road destinations snap to the
# nearest road; "open" ones are in the grey open area and are reached by a short spur from the bottom ring.
DESTINATIONS = {
    "canteen":        {"px": (165, 746), "kind": "road", "label": "Canteen"},
    "h_block":        {"px": (178, 314), "kind": "road", "label": "H-Block"},
    "chemical_block": {"px": (178, 212), "kind": "road", "label": "Chemical Block"},
    "faculty_houses": {"px": (848, 330), "kind": "road", "label": "Faculty houses"},
    "girls_hostel":   {"px": (848, 160), "kind": "road", "label": "Girls Hostel"},
    "main_portico":   {"px": (457, 476), "kind": "open", "label": "Main entrance (AITD portico)"},
}
# parking slots in the grey open area, left and right of the parking lot. heading = way the nose points when parked
SLOTS = {
    "L1": {"px": (486, 446), "label": "Slot L1 (left of the parking lot)"},
    "R1": {"px": (700, 450), "label": "Slot R1 (right of the parking lot)"},
    "R2": {"px": (740, 450), "label": "Slot R2 (right of the parking lot)"},
}
SPUR_ROAD = ("J1", "BE")   # open-area spots are entered from the bottom ring
