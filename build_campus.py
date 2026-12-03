"""Generate the simple eYantra-style campus world for Webots from the hand-drawn sketch.

Everything is in SKETCH PIXELS (u right, v down, from inputs/sketch.webp, 1073x1280)
and converted to metres by W().  Edit the DATA section and re-run:

    python build_campus.py

Outputs: worlds/campus.wbt, controllers/campus_bot/route.json, checkpoints.json,
         preview_topdown.png
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------- scale
S = 0.25            # metres per sketch pixel  (ASSUMED - no real distance given yet)
U0, V0 = 190, 1205  # sketch pixel that becomes the world origin (Main Gate)
RW = 24             # road width in sketch px  (24 px * 0.25 = 6 m, two 3 m lanes)
LANE = 6            # lane-centre offset from road centre, px (1.5 m)


def W(u, v):
    """sketch pixel -> world metres (ENU: x east, y north)."""
    return ((u - U0) * S, (V0 - v) * S)


# ----------------------------------------------------------------- DATA
# drivable roads = dashed lines in the sketch: (u1, v1, u2, v2)
ROADS = {
    "outside_approach (public road -> Main Gate)": (185, 1445, 185, 1205),   # 60 m outside the campus
    "main_road (Main Gate -> through Gate 2)": (185, 1205, 185, 505),
    "left_ring (inside campus -> hostels)": (165, 505, 165, 60),   # 20 px west: square step inside, after the gate
    "top_ring": (165, 60, 755, 60),
    "bottom_ring": (165, 505, 848, 505),
    "faculty_road (between faculty houses)": (848, 505, 848, 152),
    "east_west_road (outside wall)": (235, 537, 1000, 537),   # starts where the curved outer road ends (SBEND_END)
}
# open interlocked area (paved, drivable): strip along the bottom of the campus, between the
# arrows from the Lecture Complex bottom (u~470) and the Ground bottom (u~710), joined to the bottom ring road
INTERLOCK = (395, 420, 815, 493)

# name, u1, v1, u2, v2, height(m), rgb ; height <= 0.1 means a flat area (no collision)
B = (0.80, 0.72, 0.60)   # hostel beige
L = (0.78, 0.80, 0.84)   # lab / lecture blocks
CANTEEN = (138, 722, 162, 770)
TURN_R = 50                   # one right turn (no S-bend): radius of the outer road's centre line (px; 12.5 m)
JUNCTION_V = 537 + TURN_R     # it leaves the main road here, south of Gate 2, and ends lined up with the walled road
SBEND_END = (185 + TURN_R, 537)   # end of the turn = start of the straight walled road (px)
OUTER_SOUTH_WALL_V = 552      # south wall of the walled road, right at its edge
SECURITY_POST = (SBEND_END[0] + 12, 529)   # stands on the north lane at the start of the walled road    # guard booth where the walled road starts, north side (as in the video)
GATE2_FENCE = (201, SECURITY_POST[0] + 6, 521) # metal fence on a low wall from the Gate 2 post east to the booth (u1, u2, v)
ISLAND_POLE = (201, 528)      # light pole on the green island between the gate road and the outer road
ISLAND_BLOCK = (210, 526)     # small concrete block on the island
WALL_CURVE_PX = 0             # (unused) the boundary wall stays straight


def outer_curve_px():
    """centre line of the outer road from the main road to the walled road: a right turn, then a gentle S."""
    pts = []
    cx, cy = 185 + TURN_R, JUNCTION_V
    for k in range(13):                                   # right turn: heading north -> heading east
        a = math.pi + (math.pi / 2) * k / 12
        pts.append((cx + TURN_R * math.cos(a), cy + TURN_R * math.sin(a)))
    p0, p3 = (cx, cy - TURN_R), SBEND_END
    if math.dist(p0, p3) < 1:                             # the turn already ends on the walled road
        return pts
    mid = (p0[0] + p3[0]) / 2
    p1, p2 = (mid, p0[1]), (mid, p3[1])
    for k in range(1, 17):                                # S-bend into the straight walled road
        t = k / 16
        pts.append(tuple((1 - t) ** 3 * p0[i] + 3 * (1 - t) ** 2 * t * p1[i] + 3 * (1 - t) * t * t * p2[i]
                         + t ** 3 * p3[i] for i in range(2)))
    return pts


def offset_px(pts, d):
    """offset a polyline by d px to its left (north when heading east)."""
    out = []
    for i, (u, v) in enumerate(pts):
        a, b = pts[max(0, i - 1)], pts[min(len(pts) - 1, i + 1)]
        du, dv = b[0] - a[0], b[1] - a[1]
        n = math.hypot(du, dv)
        out.append((u + dv / n * d, v - du / n * d))
    return out


def _seg_dist(p, a, b):
    ax_, ay_ = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * ax_ + (p[1] - a[1]) * ay_) / (ax_ * ax_ + ay_ * ay_)))
    return math.hypot(p[0] - a[0] - t * ax_, p[1] - a[1] - t * ay_)


OUTER_CURVE = outer_curve_px()
CURVE_N = offset_px(OUTER_CURVE, RW / 2)      # north (island side) edge
CURVE_S = offset_px(OUTER_CURVE, -RW / 2)     # south (inside of the turn) edge


def curve_dist(u, v):
    return min(_seg_dist((u, v), a, b) for a, b in zip(OUTER_CURVE[:-1], OUTER_CURVE[1:]))


def in_turn(u, v, margin=2):
    """True if (u, v) is on (or within `margin` px of) the curved outer road."""
    return curve_dist(u, v) < RW / 2 + margin


def _north_edge_v(u):
    pts = [p for p in CURVE_N if p[0] >= 190]
    for a, b in zip(pts[:-1], pts[1:]):
        if a[0] <= u <= b[0]:
            return a[1] + (b[1] - a[1]) * (u - a[0]) / (b[0] - a[0])
    return None


def on_island(u, v):
    """True if (u, v) is on the green island between the road to Gate 2 and the outer road."""
    if not (197 <= u <= SBEND_END[0]) or v < 523:
        return False
    nv = _north_edge_v(u)
    return nv is not None and v < nv + 3


def beyond_turn_wall(u, v):
    return False


def _diag_wall():
    """straight wall behind the inside of the turn: from the main road's east wall to the walled road's south wall,
    pushed out until it clears the road edge by 5 px everywhere."""
    b = (SBEND_END[0] + 8, OUTER_SOUTH_WALL_V)
    for va in range(590, 700):
        a = (225, va)
        if all(_seg_dist(p, a, b) > 5 for p in CURVE_S if p[0] >= 200):
            # and every edge point must be on the road side (north-west) of the wall
            if all((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0 for p in CURVE_S if 225 <= p[0] <= b[0]):
                return a, b
    return (225, 700), b


WALL_DIAG = _diag_wall()


BUILDINGS = [
    ("Hostel-1", 200, 90, 390, 160, 12, B),
    ("Hostel-2", 390, 90, 520, 160, 12, B),
    ("Hostel-3", 520, 90, 735, 160, 12, B),
    ("Chemical Block", 205, 165, 390, 260, 9, L),
    ("Electronic Block", 395, 165, 520, 300, 9, L),
    ("Lecture Hall", 522, 222, 600, 260, 6, L),
    ("H-Block", 205, 263, 390, 365, 9, L),
    # Lecture Complex with the entrance carved into its south face (as in the photos): the centre bay is set
    # back ENTRY_RECESS px and the portico stands in that notch, projecting a little past the two wings
    ("Lecture Complex (left)", 395, 303, 430, 420, 10, L),
    ("Lecture Complex (right)", 486, 303, 520, 420, 10, L),
    ("Lecture Complex", 430, 303, 486, 420 - 16, 10, L),   # 14 m recessed bay: windows show either side of the portico
    ("Lecture Complex (west wing)", 289, 367, 395, 420, 9.6, L),   # the right part of the generator row
    ("Department", 522, 303, 600, 420, 8, L),
    ("Stage", 635, 175, 705, 200, 1.0, (0.80, 0.78, 0.74)),   # open raised stage facing the Ground
    ("Canteen", CANTEEN[0], CANTEEN[1], CANTEEN[2], CANTEEN[3], 4.5, (0.94, 0.78, 0.47)),
    ("Generator", 205, 367, 289, 420, 4, (0.55, 0.55, 0.58)),
    ("Girls Hostel", 765, 82, 915, 142, 12, B),
    ("Girls Hostel 2", 765, 35, 915, 75, 12, B),
    # flat areas
    ("Basketball Court", 522, 170, 600, 220, 0.05, (0.86, 0.42, 0.16)),   # orange
    ("Badminton Court", 522, 263, 600, 300, 0.05, (0.16, 0.42, 0.78)),    # blue
    ("Ground", 620, 215, 715, 420, 0.05, (0.30, 0.55, 0.28)),
    ("Garden", 178, 422, 393, 492, 0.05, (0.30, 0.52, 0.27)),
    ("Parking", 522, 420, 600, 478, 0.05, (0.20, 0.22, 0.30)),            # dark slate
]
# faculty houses: a row on each side of the faculty road, 5 houses per row (sketch room lines)
_ROWS = [148, 195, 250, 305, 360, 415]
for _i, (_a, _b) in enumerate(zip(_ROWS[:-1], _ROWS[1:])):
    BUILDINGS.append((f"Faculty House W{_i + 1}", 768, _a + 4, 828, _b - 4, 7, (0.93, 0.86, 0.72)))
    BUILDINGS.append((f"Faculty House E{_i + 1}", 868, _a + 4, 918, _b - 4, 7, (0.93, 0.86, 0.72)))
# every building on campus has two floors (ground + first); single-storey sheds stay as they are
TWO_FLOOR_H = 7.0
SINGLE_STOREY = {"Generator", "Canteen", "Stage"}
BUILDINGS[:] = [(n, u1, v1, u2, v2,
                 h if h <= 0.1 or n in SINGLE_STOREY else (TWO_FLOOR_H - 0.2 if n == "Lecture Complex (west wing)" else TWO_FLOOR_H),
                 rgb) for (n, u1, v1, u2, v2, h, rgb) in BUILDINGS]

# facade style per building: hostel / academic / utility / small
STYLE = {"Canteen": "canteen", "Generator": "utility", "Staff": "small", "Faculty Room": "small",
         "Electronic Block": "academic_ec", "Lecture Complex": "academic_lc", "Lecture Complex (left)": "academic_lc", "Lecture Complex (right)": "academic_lc",
         "Lecture Complex (west wing)": "academic_lc", "Department": "academic_dep",
         "H-Block": "academic_new", "Girls Hostel": "hostel_white", "Girls Hostel 2": "hostel_white"}   # H-Block is newly built: keeps the modern grey-blue look
# entrances: "door" (default), "none", or "portico" (the college front gate)
ENTRANCE = {"Department": "none", "Lecture Complex (west wing)": "none", "Lecture Complex": "portico",
            "Lecture Complex (left)": "none", "Lecture Complex (right)": "none",
            "Generator": "door_west",
            # their south sides touch the next block, so the doors face the open west side (left ring road)
            "H-Block": "portico_west", "Chemical Block": "portico_west", "Canteen": "door_east"}
SIDE_PORTICO_DEPTH = 4.3   # H-Block / Chemical porticos reach out to the campus road (ramp ends at the road edge)
SIGNS = {"Canteen": "CANTEEN"}   # name boards above east doors
# road signs: (u, v, facing_deg, kind). facing = direction the sign face looks (towards approaching traffic)
ROAD_SIGNS = [
    (200, 1185, 270, "speed20"),     # just inside the Main Gate, for northbound traffic (east verge)
    (200, 1168, 270, "bump"),        # speed breaker ahead
    (200, 940, 270, "ped"),          # pedestrian crossing near the crossing walkers
    (200, 640, 270, "turnright"),    # outer road turns off ahead
    (200, 600, 270, "giveway"),      # approaching the Gate 2 junction
    (170, 812, 90, "speed20"),       # southbound traffic (west verge)
    (170, 570, 90, "noparking"),
    (150, 498, 270, "stop"),         # campus road meeting the bottom ring
    (160, 534, 270, "gate"),         # "GATE 2" information sign, beside the west pillar
    (420, 490, 180, "speed20"),      # bottom ring
    (760, 490, 180, "school"),       # students crossing near the open area
]
ENTRY_RECESS_M = 4.0         # depth of the recessed entrance bay (16 px) = length of the covered gallery
PORTICO_DEPTH = 5.5           # how far the entrance porch sticks out from the Lecture Complex (m)
COLLEGE_NAME = "DR. AMBEDKAR INSTITUTE OF TECHNOLOGY FOR DIVYANGJAN"
LOGO = os.path.join(HERE, "inputs", "aitd_logo.jpg")
WALL_T, WALL_H = 0.6, 1.8
MURAL = (289, 925, 521)      # wall art: from u1 to u2 along the bottom wall (v), on its campus side
MURAL_INFO = (1, 1)          # (panels, images), filled in by make_mural_texture()     # boundary wall thickness / height (m)
# campus boundary wall (u1, v1, u2, v2). Gate 2 is the gap at the bottom-left.
WALLS = [
    (130, 30, 930, 30),     # top
    (130, 30, 130, 521),    # left
    (SECURITY_POST[0] + 6, 521, 930, 521),   # campus wall continues straight behind the security post   # bottom: only a wall between the ring road and the outer road (booth fills 215-227)
    (930, 30, 930, 521),    # right (east)
    # extension down to the Main Gate: both sides of the main road, and the south side of the outer road
    (130, 521, 130, 1205),  # west of the main road
    (WALL_DIAG[0][0], WALL_DIAG[0][1], 225, 1205),   # east of the main road, from the corner chamfer down
    (WALL_DIAG[1][0], WALL_DIAG[1][1], 1000, OUTER_SOUTH_WALL_V),  # south side of the east-west road (its east end continues off campus)
    (130, 521, 169, 521),   # Gate 2 wall right up to the west pillar
    (130, 1205, 169, 1205), # Main Gate wall right up to the pillars
    (201, 1205, 225, 1205),
]
GATE_POSTS = [(171, 521), (199, 521), (171, 1205), (199, 1205)]   # pillars hug the road edges (173-197)   # Gate 2 and Main Gate

SHOW_CHECKPOINT_MARKERS = False   # checkpoints stay in checkpoints.json; no coloured poles in the world
BUMP_LEN, BUMP_H, BUMP_STRIPES = 4.0, 0.15, 8   # speed bump: length along the road (m), height above ground (m)
SPEED_BUMPS = [  # (u, v, along) along = 'h' bump runs east-west across a N-S road etc.
    (185, 1150, "ns"),   # only bump: just inside the Main Gate
]
GROUND_RGB = (0.47, 0.36, 0.26)   # rock brown
# narrow campus walking paths (u1, v1, u2, v2, width px): between the Ground and the faculty houses
CAMPUS_PATHS = [(750, 66, 750, 420, 14)]   # one thin pale-yellow path: top road -> between the hostels -> beside the Ground   # thin pale-yellow campus path beside the Ground (u1,v1,u2,v2,width px)
FOOTPATHS = [(150, 534, 150, 718, 8), (150, 774, 150, 1200, 8)]
# narrow asphalt lanes (u1, v1, u2, v2, width px): alley behind the girls hostel joining the faculty road to the footpath
LANES = [(750, 147, 848, 147, 9)]
BUSH_STEP = 10   # px between roadside bushes (2.5 m) - dense hedge rows
_PARK_GAP = (437, 461)   # parking-lot openings: middle of the west side (entrance side) and the east side opposite
BUSHES = [] + [(u, 40) for u in range(205, 750, BUSH_STEP)] +     [(u, 81) for u in range(215, 740, BUSH_STEP)] +     [(u, v, 1.15) for v in range(222, 420, 4) for u in (723, 729)] +     [(399, v) for v in range(424, 490, 6)] +     [(u, v) for u in (517, 605) for v in range(424, 480, 5) if not _PARK_GAP[0] <= v <= _PARK_GAP[1]] +     [(u, 484) for u in range(517, 606, 5)] + \
    [(u, v, 1.15) for v in range(222, 420, 4) for u in (609, 615)] + \
    []   # (garden planting is generated naturally in _garden())
TREES = []                    # filled by _greenery(): (u, v, scale)


def _greenery():
    """dense, natural-looking planting beside the main road (Gate 2 -> Main Gate) and the garden strip.
    Trees in two staggered rows plus scattered bushes of mixed size; a walking path stays clear."""
    import random
    rng = random.Random(7)
    trees, bushes = [], []
    clear_v = (888, 912)                               # pedestrian crossing at v = 900
    for v in range(612, 1196, 20):                     # west side: two staggered tree rows
        for u0 in (139, 163):
            vv = v + rng.randint(-5, 5) + (10 if u0 == 163 else 0)
            if clear_v[0] <= vv <= clear_v[1] or vv > 1196 or CANTEEN[1] - 8 <= vv <= CANTEEN[3] + 8:
                continue
            trees.append((u0 + rng.randint(-2, 2), vv, rng.uniform(0.8, 1.3)))
    for v in range(560, 1196, 22):                     # east side: one row
        vv = v + rng.randint(-5, 5)
        tu = 212 + rng.randint(-2, 2)
        if not clear_v[0] <= vv <= clear_v[1] and not in_turn(tu, vv, margin=8) and not beyond_turn_wall(tu, vv) \
                and not on_island(tu, vv):
            trees.append((tu, vv, rng.uniform(0.8, 1.25)))

    def free(u, v):
        if (u - ISLAND_POLE[0]) ** 2 + (v - ISLAND_POLE[1]) ** 2 < 36 or (u - ISLAND_BLOCK[0]) ** 2 + (v - ISLAND_BLOCK[1]) ** 2 < 25:
            return False
        if in_turn(u, v, margin=5) or beyond_turn_wall(u, v) or on_island(u, v):
            return False
        if CANTEEN[0] - 4 <= u <= CANTEEN[2] + 4 and CANTEEN[1] - 4 <= v <= CANTEEN[3] + 4:
            return False
        return all((u - tu) ** 2 + (v - tv) ** 2 > 16 for tu, tv, _ in trees) and not clear_v[0] <= v <= clear_v[1]

    for v in range(612, 1198, 7):                      # west bushes either side of the walking path (u = 150)
        for lo, hi in ((134, 146), (154, 169)):
            u = rng.uniform(lo, hi)
            if free(u, v):
                bushes.append((u, v, rng.uniform(0.6, 1.2)))
    for v in range(556, 1198, 8):                      # east bushes
        u = rng.uniform(200, 222)
        if free(u, v):
            bushes.append((u, v, rng.uniform(0.6, 1.2)))
    for v in range(428, 492, 8):                       # strip between the left ring road and the garden
        pass
    # thin strip between the campus's west wall and the left ring road: one row of small trees, bushes between
    for v in range(50, 505, 30):
        trees.append((141 + rng.randint(-1, 1), v + rng.randint(-4, 4), rng.uniform(0.7, 0.9)))
    strip_trees = [t for t in trees if t[0] < 152 and t[1] < 515]
    for v in range(40, 512, 7):
        u = rng.uniform(136, 148)
        if all((u - tu) ** 2 + (v - tv) ** 2 > 16 for tu, tv, _ in strip_trees):
            bushes.append((u, v, rng.uniform(0.6, 1.0)))
    return trees, bushes


_t, _b = _greenery()
BUSHES[:] = [b for b in BUSHES if (b[0] - SECURITY_POST[0]) ** 2 + (b[1] - SECURITY_POST[1]) ** 2 > 12 ** 2]
TREES += _t
BUSHES += _b
# grass on the bare strips (u1, v1, u2, v2): both sides of the main road, beside the garden
GRASS = [(131, 33, 152, 519), (131, 528, 172, 1203), (198, 552, 224, 1203), (178, 72, 199, 420)]


def _garden():
    """natural garden: a few shade trees, loose bush clusters, a soft hedge along the roads with gaps."""
    import random
    rng = random.Random(21)
    u1, v1, u2, v2 = 180, 424, 391, 490
    trees, bushes = [], []
    for (tu, tv) in ((205, 450), (250, 470), (292, 440), (335, 468), (372, 445), (228, 435)):
        trees.append((tu + rng.uniform(-4, 4), tv + rng.uniform(-4, 4), rng.uniform(0.9, 1.4)))
    for _ in range(9):                                  # loose clusters of 3-6 bushes
        cu, cv = rng.uniform(u1 + 10, u2 - 10), rng.uniform(v1 + 8, v2 - 8)
        for _ in range(rng.randint(3, 6)):
            bu, bv = cu + rng.uniform(-7, 7), cv + rng.uniform(-5, 5)
            if all((bu - t[0]) ** 2 + (bv - t[1]) ** 2 > 40 for t in trees):
                bushes.append((bu, bv, rng.uniform(0.5, 1.1)))
    # thick, continuous hedge boundary on the garden's open road sides (two staggered rows, big bushes)
    for u in range(183, 392, 4):                        # along the bottom ring road
        bushes.append((u, 489.5, rng.uniform(1.0, 1.25)))
        bushes.append((u + 2, 485, rng.uniform(0.95, 1.2)))
    for v in range(425, 488, 4):                        # along the left campus road
        bushes.append((181, v, rng.uniform(1.0, 1.25)))
        bushes.append((185.5, v + 2, rng.uniform(0.95, 1.2)))
    return trees, bushes


_gt, _gb = _garden()
TREES += _gt
BUSHES += _gb


def _clear_of_roads(u, v, r_px):
    """keep plants at least 0.5 m off every road edge (rectangles of the road boxes, rounded corners included)."""
    half = RW / 2 + 2 + r_px
    for (u1, v1, u2, v2) in ROADS.values():
        if min(u1, u2) - half <= u <= max(u1, u2) + half and min(v1, v2) - half <= v <= max(v1, v2) + half:
            return False
    return True


# rounded inside corners at the 90-degree road corners: (corner u, corner v, quadrant sign u, sign v, radius px)
ROAD_FILLETS = [(177, 72, 1, 1, 16),     # left ring -> top ring
                (177, 493, 1, -1, 12),   # left ring -> bottom ring (garden corner)
                (836, 493, -1, -1, 16)]  # bottom ring -> faculty road


def in_road_fillet(u, v, extra=0.0):
    for (cu, cv, su, sv, R) in ROAD_FILLETS:
        if su * (u - cu) >= -extra and sv * (v - cv) >= -extra and su * (u - cu) <= R + extra and sv * (v - cv) <= R + extra:
            if math.hypot(u - (cu + su * R), v - (cv + sv * R)) > R - extra:
                return True
    return False


BUSHES[:] = [b for b in BUSHES if not in_road_fillet(b[0], b[1], 4)]
TREES[:] = [t_ for t_ in TREES if not in_road_fillet(t_[0], t_[1], 4)]
BUSHES[:] = [b for b in BUSHES if _clear_of_roads(b[0], b[1], 0.7 * (b[2] if len(b) > 2 else 1.0) / S)]
TREES[:] = [t_ for t_ in TREES if _clear_of_roads(t_[0], t_[1], 0.4 / S)]

# checkpoints (names are PROPOSED - rename to match your campus)
CHECKPOINTS = [
    ("C1", "Main Gate", 185, 1190, (1.0, 0.2, 0.2)),
    ("C2", "Open Interlocked Area", 690, 456, (0.9, 0.5, 0.1)),
    ("C3", "Gate 2", 185, 545, (0.9, 0.8, 0.1)),
    ("C4", "Lecture Complex", 420, 505, (0.2, 0.7, 0.3)),
    ("C5", "Parking", 580, 505, (0.1, 0.7, 0.8)),
    ("C6", "Girls Hostel", 848, 168, (0.3, 0.4, 0.9)),
    ("C7", "Hostels (top road)", 450, 60, (0.6, 0.3, 0.8)),
    ("C8", "Faculty Houses", 848, 330, (0.9, 0.3, 0.6)),
]

# robot start + demo route (left-hand traffic, px). Corners are smoothed in the controller.
ROBOT_START = (179, 1430, 90)   # outside the Main Gate on the approach road, left lane, facing north   # u, v, heading degrees (90 = north)
ROUTE_PX = [
    (179, 1190), (179, 545), (191, 530), (191, 512), (179, 499), (842, 499), (842, 165), (854, 165),
    (854, 511), (191, 511), (191, 1190), (179, 1190),
]

# NPCs: pedestrians walk back and forth along a path; cyclist loops. (px)
PEDESTRIANS = [
    ("walker on main road footpath", [(150, 1100), (150, 790)], 1.3),
    ("walker crossing main road", [(140, 900), (216, 900)], 1.2),
    ("walker along the walled outer road", [(320, 546), (880, 546)], 1.2),
    ("walker roaming the open area", [(614, 449), (790, 449), (790, 425), (614, 425)], 1.1),
    ("walker roaming beside the parking", [(615, 455), (615, 435), (720, 435), (720, 455)], 1.0),
    ("walker on the Ground-side road", [(741, 160), (741, 410)], 1.3),
    ("walker roaming the bottom ring", [(398, 487), (790, 487), (790, 483), (398, 483)], 1.2),
    ("walker crossing bottom ring", [(740, 478), (740, 516)], 1.1),
    ("walker crossing top road", [(400, 47), (400, 76)], 1.0),
    ("walker crossing faculty road", [(836, 250), (861, 250)], 1.0),
    ("walker to the canteen", [(165, 640), (165, 790)], 1.2),
    ("walker near the Ground", [(612, 200), (612, 410)], 1.3),
    ("walker suddenly crossing at Gate 2", [(141, 512), (212, 512)], 1.5),   # steps out from behind the gate wall
]
# people standing still (chatting, waiting): u, v, facing deg
STANDING = [(457, 444, 270), (461, 445, 120), (560, 466, 200), (172, 742, 0), (174, 748, 300),
            (183, 310, 180), (520, 490, 90), (880, 470, 180), (300, 470, 45), (750, 455, 0)]
CYCLISTS = [
    ("cyclist", [(179, 1140), (179, 560), (191, 560), (191, 1140)], 4.0),        # main road, between the gates
    ("cyclist 2", [(200, 499), (830, 499), (830, 511), (200, 511)], 3.5),        # bottom ring, keeping left
    ("cyclist 3", [(842, 480), (842, 170), (854, 170), (854, 480)], 3.0),        # faculty road
    # waits on the left ring road; rides towards the bot when the bot heads south from the Chemical Block
    ("cyclist approaching on the left ring", [(171, 470), (171, 90), (159, 90), (159, 470)], 4.0,
     "--trigger=-6.25 200 30 south --avoid-bot"),   # head-on in the bot's lane, steers round it
    # comes out of the walled outer road, cuts across into the main road through Gate 2's open half (just as the bot
    # arrives), loops on the bottom ring and rides back out - always on the black road
    ("cyclist darting across at Gate 2", [(300, 543), (204, 543), (191, 531), (191, 512), (205, 499), (320, 499),
                                          (320, 511), (205, 511), (193, 517), (193, 540), (215, 531), (300, 531)], 3.5),
]
# barricade closing the northbound lane of the main road (test: the bot must change lane to get past)
ROAD_BLOCKS = [(169.0, 950, 13.0)]      # u centre, v, width px (13 px = 3.25 m: one lane)
CYCLIST = CYCLISTS[0]
# cars parked at the road edge, half on the verge (u, v, heading deg) - stationary obstacles for the bot
ROAD_CARS = [(179, 1010, 90), (191, 860, 270), (179, 690, 90), (420, 499, 0), (700, 511, 180),
             (842, 400, 90), (159, 390, 90), (450, 54, 0)]   # parked in the middle of a lane, both sides


# ----------------------------------------------------------------- helpers
def pbr(rgb):
    return (f"PBRAppearance {{ baseColor {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} "
            f"roughness 1 metalness 0 }}")


def box_shape(sx, sy, sz, rgb):
    return f"Shape {{ appearance {pbr(rgb)} geometry Box {{ size {sx:.3f} {sy:.3f} {sz:.3f} }} }}"


def pose_box(cx, cy, cz, sx, sy, sz, rgb, yaw=0.0):
    rot = f" rotation 0 0 1 {yaw:.4f}" if yaw else ""
    return (f"Pose {{ translation {cx:.3f} {cy:.3f} {cz:.3f}{rot} children [ "
            f"{box_shape(sx, sy, sz, rgb)} ] }}")


def solid_box(name, cx, cy, cz, sx, sy, sz, rgb, collide=True, yaw=0.0):
    rot = f" rotation 0 0 1 {yaw:.4f}" if yaw else ""
    bo = f" boundingObject Box {{ size {sx:.3f} {sy:.3f} {sz:.3f} }}" if collide else ""
    return (f'Solid {{ translation {cx:.3f} {cy:.3f} {cz:.3f}{rot} name "{name}" '
            f"children [ {box_shape(sx, sy, sz, rgb)} ]{bo} }}")


def rect_m(u1, v1, u2, v2):
    (x1, y1), (x2, y2) = W(u1, v1), W(u2, v2)
    return (x1 + x2) / 2, (y1 + y2) / 2, abs(x2 - x1), abs(y2 - y1)


def quat_to_axis_angle(q):
    w, x, y, z = q
    ang = 2 * math.acos(max(-1, min(1, w)))
    s = math.sqrt(max(1 - w * w, 1e-12))
    return (x / s, y / s, z / s, ang)


def fillet(pts, radius=7.0, n=8):
    """round every interior corner with a quadratic curve that starts/ends `radius` m from the corner."""
    out = [pts[0]]
    for a, v, b in zip(pts[:-2], pts[1:-1], pts[2:]):
        da, db = math.dist(a, v), math.dist(b, v)
        r = min(radius, da / 2, db / 2)
        p1 = (v[0] + (a[0] - v[0]) * r / da, v[1] + (a[1] - v[1]) * r / da)
        p2 = (v[0] + (b[0] - v[0]) * r / db, v[1] + (b[1] - v[1]) * r / db)
        for i in range(n + 1):
            t = i / n
            out.append(((1 - t) ** 2 * p1[0] + 2 * (1 - t) * t * v[0] + t * t * p2[0],
                        (1 - t) ** 2 * p1[1] + 2 * (1 - t) * t * v[1] + t * t * p2[1]))
    out.append(pts[-1])
    return out


def traj_str(path_px):
    return ", ".join(f"{W(*p)[0]:.2f} {W(*p)[1]:.2f}" for p in path_px)


# ----------------------------------------------------------------- detailed blocks
BAY = 5.5          # facade bay width (m): one window per bay per floor (wider = fewer windows)
FLOOR_H = 3.5      # target floor height (m)
FACADES = {        # wall colour, window colour, window box (fractions of the tile), band colour
    "hostel":   ((214, 190, 152), (58, 78, 108), (0.30, 0.30, 0.70, 0.78), (176, 150, 112)),
    "academic": ((212, 216, 224), (84, 124, 166), (0.10, 0.28, 0.90, 0.80), (150, 156, 168)),
    "small":    ((196, 168, 134), (70, 86, 110), (0.32, 0.34, 0.68, 0.76), (150, 124, 96)),
    "house":    ((238, 222, 188), (60, 90, 80), (0.28, 0.32, 0.72, 0.74), (190, 90, 70)),
    "canteen":  ((240, 200, 120), (70, 110, 140), (0.08, 0.30, 0.92, 0.82), (190, 80, 50)),
    "utility":  ((150, 152, 158), (90, 92, 98), (0.15, 0.40, 0.85, 0.75), (110, 112, 118)),
}
ROOF = {"house": (0.20, 0.45, 0.35), "hostel": (0.55, 0.36, 0.28), "academic": (0.62, 0.64, 0.68),
        "small": (0.50, 0.38, 0.30), "utility": (0.45, 0.46, 0.50),
        "canteen": (0.72, 0.22, 0.15)}


# slightly different wall tints for some academic blocks
for _k, _wall in {"academic_ec": (204, 224, 210),    # Electronic Block: pale green-grey
                  "academic_lc": (196, 212, 234),    # Lecture Complex: pale blue
                  "academic_dep": (232, 220, 196)}.items():   # Department: warm cream
    FACADES[_k] = (_wall,) + FACADES["academic"][1:]
    ROOF[_k] = tuple(round(0.75 * c / 255 + 0.06, 3) for c in _wall)   # roof tinted to match

# H-Block (new building) keeps the modern look; every other building is the original 1996 sandstone:
# pinkish-brown dressed stone blocks with deep-set dark windows (each block a slightly different shade)
FACADES["academic_new"] = FACADES["academic"]
FACADES["hostel_white"] = ((240, 240, 236), (58, 78, 108), FACADES["hostel"][2], (205, 205, 200))   # girls hostels: white
ROOF["hostel_white"] = (0.82, 0.82, 0.80)
ROOF["academic_new"] = ROOF["academic"]
STONE = {"hostel": (200, 146, 118), "academic": (192, 134, 108), "academic_ec": (198, 140, 114),
         "academic_lc": (190, 132, 106), "academic_dep": (202, 148, 122), "small": (188, 130, 104),
         "house": (204, 152, 126)}
for _k, _wall in STONE.items():
    FACADES[_k] = (_wall, (48, 42, 42), FACADES[_k][2], tuple(int(c * 0.82) for c in _wall))
    ROOF[_k] = (0.60, 0.47, 0.40)


def make_textures():
    """one facade tile per style: one bay wide, one floor high (window, sill, floor band)."""
    from PIL import Image, ImageDraw
    tdir = os.path.join(HERE, "worlds", "textures")
    os.makedirs(tdir, exist_ok=True)
    for style, (wall, win, (x0, y0, x1, y1), band) in FACADES.items():
        n = 128
        im = Image.new("RGB", (n, n), wall)
        d = ImageDraw.Draw(im)
        if style in STONE:                                             # dressed stone blocks + mortar
            import random
            rng = random.Random(hash(style) & 0xffff)
            mortar = tuple(min(255, c + 22) for c in wall)
            for row, yy in enumerate(range(0, n, 16)):
                off = 0 if row % 2 == 0 else 16
                for xx in range(-off, n, 32):
                    t = rng.uniform(0.9, 1.08)
                    d.rectangle([xx, yy, xx + 31, yy + 15], fill=tuple(min(255, int(c * t)) for c in wall))
                    d.rectangle([xx, yy, xx + 31, yy + 15], outline=mortar)
            d.rectangle([0, n - 10, n, n], fill=band)                   # floor slab band
            # deep-set window: dark shadow reveal, then dark glass, thin sill
            d.rectangle([x0 * n - 4, y0 * n - 4, x1 * n + 4, y1 * n + 4], fill=tuple(int(c * 0.55) for c in wall))
            d.rectangle([x0 * n, y0 * n, x1 * n, y1 * n], fill=win)
            mid = (x0 + x1) / 2 * n
            d.line([mid, y0 * n, mid, y1 * n], fill=(90, 80, 75), width=2)
            d.rectangle([x0 * n - 5, y1 * n + 4, x1 * n + 5, y1 * n + 8], fill=band)
            im.save(os.path.join(tdir, f"facade_{style}.png"))
            continue
        d.rectangle([0, n - 10, n, n], fill=band)                       # floor slab band
        if style == "utility":                                         # louvres, no glass
            for yy in range(int(y0 * n), int(y1 * n), 8):
                d.rectangle([x0 * n, yy, x1 * n, yy + 3], fill=win)
        else:
            d.rectangle([x0 * n - 3, y0 * n - 3, x1 * n + 3, y1 * n + 3], fill=(240, 240, 236))   # frame
            d.rectangle([x0 * n, y0 * n, x1 * n, y1 * n], fill=win)                               # glass
            mid = (x0 + x1) / 2 * n
            d.line([mid, y0 * n, mid, y1 * n], fill=(240, 240, 236), width=2)                      # mullion
            d.rectangle([x0 * n - 5, y1 * n + 3, x1 * n + 5, y1 * n + 7], fill=band)              # sill
            if style == "hostel":                                                                  # balcony rail
                d.line([x0 * n - 6, y1 * n - 14, x1 * n + 6, y1 * n - 14], fill=(90, 70, 55), width=2)
        im.save(os.path.join(tdir, f"facade_{style}.png"))


def quad(points, rgb=None, tex=None, tcs=None, both=True, repeat=False):
    """one flat polygon (list of xyz, CCW seen from the front); drawn on both sides when `both`."""
    idx = list(range(len(points)))
    faces = [idx] + ([idx[::-1]] if both else [])
    ci = " ".join(" ".join(map(str, f)) + " -1" for f in faces)
    app = (f'PBRAppearance {{ baseColorMap ImageTexture {{ url [ "{tex}" ] repeatS {'TRUE' if repeat else 'FALSE'} repeatT FALSE }} '
           f"roughness 1 metalness 0 }}" if tex else pbr(rgb))
    tc = ""
    if tex:
        tc = ("texCoord TextureCoordinate { point [ " + ", ".join(f"{a} {b}" for a, b in tcs) + " ] } "
              f"texCoordIndex [ {ci} ] ")
    return (f"Shape {{ appearance {app} geometry IndexedFaceSet {{ coord Coordinate {{ point [ "
            + ", ".join(f"{a:.3f} {b:.3f} {c:.3f}" for a, b, c in points) + f" ] }} {tc}coordIndex [ {ci} ] }} }}")


MURAL_PANEL_M = 4.0          # every 4 m of wall gets its own, different panel
MURAL_PER_TEXTURE = 8        # panels per texture image (8 x 256 px = 2048 px wide)
SLOGANS = ["EDUCATION FOR ALL", "DREAM BIG", "KNOWLEDGE IS POWER", "EQUAL OPPORTUNITY", "UNITY IN DIVERSITY",
           "SCIENCE & SOCIETY", "INNOVATE", "ABILITY NOT DISABILITY", "LEARN . BUILD . LEAD", "SWACHH CAMPUS",
           "READ MORE", "TEAMWORK", "BE KIND", "CODE THE FUTURE", "GREEN CAMPUS", "RESPECT ALL",
           "NEVER GIVE UP", "SAFETY FIRST", "SAVE WATER", "JAI HIND", "STAY CURIOUS", "THINK BIG",
           "HELP EACH OTHER", "SKILL INDIA", "DIGITAL INDIA", "EVERY VOICE MATTERS", "BELIEVE", "EXPLORE",
           "CREATE", "INSPIRE", "WORK HARD", "SHINE", "GROW", "CARE", "SHARE", "SMILE", "FOCUS", "IMAGINE",
           "BUILD", "LEAD", "SERVE", "HOPE"]


def _panel(d, x0, w, h, i, small):
    """draw panel i: the theme comes from i, and colours, shapes and slogan from a per-panel seed,
    so no two panels are the same."""
    import random
    rng = random.Random(1000 + i)

    def col():
        return tuple(rng.randint(30, 235) for _ in range(3))

    theme = i % 13
    bg = col()
    d.rectangle([x0, 0, x0 + w, h], fill=bg)
    cx = x0 + w / 2
    if theme == 0:                                          # sunrise / sunset over hills
        a, b = (250, rng.randint(120, 200), 80), (rng.randint(80, 160), 170, 230)
        for yy in range(h):
            t = yy / h
            d.line([x0, yy, x0 + w, yy], fill=tuple(int(a[k] * (1 - t) + b[k] * t) for k in range(3)))
        sx = x0 + rng.randint(50, w - 50)
        d.ellipse([sx - 30, 50, sx + 30, 110], fill=(255, 215, 70))
        for layer in range(rng.randint(2, 3)):
            pts = [(x0, h)] + [(x0 + k * w / 4, h - rng.randint(70, 130) + layer * 25) for k in range(5)] + [(x0 + w, h)]
            d.polygon(pts, fill=(40 + layer * 20, 130 - layer * 25, 50))
    elif theme == 1:                                        # tree with books
        d.rectangle([cx - 10, 110, cx + 10, 205], fill=(110, 70, 40))
        g = (rng.randint(30, 80), rng.randint(120, 180), rng.randint(40, 90))
        for _ in range(5):
            r = rng.randint(25, 40)
            ox, oy = rng.randint(-45, 45), rng.randint(40, 100)
            d.ellipse([cx + ox - r, oy - r, cx + ox + r, oy + r], fill=g)
        for k in range(rng.randint(3, 5)):
            d.rectangle([x0 + 40 + k * 36, 190, x0 + 70 + k * 36, 220], fill=col(), outline=(30, 30, 30))
    elif theme == 2:                                        # tricolour + accessibility symbol
        for k, c in enumerate(((255, 153, 51), (255, 255, 255), (19, 136, 8))):
            d.rectangle([x0, k * 74, x0 + w, (k + 1) * 74], fill=c)
        cy = 112 + rng.randint(-8, 8)
        variant = (i // 13) % 3
        navy, wht = (20, 70, 160), (255, 255, 255)
        if variant == 0:                                    # accessibility symbol
            d.ellipse([cx - 55, cy - 55, cx + 55, cy + 55], fill=navy)
            d.ellipse([cx - 4, cy - 44, cx + 12, cy - 28], fill=wht)
            d.line([cx + 4, cy - 24, cx - 2, cy + 10], fill=wht, width=6)
            d.line([cx - 2, cy + 10, cx + 28, cy + 10], fill=wht, width=6)
            d.line([cx + 28, cy + 10, cx + 36, cy + 34], fill=wht, width=6)
            d.arc([cx - 30, cy - 10, cx + 22, cy + 42], 20, 300, fill=wht, width=6)
        elif variant == 1:                                  # Ashoka Chakra: 24 spokes
            d.ellipse([cx - 40, cy - 40, cx + 40, cy + 40], outline=(0, 0, 128), width=5)
            for k in range(24):
                ang = 2 * math.pi * k / 24
                d.line([cx, cy, cx + 38 * math.cos(ang), cy + 38 * math.sin(ang)], fill=(0, 0, 128), width=2)
            d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(0, 0, 128))
        else:                                               # open book with braille dots
            d.polygon([(cx - 70, cy - 30), (cx, cy - 18), (cx, cy + 40), (cx - 70, cy + 28)], fill=wht, outline=navy)
            d.polygon([(cx + 70, cy - 30), (cx, cy - 18), (cx, cy + 40), (cx + 70, cy + 28)], fill=wht, outline=navy)
            for bx in range(3):
                for by in range(3):
                    if (bx + by + i) % 2 == 0:
                        for side in (-1, 1):
                            px = cx + side * (18 + bx * 16)
                            d.ellipse([px - 4, cy - 8 + by * 14 - 4, px + 4, cy - 8 + by * 14 + 4], fill=navy)
    elif theme == 3:                                        # rangoli
        cy = 110
        for r in range(100, 10, -rng.randint(16, 26)):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col())
        n = rng.choice((8, 10, 12, 16))
        for k in range(n):
            ang = 2 * math.pi * k / n
            px, py = cx + 84 * math.cos(ang), cy + 84 * math.sin(ang)
            d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 255, 255))
    elif theme == 4:                                        # city skyline
        for _ in range(rng.randint(6, 9)):
            bw = rng.randint(18, 40)
            bx = x0 + rng.randint(0, w - bw)
            bh = rng.randint(60, 180)
            c = tuple(v // 2 for v in col())
            d.rectangle([bx, 222 - bh, bx + bw, 222], fill=c)
            for wy in range(222 - bh + 8, 214, 16):
                d.rectangle([bx + 5, wy, bx + 9, wy + 6], fill=(255, 230, 120))
    elif theme == 5:                                        # rocket and stars
        d.rectangle([x0, 0, x0 + w, h], fill=(15, 20, 60))
        for _ in range(40):
            sx, sy = x0 + rng.randint(0, w), rng.randint(0, 220)
            d.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(255, 255, 220))
        rx = cx + rng.randint(-60, 60)
        d.polygon([(rx, 30), (rx - 22, 80), (rx + 22, 80)], fill=(220, 50, 50))
        d.rectangle([rx - 22, 80, rx + 22, 165], fill=(235, 235, 235))
        d.polygon([(rx - 22, 165), (rx - 40, 190), (rx - 22, 145)], fill=(220, 50, 50))
        d.polygon([(rx + 22, 165), (rx + 40, 190), (rx + 22, 145)], fill=(220, 50, 50))
        d.polygon([(rx - 14, 167), (rx + 14, 167), (rx, 215)], fill=(255, 160, 30))
        d.ellipse([rx - 9, 100, rx + 9, 118], fill=(80, 150, 230))
    elif theme == 6:                                        # gears / technology
        for _ in range(3):
            r = rng.randint(28, 55)
            gx, gy = x0 + rng.randint(r + 8, w - r - 8), rng.randint(r + 8, 215 - r)
            c = col()
            for k in range(10):
                ang = 2 * math.pi * k / 10
                tx, ty = gx + (r + 6) * math.cos(ang), gy + (r + 6) * math.sin(ang)
                d.rectangle([tx - 7, ty - 7, tx + 7, ty + 7], fill=c)
            d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=c)
            d.ellipse([gx - r // 3, gy - r // 3, gx + r // 3, gy + r // 3], fill=bg)
    elif theme == 7:                                        # Warli folk art: dancers in a circle
        d.rectangle([x0, 0, x0 + w, h], fill=(150 + rng.randint(-20, 20), 70, 40))
        n = rng.randint(7, 11)
        wh = (245, 240, 230)
        for k in range(n):
            ang = 2 * math.pi * k / n
            fx, fy = cx + 80 * math.cos(ang), 115 + 55 * math.sin(ang)
            d.ellipse([fx - 5, fy - 30, fx + 5, fy - 20], fill=wh)
            d.polygon([(fx - 8, fy - 18), (fx + 8, fy - 18), (fx, fy - 6)], fill=wh)
            d.polygon([(fx - 8, fy + 6), (fx + 8, fy + 6), (fx, fy - 6)], fill=wh)
            d.line([fx - 14, fy - 14, fx + 14, fy - 14], fill=wh, width=2)
        d.ellipse([cx - 14, 101, cx + 14, 129], outline=wh, width=3)
    elif theme == 8:                                        # abstract triangles
        for _ in range(rng.randint(8, 14)):
            d.polygon([(x0 + rng.randint(0, w), rng.randint(0, 220)) for _ in range(3)], fill=col())
    elif theme == 9:                                        # river and boat
        for yy in range(130, 222, 12):
            d.arc([x0 - 20, yy - 10, x0 + w + 20, yy + 20], 180, 360, fill=(60, 120, 200), width=6)
        bx = x0 + rng.randint(80, w - 80)
        d.polygon([(bx - 50, 150), (bx + 50, 150), (bx + 35, 175), (bx - 35, 175)], fill=(120, 70, 30))
        d.polygon([(bx, 60), (bx, 148), (bx + 45, 148)], fill=(250, 250, 240))
    elif theme == 10:                                       # peacock feathers
        for k in range(rng.randint(4, 6)):
            fx = x0 + 40 + k * (w - 80) / 5
            d.line([fx, 222, fx + rng.randint(-20, 20), 70], fill=(40, 110, 60), width=3)
            for r, c in ((32, (20, 120, 90)), (22, (30, 80, 170)), (12, (20, 40, 90)), (5, (240, 200, 60))):
                d.ellipse([fx - r, 70 - r, fx + r, 70 + r], fill=c)
    elif theme == 11:                                       # lightbulb idea
        d.ellipse([cx - 50, 40, cx + 50, 140], fill=(255, 225, 80))
        d.rectangle([cx - 22, 138, cx + 22, 170], fill=(150, 150, 150))
        for k in range(8):
            ang = math.pi + k * math.pi / 7
            d.line([cx + 60 * math.cos(ang), 90 + 60 * math.sin(ang),
                    cx + 85 * math.cos(ang), 90 + 85 * math.sin(ang)], fill=(255, 225, 80), width=5)
    else:                                                   # pop-art stripes and circles
        for k in range(0, w, 32):
            d.rectangle([x0 + k, 0, x0 + k + 16, h], fill=col())
        for _ in range(3):
            r = rng.randint(20, 45)
            px, py = x0 + rng.randint(r, w - r), rng.randint(r, 220 - r)
            d.ellipse([px - r, py - r, px + r, py + r], fill=col(), outline=(255, 255, 255), width=4)
    # slogan strip: a different slogan on every panel
    d.rectangle([x0, h - 34, x0 + w, h], fill=(250, 248, 240))
    d.text((cx, h - 17), SLOGANS[i % len(SLOGANS)], fill=(30, 40, 90), font=small, anchor="mm")
    d.rectangle([x0, 0, x0 + w - 1, h - 1], outline=(110, 90, 70), width=5)   # frame


def make_mural_texture():
    """unique wall-art panels along the campus-side wall, split into textures of 8 panels each."""
    from PIL import Image, ImageDraw, ImageFont
    mu1, mu2, _ = MURAL
    n_panels = max(1, round((mu2 - mu1) * S / MURAL_PANEL_M))
    n_tex = math.ceil(n_panels / MURAL_PER_TEXTURE)
    try:
        small = ImageFont.truetype("arialbd.ttf", 18)
    except OSError:
        small = ImageFont.load_default()
    pw, h = 256, 256
    for t in range(n_tex):
        im = Image.new("RGB", (pw * MURAL_PER_TEXTURE, h), (236, 226, 204))
        d = ImageDraw.Draw(im)
        for k in range(MURAL_PER_TEXTURE):
            _panel(d, k * pw, pw, h, t * MURAL_PER_TEXTURE + k, small)
        im.save(os.path.join(HERE, "worlds", "textures", f"wall_mural_{t}.png"))
    return n_panels, n_tex


def make_road_sign_textures():
    """simple Indian-style road sign faces (256 px)."""
    from PIL import Image, ImageDraw, ImageFont
    tdir = os.path.join(HERE, "worlds", "textures")
    try:
        big = ImageFont.truetype("arialbd.ttf", 96)
        mid = ImageFont.truetype("arialbd.ttf", 54)
        small = ImageFont.truetype("arialbd.ttf", 34)
    except OSError:
        big = mid = small = ImageFont.load_default()
    red, white, black, blue, yel = (200, 20, 30), (255, 255, 255), (20, 20, 20), (20, 70, 170), (250, 200, 0)
    n = 256
    for kind in ("speed20", "bump", "ped", "giveway", "noparking", "stop", "gate", "turnright", "school"):
        im = Image.new("RGB", (n, n), (180, 180, 180))
        d = ImageDraw.Draw(im)
        if kind == "speed20":
            d.ellipse([8, 8, n - 8, n - 8], fill=red); d.ellipse([36, 36, n - 36, n - 36], fill=white)
            d.text((n / 2, n / 2), "20", fill=black, font=big, anchor="mm")
        elif kind in ("bump", "ped", "school", "giveway"):
            if kind == "giveway":
                tri = [(12, 24), (n - 12, 24), (n / 2, n - 16)]; inner = [(46, 44), (n - 46, 44), (n / 2, n - 62)]
            else:
                tri = [(n / 2, 12), (n - 10, n - 24), (10, n - 24)]; inner = [(n / 2, 58), (n - 44, n - 44), (44, n - 44)]
            d.polygon(tri, fill=red); d.polygon(inner, fill=white)
            if kind == "bump":
                d.chord([70, 120, 186, 220], 180, 360, fill=black); d.rectangle([60, 168, 196, 176], fill=black)
            elif kind == "ped":
                d.ellipse([118, 92, 138, 112], fill=black); d.line([128, 112, 124, 158], fill=black, width=10)
                d.line([124, 158, 108, 192], fill=black, width=9); d.line([124, 158, 146, 192], fill=black, width=9)
                d.line([126, 126, 108, 146], fill=black, width=8); d.line([126, 126, 146, 142], fill=black, width=8)
                d.rectangle([80, 196, 176, 202], fill=black)
            elif kind == "school":
                for cx in (108, 150):
                    d.ellipse([cx - 9, 100, cx + 9, 118], fill=black); d.line([cx, 118, cx, 160], fill=black, width=10)
                    d.line([cx, 160, cx - 12, 196], fill=black, width=8); d.line([cx, 160, cx + 12, 196], fill=black, width=8)
        elif kind == "noparking":
            d.ellipse([8, 8, n - 8, n - 8], fill=red); d.ellipse([34, 34, n - 34, n - 34], fill=blue)
            d.line([60, 60, n - 60, n - 60], fill=red, width=26)
            d.text((n / 2, n / 2), "P", fill=white, font=big, anchor="mm")
            d.line([60, 60, n - 60, n - 60], fill=red, width=26)
        elif kind == "stop":
            pts = [(n / 2 + 120 * math.cos(math.pi / 8 + k * math.pi / 4), n / 2 + 120 * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
            d.polygon(pts, fill=red)
            d.text((n / 2, n / 2), "STOP", fill=white, font=mid, anchor="mm")
        elif kind == "gate":
            d.rectangle([4, 40, n - 4, n - 40], fill=blue)
            d.text((n / 2, n / 2), "GATE 2", fill=white, font=mid, anchor="mm")
        elif kind == "turnright":
            d.ellipse([8, 8, n - 8, n - 8], fill=blue)
            d.line([96, 200, 96, 120], fill=white, width=26); d.arc([96, 70, 196, 170], 180, 270, fill=white, width=26)
            d.line([140, 83, 176, 83], fill=white, width=26); d.polygon([(170, 50), (220, 84), (170, 118)], fill=white)
        im.save(os.path.join(tdir, f"sign_{kind}.png"))


def road_sign(i, x, y, facing_deg, kind):
    """pole with a sign plate; local -y is the face direction before rotation."""
    pole = pose_box(0, 0, 1.25, 0.08, 0.08, 2.5, (0.55, 0.56, 0.58))
    w = 0.75
    rect_kinds = ("gate",)
    face = quad([(-w / 2, -0.03, 2.2), (w / 2, -0.03, 2.2), (w / 2, -0.03, 2.2 + w), (-w / 2, -0.03, 2.2 + w)],
                tex=f"textures/sign_{kind}.png", tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False)
    back = pose_box(0, 0.0, 2.2 + w / 2, w, 0.03, w, (0.70, 0.70, 0.72))
    yaw = math.radians(facing_deg) + math.pi / 2       # local -y -> facing direction
    return (f'Solid {{ translation {x:.2f} {y:.2f} 0 rotation 0 0 1 {yaw:.4f} name "road sign {i} {kind}" '
            f"children [ {pole} {back} {face} ] boundingObject Pose {{ translation 0 0 1.25 children [ "
            f"Box {{ size 0.08 0.08 2.5 }} ] }} }}")


def stage(name, x, y, sx, sy, h, rgb):
    """open raised concrete stage: platform with a darker skirt, a coping edge and full-width steps
    down to the Ground on the south side. No walls or roof."""
    skirt, top, edge = (0.62, 0.60, 0.57), rgb, (0.90, 0.89, 0.86)
    parts = [pose_box(0, 0, h / 2, sx, sy, h, skirt),                       # body
             pose_box(0, 0, h - 0.04, sx + 0.2, sy + 0.2, 0.08, edge),     # coping
             pose_box(0, 0, h + 0.005, sx - 0.2, sy - 0.2, 0.01, top)]     # deck
    n = 4
    for k in range(n):                                                     # steps on the Ground side
        sh = h * (k + 1) / (n + 1)
        depth = 0.4 * (n - k)
        parts.append(pose_box(0, -sy / 2 - depth / 2, sh / 2, sx * 0.6, depth, sh, edge))
    return (f'Solid {{ translation {x:.3f} {y:.3f} 0 name "{name}" children [ ' + " ".join(parts)
            + f" ] boundingObject Pose {{ translation 0 0 {h / 2:.3f} children [ Box {{ size {sx:.3f} {sy:.3f} {h:.3f} }} ] }} }}")


def make_drum_text_texture():
    from PIL import Image, ImageDraw, ImageFont
    w, h = 2048, 256
    im = Image.new("RGB", (w, h), (243, 243, 240))
    d = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("arialbd.ttf", 84)
        f2 = ImageFont.truetype("arialbd.ttf", 84)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((w / 2, 70), "DR. AMBEDKAR INSTITUTE OF TECHNOLOGY", fill=(40, 40, 45), font=f1, anchor="mm")
    d.text((w / 2, 180), "FOR DIVYANGJAN, U.P.", fill=(40, 40, 45), font=f2, anchor="mm")
    im.save(os.path.join(HERE, "worlds", "textures", "drum_text.png"))
    # Hindi name for the brick wall
    im2 = Image.new("RGB", (2048, 128), (168, 108, 78))
    d2 = ImageDraw.Draw(im2)
    try:
        fh = ImageFont.truetype("Nirmala.ttc", 80)
    except OSError:
        try:
            fh = ImageFont.truetype("C:/Windows/Fonts/Nirmala.ttf", 80)
        except OSError:
            fh = f1
    d2.text((1024, 64), "डॉ. अम्बेडकर इंस्टीट्यूट ऑफ टेक्नोलॉजी फॉर दिव्यांगजन, उ.प्र.", fill=(45, 40, 40), font=fh, anchor="mm")
    im2.save(os.path.join(HERE, "worlds", "textures", "hindi_name.png"))
    pre = os.path.join(HERE, "inputs", "hindi_name.png")   # shaped by the Windows text engine (Pillow can't shape Hindi)
    if os.path.exists(pre):
        Image.open(pre).save(os.path.join(HERE, "worlds", "textures", "hindi_name.png"))


def main_gate():
    """rough model of the real main gate: white drum building with the college name on the west side,
    a white rectangular arch over the road with lights underneath, an approach road and low brown railings."""
    make_drum_text_texture()
    white, grey = (0.95, 0.95, 0.93), (0.80, 0.80, 0.78)
    gx, gy = W(185, 1205)                       # road centre at the gate line
    R, H = 5.5, 6.5
    dcx, dcy = gx - 3.0 - R - 0.6, gy - 1.5     # drum centre: west of the road, just outside the wall line
    parts = []
    # drum: cylinder + roof rim
    parts.append(f"Pose {{ translation {dcx:.2f} {dcy:.2f} {H / 2} children [ Shape {{ appearance {pbr(white)} "
                 f"geometry Cylinder {{ height {H} radius {R} subdivision 40 }} }} ] }}")
    parts.append(f"Pose {{ translation {dcx:.2f} {dcy:.2f} {H + 0.15} children [ Shape {{ appearance {pbr(grey)} "
                 f"geometry Cylinder {{ height 0.3 radius {R + 0.15} subdivision 40 }} }} ] }}")
    # college name wrapped on the drum's south-east face (strips along the arc)
    n, span = 16, 1.6                            # radians covered by the text
    a_mid = -math.pi / 2 + 0.45                  # facing south, turned a little towards the road
    for k in range(n):
        a0 = a_mid - span / 2 + span * k / n
        a1 = a0 + span / n
        r = R + 0.02
        p0 = (dcx + r * math.cos(a0), dcy + r * math.sin(a0))
        p1 = (dcx + r * math.cos(a1), dcy + r * math.sin(a1))
        z0, z1 = 3.6, 5.2
        parts.append(quad([(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z1), (p0[0], p0[1], z1)],
                          tex="textures/drum_text.png",
                          tcs=[(k / n, 0), ((k + 1) / n, 0), ((k + 1) / n, 1), (k / n, 1)], both=False))
    # windows on the drum facing the road
    for k in range(3):
        a = -0.15 + k * 0.12
        wx, wy = dcx + (R + 0.03) * math.cos(a), dcy + (R + 0.03) * math.sin(a)
        parts.append(pose_box(wx, wy, 2.2, 0.06, 0.6, 1.0, (0.25, 0.35, 0.45), a))
    # rectangular arch over the road: beam from the drum to an east pillar, lights underneath
    east_x = gx + 4.5
    beam_x0 = dcx + R * 0.6
    span_len = east_x - beam_x0
    parts.append(pose_box(east_x, gy - 1.5, (H + 0.6) / 2, 0.9, 3.0, H + 0.6, white))                  # east pillar
    parts.append(pose_box(beam_x0 + span_len / 2, gy - 1.5, H + 0.2, span_len, 3.2, 0.8, white))         # beam
    for k in range(8):                                                                                   # ceiling louvres + lights
        lx = beam_x0 + 1.0 + k * (span_len - 2.0) / 7
        parts.append(pose_box(lx, gy - 1.5, H - 0.3, 0.12, 2.8, 0.2, grey))
        parts.append(pose_box(lx, gy - 1.5, H - 0.45, 0.25, 0.25, 0.08, (1.0, 1.0, 0.85)))
    # dusty approach outside the gate (as in the photos)
    pass   # (the approach outside the gate is a normal black road, see ROADS["outside_approach ..."])
    # brick name wall east of the arch, with the college name in Hindi and a planter with bushes in front
    bw_len, bw_h = 10.0, 1.8
    # built in a local frame (x along the wall, face towards -y), then turned 45 deg so it runs diagonally
    # from the arch pillar to the south-east and faces south-west, as on the real gate
    outer_parts, parts = parts, []
    bwx, bwy = bw_len / 2, 0.0
    brick = (0.66, 0.42, 0.30)
    parts.append(pose_box(bwx, bwy, bw_h / 2, bw_len, 0.5, bw_h, brick))
    parts.append(pose_box(bwx, bwy, bw_h + 0.05, bw_len + 0.1, 0.6, 0.1, (0.55, 0.36, 0.26)))
    parts.append(quad([(bwx - bw_len / 2 + 0.3, bwy - 0.27, 1.0), (bwx + bw_len / 2 - 0.3, bwy - 0.27, 1.0),
                       (bwx + bw_len / 2 - 0.3, bwy - 0.27, 1.6), (bwx - bw_len / 2 + 0.3, bwy - 0.27, 1.6)],
                      tex="textures/hindi_name.png", tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False))
    parts.append(pose_box(bwx, bwy - 1.4, 0.3, bw_len, 2.2, 0.6, (0.62, 0.45, 0.35)))                     # planter
    for k in range(8):
        bx_ = bwx - bw_len / 2 + 0.8 + k * (bw_len - 1.6) / 7
        parts.append(f"Pose {{ translation {bx_:.2f} {bwy - 1.4 + (0.4 if k % 2 else -0.4):.2f} 0.9 children [ Shape {{ "
                     f"appearance {pbr((0.17, 0.42, 0.18))} geometry Sphere {{ radius 0.45 subdivision 2 }} }} ] }}")
    outer_parts.append(f"Pose {{ translation {east_x + 0.6:.2f} {gy - 1.6:.2f} 0 rotation 0 0 1 -0.7854 children [ "
                       + " ".join(parts) + " ] }")
    parts = outer_parts
    # wooden-look decorative railings (as in the photos): on each side they start beside the gate, run along the
    # road edge, then sweep away from the road in a wide curve. Two rails, posts and a criss-cross infill.
    brown, dark = (0.50, 0.32, 0.22), (0.38, 0.24, 0.16)

    def rail_path(side):
        e = gx + side * (RW * S / 2 + 1.2)                     # 1.2 m off the road edge
        pts = [(e, gy - 3.6 - k * 1.0) for k in range(9)]       # straight along the road, 8 m
        cy0, Rr = pts[-1][1], 9.0                               # then a wide quarter curve away from the road
        cxr = e + side * Rr
        for k in range(1, 15):
            a = (math.pi / 2) * k / 14
            pts.append((cxr - side * Rr * math.cos(a), cy0 - Rr * math.sin(a)))
        return pts

    for side in (-1, 1):
        pts = rail_path(side)
        for a, b in zip(pts[:-1], pts[1:]):
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            L = math.dist(a, b)
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            parts.append(pose_box(mx, my, 0.95, L + 0.05, 0.10, 0.10, brown, yaw))             # top rail
            parts.append(pose_box(mx, my, 0.20, L + 0.05, 0.10, 0.10, brown, yaw))             # bottom rail
            parts.append(pose_box(a[0], a[1], 0.55, 0.16, 0.16, 1.1, dark))                     # post
            for sgn in (1, -1):                                                                  # criss-cross
                parts.append(f"Pose {{ translation {mx:.3f} {my:.3f} 0.57 rotation 0 0 1 {yaw:.4f} children [ "
                             f"Pose {{ rotation 0 1 0 {sgn * 0.62:.3f} children [ "
                             f"{box_shape(L * 0.9, 0.06, 0.06, brown)} ] }} ] }}")
        parts.append(pose_box(pts[-1][0], pts[-1][1], 0.55, 0.16, 0.16, 1.1, dark))
    bo = (f"Pose {{ translation {dcx:.2f} {dcy:.2f} {H / 2} children [ Cylinder {{ height {H} radius {R} }} ] }} "
          f"Pose {{ translation {east_x:.2f} {gy - 1.5:.2f} {H / 2} children [ Box {{ size 0.9 3.0 {H} }} ] }}")
    return 'Solid { name "main gate" children [ ' + " ".join(parts) + f" ] boundingObject Group {{ children [ {bo} ] }} }}"


def make_board_texture(name, text):
    """white board with red lettering, e.g. CANTEEN; returns the texture url."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 512, 128
    im = Image.new("RGB", (w, h), (252, 250, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([3, 3, w - 4, h - 4], outline=(170, 40, 30), width=6)
    size = 72
    try:
        font = ImageFont.truetype("arialbd.ttf", size)
        while size > 24 and d.textlength(text, font=font) > w - 40:      # shrink long names to fit the board
            size -= 4
            font = ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    d.text((w / 2, h / 2), text, fill=(170, 40, 30), font=font, anchor="mm")
    fn = "board_" + "".join(c for c in name.lower() if c.isalnum()) + ".png"
    im.save(os.path.join(HERE, "worlds", "textures", fn))
    return "textures/" + fn


def make_sign_texture():
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1600, 160
    im = Image.new("RGB", (w, h), (250, 250, 246))
    d = ImageDraw.Draw(im)
    navy = (20, 40, 110)
    d.rectangle([4, 4, w - 5, h - 5], outline=navy, width=5)
    if os.path.exists(LOGO):                                                # college logo
        logo = Image.open(LOGO).convert("RGB").resize((140, 140), Image.LANCZOS)
        im.paste(logo, (10, 10))
    else:
        d.ellipse([22, 22, 138, 138], outline=navy, width=6)
    size = 64
    font = None
    for f in ("arialbd.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(f, size)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default()
    while size > 20 and d.textlength(COLLEGE_NAME, font=font) > w - 210:
        size -= 2
        font = font.font_variant(size=size) if hasattr(font, "font_variant") else font
    tw = d.textlength(COLLEGE_NAME, font=font)
    d.text((165 + (w - 190 - tw) / 2, h / 2), COLLEGE_NAME, fill=navy, font=font, anchor="lm")
    im = im.resize((2048, 256), Image.LANCZOS)   # power-of-two size for Webots
    im.save(os.path.join(HERE, "worlds", "textures", "college_sign.png"))


def portico(hd, depth=None, sign="textures/college_sign.png", gallery=0.0):
    """white pillared entrance porch with a gable and the name board. With `gallery` > 0 the porch stands that
    far out in front of the wall, joined to the doors by a covered gallery with a flat roof (main entrance)."""
    white, W, D = (0.97, 0.93, 0.83), 5.6, (depth or PORTICO_DEPTH)   # creamy white
    hb = hd + gallery                  # back of the porch (front of the gallery)
    yf = -hd - D                       # front edge of the porch
    glass, frame = (0.20, 0.27, 0.33), (0.30, 0.30, 0.32)
    p = [pose_box(0, -hd - 0.05, 1.5, 3.6, 0.10, 3.0, glass),                         # glass entrance doors
         pose_box(0, -hd - 0.08, 3.05, 3.8, 0.12, 0.12, frame),
         pose_box(-1.85, -hd - 0.08, 1.5, 0.12, 0.12, 3.0, frame),
         pose_box(1.85, -hd - 0.08, 1.5, 0.12, 0.12, 3.0, frame),
         pose_box(0, -hd - 0.08, 1.5, 0.08, 0.12, 3.0, frame),
         pose_box(0, -hb - D / 2, 0.12, W + 0.6, D + 0.4, 0.24, (0.86, 0.86, 0.84)),  # porch floor
         ]
    # smooth wheelchair ramp across the whole front: an exact wedge from the porch floor (0.24 m)
    # down to the paving, 1:12 slope, flush with the porch edge (cars can drive up too)
    rise, ground = 0.24, 0.013
    rl = rise * 12
    a = (W + 0.6) / 2
    y0 = -hb - D - 0.2              # porch front edge
    y1 = y0 - rl                    # bottom of the ramp
    ramp = (0.84, 0.82, 0.78)
    p.append(quad([(-a, y1, ground), (a, y1, ground), (a, y0, rise), (-a, y0, rise)], ramp))       # slope
    p.append(quad([(-a, y1, ground), (-a, y0, rise), (-a, y0, ground)], ramp))                    # sides
    p.append(quad([(a, y1, ground), (a, y0, ground), (a, y0, rise)], ramp))
    for px in (-W / 2 + 0.5, W / 2 - 0.5):
        for py in (-hb - 1.2, yf + 0.5):
            p += [f"Pose {{ translation {px:.3f} {py:.3f} {0.24 + 1.8:.3f} rotation 1 0 0 1.5708 children [ "
                  f"Pose {{ rotation 1 0 0 -1.5708 children [ Shape {{ appearance {pbr(white)} geometry "
                  f"Cylinder {{ height 3.6 radius 0.24 subdivision 20 }} }} ] }} ] }}",          # round pillar
                  pose_box(px, py, 0.69, 0.8, 0.8, 0.9, white),                       # tall square plinth
                  pose_box(px, py, 3.74, 0.65, 0.65, 0.2, white)]                     # capital
    p.append(pose_box(0, -hb - D / 2, 4.01, W + 0.4, D + 0.6, 0.34, white))           # flat roof
    a, z0, z1, zr = (W + 0.4) / 2, 4.18, 5.28, 6.3
    yb = yf - 0.3
    p.append(pose_box(0, yb + 0.15, (z0 + z1) / 2, 2 * a, 0.3, z1 - z0, white))       # name board
    p.append(quad([(-a + 0.2, yb - 0.01, z0 + 0.1), (a - 0.2, yb - 0.01, z0 + 0.1),
                   (a - 0.2, yb - 0.01, z1 - 0.1), (-a + 0.2, yb - 0.01, z1 - 0.1)],
                  tex=sign, tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False))
    side_len = -hb - yb
    for sx_ in (-1, 1):                                                               # side boards (no hollow look)
        p.append(pose_box(sx_ * (a - 0.15), (yb - hd) / 2, (z0 + z1) / 2, 0.3, side_len, z1 - z0, white))
    p.append(pose_box(0, (yb - hd) / 2, z1 - 0.05, 2 * a, side_len, 0.1, white))       # ceiling under the gable
    p.append(quad([(-a, yb, z1), (a, yb, z1), (0, yb, zr)], white))                    # gable front
    p.append(quad([(-a, -hb, z1), (a, -hb, z1), (0, -hb, zr)], white))                 # gable back
    roof = (0.92, 0.88, 0.78)
    ae, ze = a + 0.6, z1 - 0.3                                                         # eaves overhang the sides
    p.append(quad([(-ae, yb, ze), (0, yb, zr), (0, -hb, zr), (-ae, -hb, ze)], roof))   # sloped roof
    p.append(quad([(ae, yb, ze), (ae, -hb, ze), (0, -hb, zr), (0, yb, zr)], roof))
    p.append(quad([(-ae, yb, ze), (-a, yb, z1), (0, yb, zr)], white))                  # gable trim over the eaves
    p.append(quad([(ae, yb, ze), (0, yb, zr), (a, yb, z1)], white))
    if sign == "textures/college_sign.png":                                            # main entrance only
        fz = zr + 0.0
        p.append(pose_box(0, -hb - 0.6, fz + 2.5, 0.08, 0.08, 5.0, (0.75, 0.75, 0.75)))   # flag pole
        for k, col in enumerate(((0.07, 0.53, 0.03), (1.0, 1.0, 1.0), (1.0, 0.6, 0.2))):   # tricolour (top saffron)
            p.append(pose_box(0.75, -hb - 0.6, fz + 4.2 + k * 0.3, 1.4, 0.02, 0.3, col))
        p.append(f"Pose {{ translation 0.75 {-hb - 0.62:.3f} {fz + 4.5:.3f} rotation 1 0 0 1.5708 children [ Shape {{ "
                 f"appearance {pbr((0.0, 0.0, 0.5))} geometry Cylinder {{ height 0.03 radius 0.11 subdivision 16 }} }} ] }}")
        lx = W / 2 + 2.2                                                                # lamp post beside the porch
        p.append(pose_box(lx, yf + 1.0, 3.5, 0.12, 0.12, 7.0, (0.55, 0.56, 0.58)))
        p.append(pose_box(lx - 0.6, yf + 1.0, 6.95, 1.2, 0.08, 0.08, (0.55, 0.56, 0.58)))
        p.append(pose_box(lx - 1.1, yf + 1.0, 6.85, 0.5, 0.25, 0.15, (0.95, 0.95, 0.85)))
    if gallery > 0:                    # covered gallery from the porch back into the recessed entrance
        gw = W + 1.6
        p.append(pose_box(0, -hd - gallery / 2, 0.12, gw, gallery + 0.05, 0.24, (0.86, 0.86, 0.84)))    # floor
        p.append(pose_box(0, -hd - gallery / 2, 3.75, gw, gallery + 0.05, 0.3, white))                  # flat roof
        p.append(pose_box(0, -hd - gallery / 2, 3.55, gw - 0.4, gallery, 0.1, (0.90, 0.88, 0.84)))     # ceiling
        for sx_ in (-1, 1):
            p.append(pose_box(sx_ * (gw / 2 - 0.15), -hd - gallery / 2, 3.75, 0.3, gallery + 0.05, 0.5, white))
            p.append(pose_box(sx_ * (gw / 2 - 0.3), -hb + 0.3, 2.0, 0.35, 0.35, 3.6, white))           # corner posts
    return p

def main_portico(hd, gallery, depth, sign="textures/college_sign.png"):
    """main entrance canopy as in the photos: ONE gabled roof running from the name board straight back to the
    building wall, on four round pillars with tall square plinths, raised floor with a ramp, glass doors."""
    white, roofc = (0.97, 0.93, 0.83), (0.92, 0.88, 0.78)
    W = 6.6
    L = gallery + depth
    yb, yf = -hd, -hd - L                         # wall side / front edge
    p = []
    glass, frame = (0.20, 0.27, 0.33), (0.30, 0.30, 0.32)
    p += [pose_box(0, yb - 0.05, 1.5, 3.6, 0.10, 3.0, glass),                    # glass doors
          pose_box(0, yb - 0.08, 3.05, 3.8, 0.12, 0.12, frame),
          pose_box(-1.85, yb - 0.08, 1.5, 0.12, 0.12, 3.0, frame),
          pose_box(1.85, yb - 0.08, 1.5, 0.12, 0.12, 3.0, frame),
          pose_box(0, yb - 0.08, 1.5, 0.08, 0.12, 3.0, frame)]
    p.append(pose_box(0, (yb + yf) / 2, 0.12, W + 0.6, L, 0.24, (0.86, 0.86, 0.84)))   # raised floor
    rise, ground, rl = 0.24, 0.013, 2.9                                                # ramp in front
    a = (W + 0.6) / 2
    y0, y1 = yf, yf - rl
    ramp = (0.84, 0.82, 0.78)
    p.append(quad([(-a, y1, ground), (a, y1, ground), (a, y0, rise), (-a, y0, rise)], ramp))
    p.append(quad([(-a, y1, ground), (-a, y0, rise), (-a, y0, ground)], ramp))
    p.append(quad([(a, y1, ground), (a, y0, ground), (a, y0, rise)], ramp))
    for px in (-W / 2 + 0.5, W / 2 - 0.5):                                              # 2 front + 2 middle pillars
        for py in (yf + 0.6, yf + depth):
            p += [f"Pose {{ translation {px:.3f} {py:.3f} 2.1 children [ "
                  f"Shape {{ appearance {pbr(white)} geometry Cylinder {{ height 3.6 radius 0.22 subdivision 20 }} }} ] }}",
                  pose_box(px, py, 0.69, 0.8, 0.8, 0.9, white),
                  pose_box(px, py, 3.82, 0.55, 0.55, 0.16, white)]
    # roof slab with fascia band all round (one level over the whole length)
    p.append(pose_box(0, (yb + yf) / 2 - 0.15, 4.1, W + 0.6, L + 0.3, 0.45, white))
    p.append(pose_box(0, (yb + yf) / 2 - 0.15, 3.86, W + 0.3, L + 0.1, 0.04, (0.90, 0.88, 0.84)))   # ceiling
    # gable roof along the whole length, eaves overhanging the sides
    ae, ze, zr = W / 2 + 0.6, 4.3, 5.05
    yfr = yf - 0.3
    p.append(quad([(-ae, yfr, ze), (0, yfr, zr), (0, yb, zr), (-ae, yb, ze)], roofc))
    p.append(quad([(ae, yfr, ze), (ae, yb, ze), (0, yb, zr), (0, yfr, zr)], roofc))
    # front: name board and gable trim
    bw, z0, z1 = W / 2, 4.05, 4.95
    p.append(pose_box(0, yfr - 0.12, (z0 + z1) / 2, 2 * bw + 0.3, 0.2, z1 - z0, white))
    p.append(quad([(-bw + 0.15, yfr - 0.23, z0 + 0.08), (bw - 0.15, yfr - 0.23, z0 + 0.08),
                   (bw - 0.15, yfr - 0.23, z1 - 0.08), (-bw + 0.15, yfr - 0.23, z1 - 0.08)],
                  tex=sign, tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False))
    p.append(quad([(-bw - 0.15, yfr - 0.12, z1), (bw + 0.15, yfr - 0.12, z1), (0, yfr - 0.12, zr + 0.2)], white))
    p.append(quad([(-ae, yfr - 0.02, ze), (-bw - 0.15, yfr - 0.02, z1), (0, yfr - 0.02, zr + 0.2), (bw + 0.15, yfr - 0.02, z1),
                   (ae, yfr - 0.02, ze)], white))
    # flag pole rising from behind the board, lamp post at the left front
    p.append(pose_box(0, yf + 1.2, zr + 2.5, 0.08, 0.08, 5.0, (0.75, 0.75, 0.75)))
    for k, col in enumerate(((0.07, 0.53, 0.03), (1.0, 1.0, 1.0), (1.0, 0.6, 0.2))):
        p.append(pose_box(0.75, yf + 1.2, zr + 4.2 + k * 0.3, 1.4, 0.02, 0.3, col))
    lx = W / 2 + 2.2                                  # lamp post on the right side (east) of the canopy
    p.append(pose_box(lx, yf + 0.8, 3.5, 0.12, 0.12, 7.0, (0.55, 0.56, 0.58)))
    p.append(pose_box(lx - 0.6, yf + 0.8, 6.95, 1.2, 0.08, 0.08, (0.55, 0.56, 0.58)))
    p.append(pose_box(lx - 1.1, yf + 0.8, 6.85, 0.5, 0.25, 0.15, (0.95, 0.95, 0.85)))
    return p



CAR_COLOURS = [(0.85, 0.10, 0.10), (0.95, 0.95, 0.95), (0.10, 0.25, 0.65), (0.15, 0.15, 0.15),
               (0.70, 0.70, 0.72), (0.90, 0.55, 0.10), (0.20, 0.45, 0.30), (0.55, 0.10, 0.15)]


def parked_cars():
    """(x, y, heading deg, rgb) in metres. 90 = nose north (towards the buildings)."""
    cars = []
    # parking lot: stalls are 2.6 m wide; north row noses in towards the Department, south row noses south
    x, y, sx, sy = rect_m(522, 420, 600, 478)
    for i, k in enumerate((0, 2, 3, 6)):
        cars.append((x - sx / 2 + 0.5 + 1.3 + k * 2.6, y + sy / 2 - 2.9, 90, CAR_COLOURS[i]))
    for i, k in enumerate((1, 4)):
        cars.append((x - sx / 2 + 0.5 + 1.3 + k * 2.6, y - sy / 2 + 2.9, -90, CAR_COLOURS[4 + i]))
    # open area around the entrance, facing the buildings (north), leaving the portico front clear
    for i, cx in enumerate((55.0, 58.5, 77.0, 108.0, 111.5, 115.0)):
        cars.append((cx, 184.0, 90, CAR_COLOURS[(i + 2) % len(CAR_COLOURS)]))
    # one white car inside the entrance portico, nose out (like the photo)
    x, y, sx, sy = rect_m(430, 303, 486, 404)
    cars.append((x, y - sy / 2 - ENTRY_RECESS_M - PORTICO_DEPTH / 2, -90, (0.97, 0.97, 0.97), 0.26))
    return cars


def car(name, x, y, yaw, rgb, z=0.02):
    """simple low-poly parked car (static obstacle). Local +x is the nose."""
    glass, tyre, white = (0.12, 0.16, 0.22), (0.06, 0.06, 0.06), (0.95, 0.95, 0.85)
    parts = [pose_box(0, 0, 0.55, 4.2, 1.75, 0.6, rgb),                     # body
             pose_box(-0.25, 0, 1.12, 2.3, 1.6, 0.55, glass),                # cabin glass
             pose_box(-0.25, 0, 1.42, 2.1, 1.55, 0.06, rgb),                 # roof
             pose_box(2.1, 0.6, 0.62, 0.04, 0.35, 0.15, white),              # headlights
             pose_box(2.1, -0.6, 0.62, 0.04, 0.35, 0.15, white),
             pose_box(-2.1, 0.6, 0.62, 0.04, 0.35, 0.15, (0.8, 0.05, 0.05)),  # tail lights
             pose_box(-2.1, -0.6, 0.62, 0.04, 0.35, 0.15, (0.8, 0.05, 0.05))]
    for wx in (1.35, -1.35):
        for wy in (0.82, -0.82):
            parts.append(f"Pose {{ translation {wx} {wy} 0.33 rotation 1 0 0 1.5708 children [ Shape {{ "
                         f"appearance {pbr(tyre)} geometry Cylinder {{ height 0.22 radius 0.33 subdivision 16 }} }} ] }}")
    return (f'Solid {{ translation {x:.2f} {y:.2f} {z:.2f} rotation 0 0 1 {yaw:.4f} name "{name}" children [ '
            + " ".join(parts) + " ] boundingObject Pose { translation 0 0 0.75 children [ Box { size 4.2 1.75 1.2 } ] } }")


def detailed_building(name, x, y, sx, sy, h, style):
    floors = max(1, round(h / FLOOR_H))
    hw, hd = sx / 2, sy / 2
    corners = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]   # CCW seen from above
    pts, tcs, ci, ti = [], [], [], []
    for i in range(4):
        (ax_, ay_), (bx, by) = corners[i], corners[(i + 1) % 4]
        length = math.hypot(bx - ax_, by - ay_)
        bays = max(1, round(length / BAY))
        k = len(pts)
        pts += [(ax_, ay_, 0), (bx, by, 0), (bx, by, h), (ax_, ay_, h)]
        tcs += [(0, 0), (bays, 0), (bays, floors), (0, floors)]
        ci += [k, k + 1, k + 2, k + 3, -1]
        ti += [k, k + 1, k + 2, k + 3, -1]
    walls = ("Shape { appearance PBRAppearance { baseColorMap ImageTexture { "
             f'url [ "textures/facade_{style}.png" ] }} roughness 1 metalness 0 }} '
             "geometry IndexedFaceSet { coord Coordinate { point [ "
             + ", ".join(f"{a:.2f} {b:.2f} {c:.2f}" for a, b, c in pts) + " ] } "
             "texCoord TextureCoordinate { point [ " + ", ".join(f"{a} {b}" for a, b in tcs) + " ] } "
             "coordIndex [ " + " ".join(map(str, ci)) + " ] texCoordIndex [ " + " ".join(map(str, ti)) + " ] } }")
    roof_rgb = ROOF[style]
    parts = [walls,
             pose_box(0, 0, h + 0.15, sx + 0.5, sy + 0.5, 0.3, roof_rgb),                       # roof slab
             pose_box(0, -hd + 0.15, h + 0.6, sx + 0.5, 0.3, 0.6, roof_rgb),                     # parapets
             pose_box(0, hd - 0.15, h + 0.6, sx + 0.5, 0.3, 0.6, roof_rgb),
             pose_box(-hw + 0.15, 0, h + 0.6, 0.3, sy + 0.5, 0.6, roof_rgb),
             pose_box(hw - 0.15, 0, h + 0.6, 0.3, sy + 0.5, 0.6, roof_rgb),
             pose_box(0, 0, 0.25, sx + 0.3, sy + 0.3, 0.5, (0.45, 0.42, 0.40)),                  # plinth
             ]
    entrance = ENTRANCE.get(name, "door")
    if entrance == "door":      # plain door + canopy + step on the south face
        parts += [pose_box(0, -hd - 0.06, 1.3, 2.4, 0.12, 2.6, (0.36, 0.22, 0.12)),
                  pose_box(0, -hd - 0.8, 2.95, 3.6, 1.6, 0.2, (0.92, 0.92, 0.90)),
                  pose_box(0, -hd - 0.7, 0.08, 3.4, 1.4, 0.16, (0.70, 0.70, 0.70))]
    elif entrance == "portico_west":  # small portico on the west face, its ramp running down to the campus road
        board = make_board_texture(name, name.upper())
        parts.append("Pose { rotation 0 0 1 -1.5708 children [ "
                     + " ".join(portico(hw, depth=SIDE_PORTICO_DEPTH, sign=board)) + " ] }")
    elif entrance == "door_west":   # door on the west face
        parts += [pose_box(-hw - 0.06, 0, 1.3, 0.12, 2.4, 2.6, (0.36, 0.22, 0.12)),
                  pose_box(-hw - 0.8, 0, 2.95, 1.6, 3.6, 0.2, (0.92, 0.92, 0.90)),
                  pose_box(-hw - 0.7, 0, 0.08, 1.4, 3.4, 0.16, (0.70, 0.70, 0.70))]
    elif entrance == "door_east":   # door on the east face, optional name board above it
        parts += [pose_box(hw + 0.06, 0, 1.3, 0.12, 2.4, 2.6, (0.36, 0.22, 0.12)),
                  pose_box(hw + 0.8, 0, 2.95, 1.6, 3.6, 0.2, (0.92, 0.92, 0.90)),
                  pose_box(hw + 0.7, 0, 0.08, 1.4, 3.4, 0.16, (0.70, 0.70, 0.70))]
        if name in SIGNS:
            tex = make_board_texture(name, SIGNS[name])
            z0, z1, half = 3.15, 3.95, 2.6
            xs = hw + 0.03
            # seen from the east (looking west) south is on the left, north on the right
            parts.append(quad([(xs, -half, z0), (xs, half, z0), (xs, half, z1), (xs, -half, z1)],
                              tex=tex, tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False))
    elif entrance == "portico":
        parts += main_portico(hd, ENTRY_RECESS_M, PORTICO_DEPTH)
    if h >= 6.5 and min(sx, sy) > 12:                                                              # stair room + tank
        parts.append(pose_box(hw * 0.5, hd * 0.4, h + 1.5, 3.5, 3.5, 3.0, FACADE_RGB(style)))
        parts.append(pose_box(hw * 0.5, hd * 0.4, h + 3.6, 2.0, 2.0, 1.2, (0.15, 0.15, 0.18)))
    return (f'Solid {{ translation {x:.3f} {y:.3f} 0 name "{name}" children [ ' + " ".join(parts) + " ] "
            f"boundingObject Pose {{ translation 0 0 {h / 2:.3f} children [ Box {{ size {sx:.3f} {sy:.3f} {h:.3f} }} ] }} }}")


def FACADE_RGB(style):
    return tuple(c / 255 for c in FACADES[style][0])


def flat_area(name, x, y, sx, sy, rgb):
    """courts, field, garden and parking with their line markings (visual only)."""
    white = (0.96, 0.96, 0.96)
    parts = [pose_box(0, 0, 0.025, sx, sy, 0.03, rgb)]
    z = 0.045
    inset = 1.0
    w = 0.12

    def outline(ix, iy, col=white):
        return [pose_box(0, -iy, z, 2 * ix, w, 0.005, col), pose_box(0, iy, z, 2 * ix, w, 0.005, col),
                pose_box(-ix, 0, z, w, 2 * iy, 0.005, col), pose_box(ix, 0, z, w, 2 * iy, 0.005, col)]

    if name.startswith("Basketball"):
        ix, iy = sx / 2 - inset, sy / 2 - inset
        parts += outline(ix, iy)
        parts.append(pose_box(0, 0, z, w, 2 * iy, 0.005, white) if sx > sy else
                     pose_box(0, 0, z, 2 * ix, w, 0.005, white))
        parts.append(f"Pose {{ translation 0 0 {z} children [ Shape {{ appearance {pbr(white)} "
                     f"geometry Cylinder {{ height 0.006 radius 1.8 subdivision 24 }} }} ] }}")
        parts.append(f"Pose {{ translation 0 0 {z + 0.002} children [ Shape {{ appearance {pbr(rgb)} "
                     f"geometry Cylinder {{ height 0.006 radius 1.65 subdivision 24 }} }} ] }}")   # makes it a ring
        for s in (-1, 1):                                                    # hoops
            hx = s * (ix - 0.3) if sx > sy else 0
            hy = 0 if sx > sy else s * (iy - 0.3)
            parts.append(pose_box(hx, hy, 1.5, 0.12, 0.12, 3.0, (0.3, 0.3, 0.3)))
            parts.append(pose_box(hx, hy, 3.1, 0.1 if sx > sy else 1.8, 1.8 if sx > sy else 0.1, 1.1, white))
    elif name.startswith("Badminton"):
        ix, iy = sx / 2 - inset, sy / 2 - inset
        parts += outline(ix, iy)
        parts += outline(ix - 0.8, iy - 0.8, (0.95, 0.85, 0.25))           # inner service lines
        long_x = sx > sy
        parts.append(pose_box(0, 0, 0.8, 0.05 if long_x else 2 * ix, 2 * iy if long_x else 0.05, 0.75,
                              (0.10, 0.10, 0.10)))                           # net
    elif name == "Parking":
        parts += outline(sx / 2 - 0.4, sy / 2 - 0.4)
        n = int((sx - 1) // 2.6)
        for k in range(n + 1):                                               # stall lines
            px = -sx / 2 + 0.5 + k * 2.6
            parts.append(pose_box(px, -sy / 2 + 2.9, z, w, 5.0, 0.005, white))
            parts.append(pose_box(px, sy / 2 - 2.9, z, w, 5.0, 0.005, white))
        parts.append(pose_box(-sx / 2 + 0.6, -sy / 2 - 0.4, 1.4, 0.1, 0.1, 2.8, (0.5, 0.5, 0.5)))   # P sign
        parts.append(pose_box(-sx / 2 + 0.6, -sy / 2 - 0.45, 2.9, 1.0, 0.06, 1.0, (0.10, 0.30, 0.80)))
        parts.append(pose_box(-sx / 2 + 0.6, -sy / 2 - 0.49, 2.9, 0.4, 0.02, 0.6, white))
    elif name == "Ground":
        parts += outline(sx / 2 - inset, sy / 2 - inset)
        parts.append(pose_box(0, 0, z, 2 * (sx / 2 - inset), w, 0.005, white))
    return f'Solid {{ translation {x:.3f} {y:.3f} 0 name "{name}" children [ ' + " ".join(parts) + " ] }"


# ----------------------------------------------------------------- build
def cyclist_robot(nm, path, spd, extra=None):
    x, y = W(*path[0])
    wheel = ("Pose { translation %s 0 0.34 rotation 1 0 0 1.5708 children [ Shape { appearance "
             + pbr((0.1, 0.1, 0.1)) + " geometry Cylinder { height 0.05 radius 0.34 } } ] }")
    return (f'Robot {{ translation {x:.2f} {y:.2f} 0 name "{nm}" controller "cyclist" supervisor TRUE '
            f'controllerArgs [ "--trajectory={traj_str(path)}" "--speed={spd}"'
            + "".join(f' "{e}"' for e in (extra.split(" --") if extra else []))
            + ' ] children [ '
            + wheel % "0.55" + " " + wheel % "-0.55" + " "
            + pose_box(0, 0, 0.62, 1.1, 0.05, 0.05, (0.8, 0.1, 0.1)) + " "
            + pose_box(-0.05, 0, 1.15, 0.28, 0.4, 0.62, (0.2, 0.4, 0.9)) + " "
            + "Pose { translation -0.05 0 1.62 children [ Shape { appearance " + pbr((0.9, 0.75, 0.6))
            + " geometry Sphere { radius 0.14 subdivision 2 } } ] } ] }")


def build():
    make_textures()
    make_sign_texture()
    make_road_sign_textures()
    global MURAL_INFO
    MURAL_INFO = make_mural_texture()
    out = []
    add = out.append
    add("#VRML_SIM R2025a utf8")
    add('EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/'
        'projects/humans/pedestrian/protos/Pedestrian.proto"')
    add("")
    add("WorldInfo {")
    add('  title "Campus self-driving bot"')
    add("  basicTimeStep 16")
    add("  contactProperties [")
    add('    ContactProperties { material1 "castor" material2 "default" coulombFriction [ 0 ] }')
    add("  ]")
    add("}")

    # angled overview from the south (eYantra style): camera forward = +x, up = +z
    # chase camera: starts just behind the bot and follows it (Webots "Tracking Shot")
    target = np.array([*W(ROBOT_START[0], ROBOT_START[1] - 40), 0.5])
    cam = np.array([*W(ROBOT_START[0] - 6, ROBOT_START[1] + 40), 7.0])
    f = (target - cam) / np.linalg.norm(target - cam)
    l = np.cross([0, 0, 1], f)
    l /= np.linalg.norm(l)
    u = np.cross(f, l)
    Rm = np.column_stack([f, l, u])
    ang = math.acos(max(-1, min(1, (np.trace(Rm) - 1) / 2)))
    axis = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    axis /= np.linalg.norm(axis)
    add(f"Viewpoint {{ orientation {axis[0]:.4f} {axis[1]:.4f} {axis[2]:.4f} {ang:.4f} "
        f'position {cam[0]:.1f} {cam[1]:.1f} {cam[2]:.1f} near 0.3 follow "campus_bot" followType "Tracking Shot" }}')
    add("Background { skyColor [ 0.62 0.80 0.95 ] }")
    add("DirectionalLight { direction -0.4 -0.3 -1 intensity 1.4 castShadows FALSE }")
    add("DirectionalLight { direction 0.5 0.6 -0.5 intensity 0.4 castShadows FALSE }")

    # ground (grass)
    add(solid_box("ground", 100, 150, -0.1, 700, 700, 0.2, GROUND_RGB))

    # grass strips
    for (u1, v1, u2, v2) in GRASS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        add(pose_box(x, y, 0.005, sx, sy, 0.01, (0.34, 0.55, 0.28)))

    # narrow lanes
    for (u1, v1, u2, v2, wpx) in LANES:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        add(pose_box(x, y, 0.009, max(sx, wpx * S), max(sy, wpx * S), 0.018, (0.24, 0.24, 0.26)))

    # thin pale-yellow campus paths
    for (u1, v1, u2, v2, wpx) in CAMPUS_PATHS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        add(pose_box(x, y, 0.012, max(sx, wpx * S), max(sy, wpx * S), 0.024, (0.86, 0.80, 0.56)))

    # footpaths
    for (u1, v1, u2, v2, wpx) in FOOTPATHS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        add(pose_box(x, y, 0.008, max(sx, wpx * S), max(sy, wpx * S), 0.016, (0.80, 0.76, 0.68)))

    # open interlocked area
    x, y, sx, sy = rect_m(*INTERLOCK)
    add(pose_box(x, y, 0.006, sx, sy, 0.012, (0.62, 0.62, 0.65)))

    # roads
    rects = []
    for name, (u1, v1, u2, v2) in ROADS.items():
        x1, y1 = W(u1, v1)
        x2, y2 = W(u2, v2)
        length = math.hypot(x2 - x1, y2 - y1) + RW * S
        yaw = math.atan2(y2 - y1, x2 - x1)
        add(pose_box((x1 + x2) / 2, (y1 + y2) / 2, 0.01, length, RW * S, 0.02,
                     (0.24, 0.24, 0.26), yaw))
        # rectangle used to skip dashes inside junctions
        rects.append((name, (min(x1, x2) - RW * S / 2, max(x1, x2) + RW * S / 2,
                             min(y1, y2) - RW * S / 2, max(y1, y2) + RW * S / 2)))
    # dashed centre lines
    for name, (u1, v1, u2, v2) in ROADS.items():
        x1, y1 = W(u1, v1)
        x2, y2 = W(u2, v2)
        d = math.hypot(x2 - x1, y2 - y1)
        yaw = math.atan2(y2 - y1, x2 - x1)
        t = 1.0
        while t < d - 0.8:
            px, py = x1 + (x2 - x1) * t / d, y1 + (y2 - y1) * t / d
            # dashes run through corners and across T-junctions; only a side road's dashes stop at the road it meets
            inside_other = False
            for on, (ou1, ov1, ou2, ov2) in ROADS.items():
                if on == name:
                    continue
                r = dict(rects)[on]
                if r[0] < px < r[1] and r[2] < py < r[3]:
                    ends = (W(ou1, ov1), W(ou2, ov2))
                    if min(math.dist((px, py), e) for e in ends) > RW * S:
                        inside_other = True
            if not inside_other:
                add(pose_box(px, py, 0.022, 1.6, 0.18, 0.004, (0.95, 0.95, 0.95), yaw))
            t += 4.0

    # ---- outer road: right turn off the main road, then a gentle S into the straight walled road
    def to_m(pts):
        return [W(u, v) for u, v in pts]

    def strip(pts_m, z, width, h, rgb, skip=None, extra=0.0):
        """chain of thin boxes along a polyline (metres); `skip(px, py)` drops pieces."""
        for a, b in zip(pts_m[:-1], pts_m[1:]):
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if skip and skip(mx, my):
                continue
            add(pose_box(mx, my, z, math.dist(a, b) + extra, width, h, (rgb), math.atan2(b[1] - a[1], b[0] - a[0])))

    def on_main_road(px, py):
        u, v = px / S + U0, V0 - py / S
        return 173 - 1 <= u <= 197 + 1 and v >= 500

    centre_m = to_m(OUTER_CURVE)
    strip(centre_m, 0.01, RW * S, 0.02, (0.24, 0.24, 0.26), extra=0.4)           # asphalt
    acc, nxt = 0.0, 3.0                                                            # centre dashes
    for a, b in zip(centre_m[:-1], centre_m[1:]):
        seg = math.dist(a, b)
        while acc + seg >= nxt:
            f = (nxt - acc) / seg
            px, py = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
            if not on_main_road(px, py):
                add(pose_box(px, py, 0.022, 1.6, 0.18, 0.004, (0.95, 0.95, 0.95), math.atan2(b[1] - a[1], b[0] - a[0])))
            nxt += 4.0
        acc += seg
    for d in (RW / 2 - 0.3 / S, -(RW / 2 - 0.3 / S)):                              # solid edge lines
        strip(to_m(offset_px(OUTER_CURVE, d)), 0.023, 0.15, 0.004, (0.95, 0.95, 0.95), skip=on_main_road, extra=0.05)
    for d in (RW / 2 + 0.12 / S, -(RW / 2 + 0.12 / S)):                            # white-painted kerbs
        strip(to_m(offset_px(OUTER_CURVE, d)), 0.08, 0.25, 0.16, (0.93, 0.93, 0.90), skip=on_main_road, extra=0.05)

    # green island between the road to Gate 2 and the outer road (raised grass), with a pole and a concrete block
    north = [p for p in CURVE_N if p[0] >= 197]
    first = north[0]
    cols = [(197, first[1])] + north
    for a, b in zip(cols[:-1], cols[1:]):
        qa, qb = W(*a), W(*b)
        ta, tb = W(a[0], 523), W(b[0], 523)
        add("Pose { children [ " + quad([(qa[0], qa[1], 0.06), (qb[0], qb[1], 0.06), (tb[0], tb[1], 0.06),
                                          (ta[0], ta[1], 0.06)], (0.33, 0.56, 0.26)) + " ] }")
    px_, py_ = W(*ISLAND_POLE)
    add(f'Solid {{ translation {px_:.2f} {py_:.2f} 0 name "corner light pole" children [ '
        + pose_box(0, 0, 4.0, 0.25, 0.25, 8.0, (0.62, 0.55, 0.42))
        + pose_box(-0.9, 0, 7.8, 1.8, 0.08, 0.08, (0.50, 0.50, 0.52))
        + pose_box(-1.8, 0, 7.7, 0.55, 0.28, 0.16, (0.95, 0.95, 0.85))
        + " ] boundingObject Pose { translation 0 0 4.0 children [ Box { size 0.25 0.25 8.0 } ] } }")
    bx_, by_ = W(*ISLAND_BLOCK)
    add(f'Solid {{ translation {bx_:.2f} {by_:.2f} 0.3 name "concrete block" children [ '
        + f"Shape {{ appearance {pbr((0.72, 0.71, 0.68))} geometry Cylinder {{ height 0.5 radius 0.55 subdivision 16 }} }} ] "
        + "boundingObject Cylinder { height 0.5 radius 0.55 } }")

    # grass on the inside of the turn, between the road edge and the diagonal wall
    (wa, wb) = WALL_DIAG
    def wall_v(u):
        return wa[1] + (wb[1] - wa[1]) * (u - wa[0]) / (wb[0] - wa[0])
    south = [p for p in CURVE_S if wa[0] <= p[0] <= wb[0]]
    for a, b in zip(south[:-1], south[1:]):
        qa, qb = W(*a), W(*b)
        ta, tb = W(a[0], wall_v(a[0])), W(b[0], wall_v(b[0]))
        add("Pose { children [ " + quad([(qa[0], qa[1], 0.008), (qb[0], qb[1], 0.008), (tb[0], tb[1], 0.008),
                                          (ta[0], ta[1], 0.008)], (0.34, 0.55, 0.28)) + " ] }")

    # straight diagonal wall behind the inside of the turn
    pa, pb = W(*wa), W(*wb)
    add(solid_box("wall diagonal", (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, WALL_H / 2,
                  math.dist(pa, pb) + WALL_T, WALL_T, WALL_H, (0.06, 0.06, 0.07),
                  yaw=math.atan2(pb[1] - pa[1], pb[0] - pa[0])))

    # Gate 2 metal fence on a low wall, from the gate post east to the security post (behind the island)
    f1, f2, fv = GATE2_FENCE
    xa_, ya_ = W(f1, fv)
    xb_, _ = W(f2, fv)
    flen = xb_ - xa_
    fx = (xa_ + xb_) / 2
    grey, rail = (0.78, 0.77, 0.74), (0.62, 0.64, 0.66)
    parts = [pose_box(0, 0, 0.3, flen, 0.35, 0.6, grey),
             pose_box(0, 0, 2.2, flen, 0.06, 0.06, rail), pose_box(0, 0, 1.2, flen, 0.05, 0.05, rail)]
    k = 0.0
    while k <= flen:
        parts.append(pose_box(-flen / 2 + k, 0, 1.4, 0.04, 0.04, 1.6, rail))
        k += 0.25
    add(f'Solid {{ translation {fx:.2f} {ya_:.2f} 0 name "gate 2 fence" children [ ' + " ".join(parts)
        + f" ] boundingObject Pose {{ translation 0 0 1.1 children [ Box {{ size {flen:.2f} 0.35 2.2 }} ] }} }}")

    # security post where the walled road starts: white booth, window band, roof slab, board facing the road
    bx, by = W(*SECURITY_POST)
    wcol, glass = (0.96, 0.95, 0.92), (0.20, 0.30, 0.40)
    tex = make_board_texture("security", "SECURITY")
    bw, bd = 2.6, 2.0
    booth = [pose_box(0, 0, 0.55, bw, bd, 1.1, wcol),
             pose_box(0, 0, 1.6, bw - 0.1, bd - 0.1, 1.0, glass),
             pose_box(0, 0, 2.35, bw, bd, 0.5, wcol),
             pose_box(0, 0, 2.7, bw + 0.5, bd + 0.3, 0.2, (0.55, 0.55, 0.58)),
             pose_box(0.7, -bd / 2 - 0.01, 1.05, 0.8, 0.04, 2.1, (0.40, 0.26, 0.15)),
             quad([(-1.0, -bd / 2 - 0.02, 2.15), (1.0, -bd / 2 - 0.02, 2.15), (1.0, -bd / 2 - 0.02, 2.55),
                   (-1.0, -bd / 2 - 0.02, 2.55)], tex=tex, tcs=[(0, 0), (1, 0), (1, 1), (0, 1)], both=False)]
    add(f'Solid {{ translation {bx:.2f} {by:.2f} 0 name "security post" children [ ' + " ".join(booth)
        + f" ] boundingObject Pose {{ translation 0 0 1.4 children [ Box {{ size {bw} {bd} 2.8 }} ] }} }}")

    # solid white edge lines along both sides of every straight road, broken where another road joins
    def joins(px, py, own):
        u, v = px / S + U0, V0 - py / S
        if curve_dist(u, v) < RW / 2 + 1:
            return True
        if in_road_fillet(u, v):
            return True                                             # rounded corner: has its own curved line
        if abs(u - SECURITY_POST[0]) < 7 and abs(v - SECURITY_POST[1]) < 6:
            return True                                             # no edge line under the security post                                             # the curved outer road has its own lines
        return any(n != own and r[0] < px < r[1] and r[2] < py < r[3] for n, r in rects)

    # rounded inside corners: asphalt fill, curved white edge line, white kerb
    for (cu, cv, su, sv, R) in ROAD_FILLETS:
        Cu, Cv = cu + su * R, cv + sv * R

        def arc(r, n=20):
            return [W(Cu - su * r * math.cos(k * math.pi / 2 / n), Cv - sv * r * math.sin(k * math.pi / 2 / n))
                    for k in range(n + 1)]
        poly = [W(cu, cv)] + arc(R)
        add("Pose { children [ " + quad([(x, y, 0.02) for x, y in poly], (0.24, 0.24, 0.26)) + " ] }")
        for rr, z, w, h, col in ((R + 0.3 / S, 0.024, 0.15, 0.004, (0.95, 0.95, 0.95)),
                                 (R - 0.12 / S, 0.08, 0.25, 0.16, (0.93, 0.93, 0.90))):
            a_ = arc(rr)
            for p0, p1 in zip(a_[:-1], a_[1:]):
                add(pose_box((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, z, math.dist(p0, p1) + 0.05, w, h, col,
                             math.atan2(p1[1] - p0[1], p1[0] - p0[0])))

    for name, (u1, v1, u2, v2) in ROADS.items():
        x1, y1 = W(u1, v1)
        x2, y2 = W(u2, v2)
        d = math.hypot(x2 - x1, y2 - y1)
        dx, dy = (x2 - x1) / d, (y2 - y1) / d
        yaw = math.atan2(dy, dx)
        off = RW * S / 2 - 0.3
        for side in (-1, 1):
            nx, ny = -dy * side * off, dx * side * off
            run, t = None, -RW * S / 2
            while t <= d + RW * S / 2 + 0.5:
                px, py = x1 + dx * t + nx, y1 + dy * t + ny
                # draw where the ground just outside this edge is NOT asphalt (outer corners stay lined,
                # openings into other roads stay open)
                qx, qy = px + nx / off * 0.6, py + ny / off * 0.6
                ok = t <= d + RW * S / 2 and not joins(qx, qy, name)
                if ok and run is None:
                    run = t
                if (not ok) and run is not None:
                    a, b = run, t - 0.5
                    if b - a > 0.6:
                        m = (a + b) / 2
                        add(pose_box(x1 + dx * m + nx, y1 + dy * m + ny, 0.022, b - a, 0.15, 0.004,
                                     (0.95, 0.95, 0.95), yaw))
                    run = None
                t += 0.5

    # ---- junction markings: where a road ends on another road (T-junction) paint
    #   * a double dashed give-way line across the side road, just before the junction
    #   * the through road's centre dashes continued across the junction
    #   * a dashed edge line across the mouth of the side road on the through road
    def paint(px, py, sx, sy, yaw=0.0, z=0.023):
        add(pose_box(px, py, z, sx, sy, 0.004, (0.96, 0.96, 0.96), yaw))

    half = RW * S / 2
    road_list = [(n, W(u1, v1), W(u2, v2)) for n, (u1, v1, u2, v2) in ROADS.items()]
    for name, a, b in road_list:
        for end, other_end in ((a, b), (b, a)):
            for oname, oa, ob in road_list:
                if oname == name:
                    continue
                horiz = abs(oa[1] - ob[1]) < 1e-6                       # through road runs east-west?
                if horiz:
                    lo, hi = sorted((oa[0], ob[0]))
                    inside = lo - half <= end[0] <= hi + half and abs(end[1] - oa[1]) <= half + 0.3
                else:
                    lo, hi = sorted((oa[1], ob[1]))
                    inside = lo - half <= end[1] <= hi + half and abs(end[0] - oa[0]) <= half + 0.3
                if not inside:
                    continue
                # L-corner (both roads end here): no T markings
                if min(math.dist(end, oa), math.dist(end, ob)) < 2 * half:
                    continue
                # side-road direction (unit vector from the junction into the side road)
                dx, dy = other_end[0] - end[0], other_end[1] - end[1]
                L = math.hypot(dx, dy)
                dx, dy = dx / L, dy / L
                yaw_side = math.atan2(dy, dx)
                # through-road centre line coordinate and the junction point on it
                jx, jy = (end[0], oa[1]) if horiz else (oa[0], end[1])
                # 1. give-way: two dashed lines across the side road, 0.5 m and 0.9 m outside the through road
                for gap in (0.5, 0.9):
                    gx, gy = jx + dx * (half + gap), jy + dy * (half + gap)
                    t = -half + 0.3
                    while t < half - 0.3:
                        cx_, cy_ = gx - dy * (t + 0.25), gy + dx * (t + 0.25)
                        paint(cx_, cy_, 0.15, 0.5, yaw_side)
                        t += 0.8
                # 2. through-road centre dashes across the junction box
                for k in (-1, 0, 1):
                    if horiz:
                        paint(jx + k * 4.0, jy, 1.6, 0.18)
                    else:
                        paint(jx, jy + k * 4.0, 0.18, 1.6)
                # 3. dashed edge line across the mouth of the side road
                ex, ey = jx + dx * (half - 0.3), jy + dy * (half - 0.3)
                t = -half
                while t < half:
                    mx_, my_ = ex - dy * (t + 0.5), ey + dx * (t + 0.5)
                    if horiz:
                        paint(mx_, my_, 1.0, 0.15)
                    else:
                        paint(mx_, my_, 0.15, 1.0)
                    t += 2.0

    # road signs
    for i, (su, sv, fdeg, kind) in enumerate(ROAD_SIGNS):
        sx_, sy_ = W(su, sv)
        add(road_sign(i, sx_, sy_, fdeg, kind))

    # street lamps along the main road (tall grey poles with an arm over the road, like the video)
    for k, v in enumerate(range(660, 1190, 110)):
        if 880 <= v <= 920:
            continue
        lx, ly = W(201, v)
        add(f'Solid {{ translation {lx:.2f} {ly:.2f} 0 name "street lamp {k}" children [ '
            + pose_box(0, 0, 3.5, 0.15, 0.15, 7.0, (0.55, 0.56, 0.58))
            + pose_box(-0.8, 0, 6.9, 1.6, 0.08, 0.08, (0.55, 0.56, 0.58))
            + pose_box(-1.6, 0, 6.8, 0.5, 0.25, 0.15, (0.95, 0.95, 0.85))
            + " ] boundingObject Pose { translation 0 0 3.5 children [ Box { size 0.15 0.15 7.0 } ] } }")

    # walls and gate posts
    for wi, (u1, v1, u2, v2) in enumerate(WALLS):
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        sx, sy = max(sx, WALL_T), max(sy, WALL_T)
        add(solid_box(f"wall {wi}", x, y, WALL_H / 2, sx, sy, WALL_H, (0.06, 0.06, 0.07)))
        # cap stone along the top
        add(pose_box(x, y, WALL_H + 0.05, sx + 0.1, sy + 0.1, 0.1, (0.18, 0.18, 0.20)))
    # wall art on the campus-side face of the bottom wall
    mu1, mu2, mv = MURAL
    xa, ya = W(mu1, mv)
    xb, _ = W(mu2, mv)
    yface = ya + WALL_T / 2 + 0.01
    n_panels, n_tex = MURAL_INFO
    seg = (xb - xa) / n_panels * MURAL_PER_TEXTURE          # wall length covered by one mural image
    for t in range(n_tex):
        e0 = xa + t * seg                                    # west end of this piece
        e1 = min(xb, e0 + seg)                               # east end
        frac = (e1 - e0) / seg                               # last piece may use only part of its image
        # seen from the campus side, east is on the viewer's left: u runs east -> west so the art is not mirrored
        add("Pose { children [ " + quad([(e1, yface, 0.08), (e0, yface, 0.08), (e0, yface, WALL_H - 0.08), (e1, yface, WALL_H - 0.08)],
            tex=f"textures/wall_mural_{t}.png", tcs=[(0, 0), (frac, 0), (frac, 1), (0, 1)], both=False) + " ] }")

    for gi, (u, v) in enumerate(GATE_POSTS):
        x, y = W(u, v)
        add(solid_box(f"gate post {gi}", x, y, 1.6, 0.8, 0.8, 3.2, (0.93, 0.92, 0.88)))
        add(pose_box(x, y, 3.3, 1.0, 1.0, 0.2, (0.75, 0.74, 0.70)))                     # pillar cap
        # metal gate leaf, swung open inwards (north) against the inside of the pillar
        leaf_len, frame, sheet = 3.0, (0.30, 0.42, 0.58), (0.42, 0.62, 0.82)
        parts = [pose_box(0, leaf_len / 2, 1.2, 0.05, leaf_len, 2.1, sheet),                 # blue sheet
                 pose_box(0, leaf_len / 2, 0.12, 0.09, leaf_len, 0.1, frame),               # frame
                 pose_box(0, leaf_len / 2, 2.27, 0.09, leaf_len, 0.1, frame),
                 pose_box(0, 0.05, 1.2, 0.09, 0.1, 2.3, frame),
                 pose_box(0, leaf_len - 0.05, 1.2, 0.09, 0.1, 2.3, frame)]
        k = 0.3
        while k < leaf_len - 0.2:                                                               # vertical ribs
            parts.append(pose_box(0, k, 1.2, 0.08, 0.04, 2.05, frame))
            k += 0.3
        if gi % 2 == 0:   # left (west) leaf: closed, spanning the west half of the opening
            lx, ly, rot = x + 0.45, y, -1.5708
        else:             # right (east) leaf: swung fully open to the opposite side (outward, south)
            lx, ly, rot = x - 0.45, y - 0.4, 3.1416
        add(f'Solid {{ translation {lx:.2f} {ly:.2f} 0 rotation 0 0 1 {rot} name "gate leaf {gi}" children [ '
            + " ".join(parts) + f" ] boundingObject Pose {{ translation 0 {leaf_len / 2} 1.2 children [ "
            f"Box {{ size 0.06 {leaf_len} 2.2 }} ] }} }}")

    add(main_gate())

    # buildings and flat areas
    for (name, u1, v1, u2, v2, h, rgb) in BUILDINGS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        if name == "Stage":
            add(stage(name, x, y, sx, sy, h, rgb))
        elif h <= 0.1:
            add(flat_area(name, x, y, sx, sy, rgb))
        else:
            style = "house" if name.startswith("Faculty House") else STYLE.get(name, "hostel" if rgb == B else "academic")
            add(detailed_building(name, x, y, sx, sy, h, style))

    # speed bumps
    for bi, (u, v, d) in enumerate(SPEED_BUMPS):
        x, y = W(u, v)
        # gradual hump: the top slice of a big cylinder lying across the road, the rest buried
        R = (BUMP_LEN ** 2 / 4 + BUMP_H ** 2) / (2 * BUMP_H)
        rot = "0 1 0 1.5708" if d == "ns" else "1 0 0 1.5708"   # cylinder axis across the road
        geo = f"Cylinder {{ height {RW * S:.2f} radius {R:.3f} subdivision 400 }}"
        seg = RW * S / BUMP_STRIPES          # alternate black / yellow stripes along the bump
        stripes = " ".join(
            f"Pose {{ translation 0 0 {-RW * S / 2 + seg * (k + 0.5):.3f} children [ Shape {{ appearance "
            f"{pbr((0.05, 0.05, 0.05) if k % 2 else (0.96, 0.78, 0.08))} geometry Cylinder {{ height {seg:.3f} "
            f"radius {R:.3f} subdivision 400 }} }} ] }}" for k in range(BUMP_STRIPES))
        add(f'Solid {{ translation {x:.3f} {y:.3f} {BUMP_H - R:.3f} rotation {rot} name "speed bump {bi}" '
            f"children [ {stripes} ] boundingObject {geo} }}")

    # parked cars
    for ci, c in enumerate(parked_cars()):
        add(car(f"parked car {ci}", c[0], c[1], math.radians(c[2]), c[3], *c[4:]))

    # bushes and trees
    for i, (u, v, *rest) in enumerate(BUSHES):
        x, y = W(u, v)
        sc = rest[0] if rest else 1.0
        g = (0.13 + 0.06 * (i % 3) / 2, 0.38 + 0.08 * (i % 4) / 3, 0.14)          # slightly different greens
        add(f'Solid {{ translation {x:.2f} {y:.2f} {0.45 * sc:.2f} name "bush {i}" children [ Shape {{ '
            f"appearance {pbr(g)} geometry Sphere {{ radius {0.7 * sc:.2f} subdivision 2 }} }} ] "
            f"boundingObject Sphere {{ radius {0.7 * sc:.2f} }} }}")
    for i, (u, v, *rest) in enumerate(TREES):
        x, y = W(u, v)
        sc = rest[0] if rest else 1.0
        g = (0.10 + 0.05 * (i % 3) / 2, 0.40 + 0.10 * (i % 4) / 3, 0.12)
        add(f'Solid {{ translation {x:.2f} {y:.2f} 0 name "tree {i}" children [ '
            f"{pose_box(0, 0, 1.2 * sc, 0.35, 0.35, 2.4 * sc, (0.40, 0.28, 0.18))} "
            f"Pose {{ translation 0 0 {3.4 * sc:.2f} children [ Shape {{ appearance {pbr(g)} "
            f"geometry Sphere {{ radius {1.8 * sc:.2f} subdivision 2 }} }} ] }} "
            f"Pose {{ translation {0.6 * sc:.2f} {0.3 * sc:.2f} {2.8 * sc:.2f} children [ Shape {{ appearance {pbr(g)} "
            f"geometry Sphere {{ radius {1.2 * sc:.2f} subdivision 2 }} }} ] }} ] "
            f"boundingObject Pose {{ translation 0 0 {1.2 * sc:.2f} children [ Box {{ size 0.35 0.35 {2.4 * sc:.2f} }} ] }} }}")

    # checkpoint pads + poles
    for (cid, cname, u, v, rgb) in CHECKPOINTS:
        if not SHOW_CHECKPOINT_MARKERS:
            continue
        x, y = W(u, v)
        add(f'Solid {{ translation {x:.2f} {y:.2f} 0 name "{cid} {cname}" children [ '
            f"{pose_box(0, 0, 0.03, 5, 5, 0.02, rgb)} "
            f"{pose_box(0, 0, 1.6, 0.15, 0.15, 3.2, rgb)} "
            f"{pose_box(0, 0, 3.3, 0.9, 0.9, 0.5, rgb)} ] }}")

    # pedestrians
    for i, (nm, path, spd) in enumerate(PEDESTRIANS):
        x, y = W(*path[0])
        add(f'Pedestrian {{ translation {x:.2f} {y:.2f} 1.27 name "{nm}" '
            f'controllerArgs [ "--trajectory={traj_str(path)}" "--speed={spd}" ] '
            f"shirtColor {0.2 + 0.1 * i:.2f} {0.3:.2f} {0.8 - 0.1 * i:.2f} }}")

    # people standing still (Pedestrian with no controller keeps a standing pose)
    for i, (u, v, fd) in enumerate(STANDING):
        x, y = W(u, v)
        add(f'Pedestrian {{ translation {x:.2f} {y:.2f} 1.27 rotation 0 0 1 {math.radians(fd):.3f} '
            f'name "standing person {i}" controller "<none>" '
            f"shirtColor {0.9 - 0.07 * i:.2f} {0.3 + 0.05 * i:.2f} {0.2 + 0.06 * i:.2f} }}")

    # lane-closing barricades: red/white striped panel on two legs
    for i, (u, v, wpx) in enumerate(ROAD_BLOCKS):
        x, y = W(u, v)
        w_ = wpx * S
        parts = [pose_box(0, 0, 0.75, w_, 0.12, 0.5, (0.95, 0.95, 0.95))]
        for k in range(int(w_ / 0.5)):
            if k % 2 == 0:
                parts.append(pose_box(-w_ / 2 + 0.25 + k * 0.5, -0.065, 0.75, 0.5, 0.01, 0.5, (0.85, 0.1, 0.1)))
        for sx_ in (-1, 1):
            parts.append(pose_box(sx_ * (w_ / 2 - 0.1), 0, 0.5, 0.1, 0.5, 1.0, (0.3, 0.3, 0.3)))
        add(f'Solid {{ translation {x:.2f} {y:.2f} 0 name "road block {i}" children [ ' + " ".join(parts)
            + f" ] boundingObject Pose {{ translation 0 0 0.6 children [ Box {{ size {w_:.2f} 0.4 1.0 }} ] }} }}")

    # cars parked at the road edge
    for i, (u, v, hd) in enumerate(ROAD_CARS):
        x, y = W(u, v)
        add(car(f"road car {i}", x, y, math.radians(hd), CAR_COLOURS[(i + 3) % len(CAR_COLOURS)]))

    # cyclists (kinematic, driven by controllers/cyclist)
    for cy in CYCLISTS:
        add(cyclist_robot(*cy))

    # robot: Niti-Vahan style car at 1/4 of a real car (1.05 x 0.45 m), Ackermann front steering,
    # rear-wheel drive, RGB camera + depth camera on a mast 2 ft (0.61 m) above the body,
    # noisy GPS, IMU and wheel encoders
    rx, ry = W(ROBOT_START[0], ROBOT_START[1])
    yaw = math.radians(ROBOT_START[2])
    WR, WB, TR = 0.13, 0.87, 0.27          # wheel radius, wheelbase, half track (1/3 of a car: 1.4 x 0.58 m)
    BODY_TOP = 0.69
    CAM_Z = BODY_TOP + 0.61                # 2 ft above the body
    CAM_X, CAM_PITCH = 0.40, 0.38          # mast near the front, camera tilted down ~22 deg
    tyre = pbr((0.08, 0.08, 0.08))

    def wheel_solid(name):
        geo = f"Cylinder {{ height 0.08 radius {WR} subdivision 20 }}"
        return (f'Solid {{ name "{name}" children [ Pose {{ rotation 1 0 0 1.5708 children [ Shape {{ appearance {tyre} '
                f"geometry {geo} }} ] }} ] boundingObject Pose {{ rotation 1 0 0 1.5708 children [ {geo} ] }} "
                f"physics Physics {{ density -1 mass 0.6 }} }}")

    def rear_wheel(name, side):
        sol = wheel_solid(name + "_wheel").replace("Solid {", f"Solid {{ translation {-WB / 2} {side * TR} {WR}", 1)
        return (f"HingeJoint {{ jointParameters HingeJointParameters {{ axis 0 1 0 anchor {-WB / 2} {side * TR} {WR} }} "
                f'device [ RotationalMotor {{ name "{name}_motor" maxVelocity 60 maxTorque 8 }} '
                f'PositionSensor {{ name "{name}_encoder" }} ] endPoint {sol} }}')

    def front_wheel(name, side):
        spin = wheel_solid(name + "_wheel")
        return (f"HingeJoint {{ jointParameters HingeJointParameters {{ axis 0 0 1 anchor {WB / 2} {side * TR} {WR} }} "
                f'device [ RotationalMotor {{ name "{name}_steer" minPosition -0.6 maxPosition 0.6 maxTorque 20 }} ] '
                f'endPoint Solid {{ translation {WB / 2} {side * TR} {WR} name "{name}_knuckle" children [ '
                f"HingeJoint {{ jointParameters HingeJointParameters {{ axis 0 1 0 }} endPoint {spin} }} ] "
                f"physics Physics {{ density -1 mass 0.2 }} }} }}")

    body = (pose_box(0, 0, 0.36, 1.40, 0.58, 0.40, (0.95, 0.55, 0.10)) +                    # chassis
            pose_box(-0.10, 0, 0.625, 0.75, 0.52, 0.13, (0.18, 0.20, 0.24)) +               # cabin
            pose_box(CAM_X, 0, (BODY_TOP + CAM_Z) / 2, 0.04, 0.04, CAM_Z - BODY_TOP, (0.3, 0.3, 0.3)) +   # mast
            pose_box(CAM_X, 0, CAM_Z, 0.08, 0.14, 0.06, (0.1, 0.1, 0.1)))                    # sensor head
    # ultrasonic ring (emergency stop): front, front corners, both sides, rear; values in metres (0-3 m)
    SONARS = [("us_front", 0.71, 0.0, 0.0), ("us_front_left", 0.68, 0.24, 0.5), ("us_front_right", 0.68, -0.24, -0.5),
              ("us_left", 0.0, 0.30, 1.5708), ("us_right", 0.0, -0.30, -1.5708), ("us_rear", -0.71, 0.0, 3.1416)]
    sonars = " ".join(f'DistanceSensor {{ translation {sx} {sy} 0.40 rotation 0 0 1 {sa} name "{sn}" type "sonar" '
                      f'aperture 0.25 lookupTable [ 0 0 0, 3 3 0 ] }}' for sn, sx, sy, sa in SONARS)
    sensors = (f'Pose {{ translation {CAM_X + 0.04} 0 {CAM_Z} rotation 0 1 0 {CAM_PITCH} children [ '
               f'Camera {{ name "camera" width 320 height 180 fieldOfView 1.3 }} '
               f'RangeFinder {{ name "depth" width 160 height 90 fieldOfView 1.3 minRange 0.2 maxRange 20 }} ] }} '
               # side-looking depth cameras (front-left / front-right, 60 deg off the nose) for people coming in
               # from the side
               + "".join(f'Pose {{ translation {CAM_X} {sgn * 0.05} {CAM_Z} rotation 0 0 1 {sgn * 1.05:.3f} children [ '
                         f'Pose {{ rotation 0 1 0 {CAM_PITCH} children [ '
                         f'RangeFinder {{ name "depth_{nm}" width 96 height 54 fieldOfView 1.3 minRange 0.2 maxRange 15 }} '
                         f'] }} ] }} ' for nm, sgn in (("left", 1), ("right", -1)))
               + 
               f'GPS {{ translation -0.35 0 0.69 name "gps" accuracy 0.4 children [ '
               f'Pose {{ translation 0 0 0.04 children [ Shape {{ appearance {pbr((0.9, 0.9, 0.9))} geometry '
               f'Cylinder {{ height 0.08 radius 0.05 subdivision 12 }} }} ] }} ] }} InertialUnit {{ name "imu" }} '
               f'Display {{ name "segmentation" width 160 height 90 }} ' + sonars)
    add(f'Robot {{ translation {rx:.2f} {ry:.2f} 0.02 rotation 0 0 1 {yaw:.4f} name "campus_bot" '
        f'controller "campus_drive" supervisor TRUE '
        f'customData "{CAM_X + 0.04} {CAM_Z} {CAM_PITCH} {WB} {TR} {WR}" children [ '
        f"{body} {sensors} "
        f"{rear_wheel('rear_left', 1)} {rear_wheel('rear_right', -1)} "
        f"{front_wheel('front_left', 1)} {front_wheel('front_right', -1)} ] "
        f"boundingObject Pose {{ translation 0 0 0.36 children [ Box {{ size 1.40 0.58 0.40 }} ] }} "
        f"physics Physics {{ density -1 mass 35 centerOfMass [ 0 0 0.18 ] }} }}")

    os.makedirs(os.path.join(HERE, "worlds"), exist_ok=True)
    with open(os.path.join(HERE, "worlds", "campus.wbt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    # route + checkpoints
    route_m = fillet([W(*p) for p in ROUTE_PX])
    cdir = os.path.join(HERE, "controllers", "campus_bot")
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "route.json"), "w") as f:
        json.dump({"closed": True, "points": [[round(a, 3), round(b, 3)] for a, b in route_m]}, f)
    with open(os.path.join(HERE, "checkpoints.json"), "w") as f:
        json.dump([{"id": c[0], "name": c[1], "x": round(W(c[2], c[3])[0], 2),
                    "y": round(W(c[2], c[3])[1], 2)} for c in CHECKPOINTS], f, indent=2)
    return route_m


def preview(route_m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_facecolor(GROUND_RGB)
    for (u1, v1, u2, v2) in GRASS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, color=(0.34, 0.55, 0.28), zorder=1))
    for (u1, v1, u2, v2, wpx) in FOOTPATHS:
        a, b = W(u1, v1), W(u2, v2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=(0.80, 0.76, 0.68), lw=3, zorder=2)
    for (u1, v1, u2, v2, wpx) in LANES:
        a, b = W(u1, v1), W(u2, v2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=(0.24, 0.24, 0.26), lw=3, zorder=2)
    for (cx, cy, yd, rgb, *_) in parked_cars():
        w, h = (4.2, 1.75) if abs(yd) % 180 == 0 else (1.75, 4.2)
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, color=rgb, ec="k", lw=0.4, zorder=9))
    x, y, sx, sy = rect_m(*INTERLOCK)
    ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, color=(0.62, 0.62, 0.65), zorder=1))
    ax.text(x, y, "Open interlocked area (drivable)", ha="center", fontsize=8, color="k")
    for name, (u1, v1, u2, v2) in ROADS.items():
        x1, y1 = W(u1, v1)
        x2, y2 = W(u2, v2)
        ax.plot([x1, x2], [y1, y2], lw=RW * S * 2.3, color=(0.24, 0.24, 0.26), solid_capstyle="butt", zorder=2)
        ax.plot([x1, x2], [y1, y2], lw=0.8, color="w", dashes=(6, 6), zorder=3)
    for (name, u1, v1, u2, v2, h, rgb) in BUILDINGS:
        x, y, sx, sy = rect_m(u1, v1, u2, v2)
        ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, color=rgb, ec="k", lw=0.6, zorder=4))
        ax.text(x, y, f"{name}\n{h:g} m" if h > 0.1 else name, ha="center", va="center", fontsize=5.5, zorder=5)
    for (u1, v1, u2, v2) in WALLS:
        a, b = W(u1, v1), W(u2, v2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="k", lw=1.0, zorder=6)
    for (u, v, d) in SPEED_BUMPS:
        a = W(u, v)
        ax.plot(a[0], a[1], "s", color="gold", ms=4, zorder=7)
    for (u, v, *_) in TREES:
        a = W(u, v)
        ax.plot(a[0], a[1], "o", color=(0.1, 0.4, 0.1), ms=5, zorder=7)
    for (u, v, *_) in BUSHES:
        a = W(u, v)
        ax.plot(a[0], a[1], ".", color=(0.2, 0.6, 0.2), ms=4, zorder=7)
    for (nm, path, spd) in PEDESTRIANS:
        pts = [W(*p) for p in path]
        ax.plot(*zip(*pts), "--", color="m", lw=1.2, zorder=8)
    pts = [W(*p) for p in CYCLIST[1]]
    ax.plot(*zip(*pts), "-", color="c", lw=1.5, zorder=8, label="cyclist")
    ax.plot(*zip(*route_m), "-", color="r", lw=1.6, zorder=9, label="robot demo route")
    for (cid, cname, u, v, rgb) in CHECKPOINTS:
        a = W(u, v)
        ax.plot(a[0], a[1], "*", color=rgb, ms=13, mec="k", zorder=10)
        ax.annotate(f"{cid} {cname}", a, xytext=(6, 6), textcoords="offset points", fontsize=7,
                    weight="bold", zorder=11)
    ax.plot([], [], "m--", label="pedestrian paths")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Campus world (metres, origin = Main Gate, north up). Scale assumed 0.25 m per sketch px.")
    ax.grid(alpha=0.2)
    fig.savefig(os.path.join(HERE, "preview_topdown.png"), dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    r = build()
    preview(r)
    print("wrote worlds/campus.wbt, controllers/campus_bot/route.json, checkpoints.json, preview_topdown.png")
