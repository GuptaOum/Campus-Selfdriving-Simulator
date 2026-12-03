"""Route planner on the campus road graph.

Builds a driving path (world metres, 0.25 m spacing) that keeps to the middle of the left lane, rounds the
corners, keeps to the open half at the two gates, makes a U-turn when the destination is behind, and uses short
spurs to drive between the bottom ring road and the grey open area (main entrance, parking slots).
"""
import heapq
import math

import numpy as np

import campus_map as M

STEP = 0.25
V_STRAIGHT = 20 / 3.6      # 20 km/h on straights
V_TURN = 15 / 3.6          # at most 15 km/h through turns
A_LAT = 4.0                # sideways acceleration allowed in a turn (m/s^2)
CORNER_R = 2.5


def _nodes():
    return {k: np.array(M.W(*p)) for k, p in M.NODES_PX.items()}


NODE = _nodes()
ADJ = {k: [] for k in NODE}
for a, b in M.EDGES:
    d = float(np.linalg.norm(NODE[a] - NODE[b]))
    ADJ[a].append((b, d))
    ADJ[b].append((a, d))
BOTTOM_Y = float(NODE["J1"][1])          # bottom ring centre line y


def project(p, edges=None):
    """nearest road edge to point p -> (edge (a,b), t in [0,1], point, distance)."""
    best = None
    for a, b in (edges or M.EDGES):
        A, B = NODE[a], NODE[b]
        ab = B - A
        t = float(np.clip(np.dot(p - A, ab) / np.dot(ab, ab), 0, 1))
        q = A + t * ab
        d = float(np.linalg.norm(p - q))
        if best is None or d < best[3]:
            best = ((a, b), t, q, d)
    return best


def dijkstra(src_costs):
    """src_costs: {node: initial cost}. Returns (dist, prev)."""
    dist = {k: math.inf for k in NODE}
    prev = {}
    pq = []
    for n, c in src_costs.items():
        dist[n] = c
        heapq.heappush(pq, (c, n))
    while pq:
        c, n = heapq.heappop(pq)
        if c > dist[n]:
            continue
        for m, w in ADJ[n]:
            if c + w < dist[m]:
                dist[m] = c + w
                prev[m] = n
                heapq.heappush(pq, (dist[m], m))
    return dist, prev


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _left(d):
    return np.array([-d[1], d[0]])


def road_centre_route(p_start, heading, p_goal_road, start_free):
    """centre-line vertices from p_start (on a road) to p_goal_road (on a road).
    heading: unit vector of travel at the start (ignored when start_free). Returns (vertices, uturn_needed)."""
    (sa, sb), st, sq, _ = project(p_start)
    (ga, gb), gt, gq, _ = project(p_goal_road)
    A, B = NODE[sa], NODE[sb]
    to_b = _unit(B - A)
    UTURN = 15.0
    options = []
    # leave towards b or towards a
    for exit_node, direction in ((sb, to_b), (sa, -to_b)):
        cost0 = float(np.linalg.norm(NODE[exit_node] - sq))
        u = (not start_free) and float(np.dot(direction, heading)) < 0
        options.append((exit_node, cost0 + (UTURN if u else 0), u, direction))
    best = None
    # same edge, goal straight ahead (or behind -> U-turn)
    if {sa, sb} == {ga, gb}:
        dvec = gq - sq
        if np.linalg.norm(dvec) > 0.5:
            dirn = _unit(dvec)
            u = (not start_free) and float(np.dot(dirn, heading)) < 0
            best = (float(np.linalg.norm(dvec)) + (UTURN if u else 0), [sq, gq], u)
    for exit_node, c0, u, _ in options:
        dist, prev = dijkstra({exit_node: c0})
        for end_node in (ga, gb):
            if dist[end_node] == math.inf:
                continue
            c = dist[end_node] + float(np.linalg.norm(NODE[end_node] - gq))
            if best is None or c < best[0]:
                chain = [end_node]
                while chain[-1] != exit_node:
                    chain.append(prev[chain[-1]])
                chain.reverse()
                verts = [sq] + [NODE[n] for n in chain] + [gq]
                best = (c, verts, u)
    _, verts, u = best
    # drop duplicate vertices
    out = [verts[0]]
    for v in verts[1:]:
        if np.linalg.norm(v - out[-1]) > 0.3:
            out.append(v)
    return out, u


def offset_vertices(verts):
    """shift a centre-line polyline LANE_OFFSET to the left of the direction of travel (corners: line intersection)."""
    n = len(verts)
    dirs = [_unit(verts[i + 1] - verts[i]) for i in range(n - 1)]
    out = [verts[0] + M.LANE_OFFSET * _left(dirs[0])]
    for i in range(1, n - 1):
        d0, d1 = dirs[i - 1], dirs[i]
        p0 = verts[i] + M.LANE_OFFSET * _left(d0)
        p1 = verts[i] + M.LANE_OFFSET * _left(d1)
        cross = d0[0] * d1[1] - d0[1] * d1[0]
        if abs(cross) < 1e-6:
            if np.dot(d0, d1) > 0:
                out.append(p0)
            else:
                out += [p0, p1]
            continue
        t = ((p1 - p0)[0] * d1[1] - (p1 - p0)[1] * d1[0]) / cross
        out.append(p0 + t * d0)
    out.append(verts[-1] + M.LANE_OFFSET * _left(dirs[-1]))
    return out


LEFT_TURN_R, RIGHT_TURN_R = 3.0, 5.5   # keep-left traffic: left turns hug the kerb, right turns swing wide


def collapse_jogs(verts, short=8.0, lead=5.0):
    """two opposite 90-degree turns close together (e.g. the 5 m step at Gate 2) become one smooth S."""
    v = [np.array(p) for p in verts]
    i = 1
    while i < len(v) - 2:
        d0, d1, d2 = _unit(v[i] - v[i - 1]), _unit(v[i + 1] - v[i]), _unit(v[i + 2] - v[i + 1])
        c1 = d0[0] * d1[1] - d0[1] * d1[0]
        c2 = d1[0] * d2[1] - d1[1] * d2[0]
        if np.linalg.norm(v[i + 1] - v[i]) < short and c1 * c2 < -0.5:
            l0 = min(lead, np.linalg.norm(v[i] - v[i - 1]) * 0.6)
            l2 = min(lead, np.linalg.norm(v[i + 2] - v[i + 1]) * 0.6)
            v[i:i + 2] = [v[i] - d0 * l0, v[i + 1] + d2 * l2]
            i += 2
        else:
            i += 1
    return v


def fillet_densify(verts, radius=CORNER_R):
    verts = collapse_jogs(verts)
    pts = [np.array(verts[0])]
    for a, v, b in zip(verts[:-2], verts[1:-1], verts[2:]):
        da, db = np.linalg.norm(a - v), np.linalg.norm(b - v)
        d0, d1 = _unit(v - a), _unit(b - v)
        turn = d0[0] * d1[1] - d0[1] * d1[0]
        r = min(LEFT_TURN_R if turn > 0 else RIGHT_TURN_R, da / 2, db / 2)
        p1 = v + (a - v) * r / max(da, 1e-9)
        p2 = v + (b - v) * r / max(db, 1e-9)
        pts += _line(pts[-1], p1)
        for k in range(1, 9):
            t = k / 8
            pts.append((1 - t) ** 2 * p1 + 2 * (1 - t) * t * v + t * t * p2)
    pts += _line(pts[-1], np.array(verts[-1]))
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) > 0.05:
            out.append(p)
    return np.array(out)


def _line(a, b):
    d = np.linalg.norm(b - a)
    n = max(1, int(d / STEP))
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def uturn_arc(p, d):
    """U-turn to the right (keep-left traffic): half circle into the opposite lane."""
    right = -_left(d)
    r = M.LANE_OFFSET
    c = p + right * r
    a0 = math.atan2(p[1] - c[1], p[0] - c[0])
    pts = []
    for k in range(1, 25):
        a = a0 - math.pi * k / 24            # clockwise
        pts.append(c + r * np.array([math.cos(a), math.sin(a)]))
    return pts


def apply_gates(path):
    """inside a gate zone drive at the gate's open-half x (smoothly blended in and out)."""
    out = path.copy()
    for gy, gx, zone in M.GATES:
        dy = np.abs(out[:, 1] - gy)
        on_main = np.abs(out[:, 0] - NODE["MG"][0]) < M.ROAD_HALF + 0.5
        w = np.clip((zone - dy) / 9.0, 0, 1) * on_main
        out[:, 0] = out[:, 0] * (1 - w) + gx * w
    return out


def gps_goal(goal):
    """a GPS goal is a dict {"x": .., "y": ..} (world metres, as the bot's GPS reads them)."""
    return isinstance(goal, dict)


def snap_to_road(x, y):
    """nearest point in the middle of a black road (centre line) to a GPS point."""
    return project(np.array([x, y]))


def goal_label(goal):
    if gps_goal(goal):
        return goal.get("name") or f"GPS point ({goal['x']:.1f}, {goal['y']:.1f})"
    return (M.SLOTS.get(goal) or M.DESTINATIONS[goal])["label"]


def spot_point(name):
    if gps_goal(name):
        return snap_to_road(name["x"], name["y"])[2]
    if name in M.SLOTS:
        return np.array(M.W(*M.SLOTS[name]["px"]))
    return np.array(M.W(*M.DESTINATIONS[name]["px"]))


def is_open(name):
    if gps_goal(name):
        return False
    return name in M.SLOTS or M.DESTINATIONS.get(name, {}).get("kind") == "open"


def plan_leg(pose_xy, yaw, start_spot, goal):
    """Plan from the current pose to `goal` (destination or slot name).
    start_spot: name of the open-area spot the bot is parked at (or None if on a road).
    Returns dict(path Nx2, vmax N, merge_idx list, label)."""
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    p = np.array(pose_xy)
    goal_pt = spot_point(goal)
    goal_open = is_open(goal)
    edge_ring = [M.SPUR_ROAD]

    # ---- road part
    if start_spot:
        sp = spot_point(start_spot)
        road_start = project(sp, edge_ring)[2]
    else:
        road_start = p
    road_goal = project(goal_pt, edge_ring)[2] if goal_open else project(goal_pt)[2]
    verts, uturn = road_centre_route(road_start, heading, road_goal, start_free=bool(start_spot))
    lane = offset_vertices(verts) if len(verts) >= 2 else verts

    pieces, merge_pts = [], []
    # ---- start spur (open area -> road): nose-out, merge point at the road edge
    if start_spot:
        edge_y = BOTTOM_Y + M.ROAD_HALF + 1.2
        merge = np.array([sp[0], edge_y])
        first_dir = _unit(np.array(lane[1]) - np.array(lane[0]))
        join = np.array(lane[0]) + first_dir * 2.5
        verts_all = [sp, merge, join] + list(lane[1:])
        merge_pts.append(merge)
    else:
        verts_all = list(lane)
        if uturn:
            first_dir = _unit(np.array(lane[1]) - np.array(lane[0]))
            # we are heading the other way: U-turn from our current lane into the lane of travel
            arc = uturn_arc(p, heading)
            pieces.append(np.array([p] + arc))
            verts_all = [arc[-1] + first_dir * 0.5] + list(lane[1:])
        else:
            verts_all = [p] + list(lane[1:])
    # ---- goal spur (road -> open area): leave the lane 2.5 m before, drive in nose-first
    if goal_open:
        last_dir = _unit(np.array(lane[-1]) - np.array(lane[-2]))
        verts_all[-1] = np.array(lane[-1]) - last_dir * 2.5
        verts_all += [np.array([goal_pt[0], BOTTOM_Y + M.ROAD_HALF + 1.2]), goal_pt]
    pieces.append(fillet_densify(verts_all))
    path = np.vstack(pieces)
    path = apply_gates(path)

    # ---- speed limits along the path
    n = len(path)
    vmax = np.full(n, V_STRAIGHT)
    for i in range(n):
        a, b = path[max(0, i - 6)], path[min(n - 1, i + 6)]
        c = path[i]
        h0 = math.atan2(c[1] - a[1], c[0] - a[0]) if np.linalg.norm(c - a) > 0.1 else None
        h1 = math.atan2(b[1] - c[1], b[0] - c[0]) if np.linalg.norm(b - c) > 0.1 else None
        if h0 is not None and h1 is not None:
            dh = abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
            ds = np.linalg.norm(b - a)
            k = dh / max(ds, 0.1)
            if k > 0.05:
                vmax[i] = min(vmax[i], V_TURN, max(1.0, math.sqrt(A_LAT / k)))
        if 50.0 < c[0] < 157.0 and BOTTOM_Y + M.ROAD_HALF - 0.2 < c[1] < 197.0:   # the grey open area only
            vmax[i] = min(vmax[i], 1.2)            # grey open area: slow (people walk here)
        for gy, gx, zone in M.GATES:
            if abs(c[1] - gy) < 5 and abs(c[0] - NODE["MG"][0]) < 4:
                vmax[i] = min(vmax[i], 2.0)            # through a gate
    merge_idx = [int(np.argmin(np.linalg.norm(path - m, axis=1))) for m in merge_pts]
    label = goal_label(goal)
    return {"path": path, "vmax": vmax, "merge_idx": merge_idx, "label": label, "goal": goal}
