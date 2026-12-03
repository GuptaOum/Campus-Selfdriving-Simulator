"""Campus self-driving bot (Niti-Vahan style) for the AITD campus world.

Drives a quarter-scale Ackermann car around the campus on its own:
  * keeps to the middle of the left lane of the black roads, keeps to the open half of each gate
  * slows down for the speed breaker it sees with the camera
  * stops for anything on its path that the depth camera sees (people walking, the cyclist, cars), waits
    until it is clear, then carries on
  * leaves a parking slot in the grey open area, waits for a clear road before joining it,
    visits each destination of the mission, and parks itself at the end

Localisation: wheel encoders + IMU heading, pulled towards a noisy GPS, and corrected sideways by the
lane markings the camera sees (matched against the map). Ground truth from the simulator is used ONLY
for the safety log, never for driving.

Mission: mission.json next to this file.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from controller import Supervisor

import campus_map as M
import planner as P
from tracker import Tracker
from vision import Vision

HERE = os.path.dirname(os.path.abspath(__file__))
STEP_MS = 32
PAUSE_AT_STOP = 4.0
CRUISE = 5.0                                      # 18 km/h on the straights
DECEL = 3.0                                       # braking (m/s^2)
STOP_ZONE_LAT = 0.7                              # anything this close to the path ahead -> stop
SLOW_ZONE_LAT, SLOW_ZONE_AHEAD = 1.1, 12.0       # -> slow down
BOT_HALF_W = 0.29
V_MIN = 5 / 3.6                                   # slowest the bot drives when it is not stopping (5 km/h)
US_STOP, US_SIDE = 1.0, 0.35                      # ultrasonic emergency stop (front) / side clearance (m)


def stop_zone(v):
    """distance ahead that must be clear: reaction 0.3 s + braking + 2 m margin."""
    return 2.0 + 0.3 * v + v * v / (2 * DECEL)
CLEAR_FOR = 1.0                                   # path must stay clear this long before moving again


def log(msg, t):
    line = f"[bot {t:7.1f}s] {msg}"
    print(line, flush=True)
    with open(os.path.join(HERE, "bot_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + chr(10))


class Bot:
    def __init__(self):
        self.r = Supervisor()
        self.dt = STEP_MS / 1000.0
        cam_x, cam_z, pitch, wb, tr, wr = map(float, self.r.getSelf().getField("customData").getSFString().split())
        self.WB, self.TR, self.WR = wb, tr, wr
        g = self.r.getDevice
        self.cam, self.depth = g("camera"), g("depth")
        self.cam.enable(STEP_MS * 2)
        self.depth.enable(STEP_MS * 2)
        self.gps, self.imu = g("gps"), g("imu")
        self.us = {n: g(n) for n in ("us_front", "us_front_left", "us_front_right", "us_left", "us_right", "us_rear")}
        for d in self.us.values():
            d.enable(STEP_MS)
        self.disp = g("segmentation")
        self.side = []
        for nm, yw in (("depth_left", 1.05), ("depth_right", -1.05)):
            d = g(nm)
            if d:
                d.enable(STEP_MS * 2)
                self.side.append((d, None, yw))
        self.gps.enable(STEP_MS)
        self.imu.enable(STEP_MS)
        self.rear = [g("rear_left_motor"), g("rear_right_motor")]
        self.enc = [g("rear_left_encoder"), g("rear_right_encoder")]
        self.steer = [g("front_left_steer"), g("front_right_steer")]
        for m in self.rear:
            m.setPosition(float("inf"))
            m.setVelocity(0)
        for e in self.enc:
            e.enable(STEP_MS)
        self.vis = Vision(self.cam.getWidth(), self.cam.getHeight(), self.cam.getFov(),
                          self.depth.getWidth(), self.depth.getHeight(), self.depth.getFov(), cam_x, cam_z, pitch)
        self.side = [(d, Vision(d.getWidth(), d.getHeight(), d.getFov(), d.getWidth(), d.getHeight(), d.getFov(),
                                cam_x - 0.04, cam_z, pitch, yaw=yw), yw) for d, _, yw in self.side]
        # ground truth, for the safety log only
        self.me = self.r.getSelf()
        root = self.r.getRoot().getField("children")
        self.people = []
        for i in range(root.getCount()):
            n = root.getMFNode(i)
            name_f = n.getField("name")
            name = name_f.getSFString() if name_f else ""
            if n.getTypeName() == "Pedestrian" or name.startswith("cyclist"):
                self.people.append((name or n.getTypeName(), n))
        self.min_person = (math.inf, "")
        self.v = 0.0
        self.odo = 0.0
        self.bump_until = -1.0
        self.last_enc = None

    # ---------------------------------------------------------------- sensing
    def step(self):
        return self.r.step(STEP_MS) != -1

    def time(self):
        return self.r.getTime()

    def init_pose(self):
        xs = []
        for _ in range(15):
            self.step()
            xs.append(self.gps.getValues()[:2])
        self.x, self.y = np.mean(xs, axis=0)
        self.yaw = self.imu.getRollPitchYaw()[2]
        self.last_enc = [e.getValue() for e in self.enc]

    def update_pose(self):
        enc = [e.getValue() for e in self.enc]
        ds = (sum(enc) - sum(self.last_enc)) / 2 * self.WR
        self.last_enc = enc
        self.yaw = self.imu.getRollPitchYaw()[2]
        self.x += ds * math.cos(self.yaw)
        self.y += ds * math.sin(self.yaw)
        self.odo += ds
        self.v_meas = ds / self.dt
        gx, gy = self.gps.getValues()[:2]
        if math.isfinite(gx):
            a = 0.02
            self.x += a * (gx - self.x)
            self.y += a * (gy - self.y)

    def to_world(self, pts):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.x + c * pts[:, 0] - s * pts[:, 1], self.y + s * pts[:, 0] + c * pts[:, 1]], axis=1)

    def lane_correction(self, lane_pts):
        """match the white markings seen to the map's lane lines and nudge the pose sideways."""
        if len(lane_pts) < 40:
            return None
        (a, b), t, q, dist = P.project(np.array([self.x, self.y]))
        A, B = P.NODE[a], P.NODE[b]
        L = np.linalg.norm(B - A)
        if dist > 3.5 or t * L < 7 or (1 - t) * L < 7:
            return None                       # off the road or in a junction: no clean lines
        d = (B - A) / L
        nrm = np.array([-d[1], d[0]])
        w = self.to_world(lane_pts)
        along = (w - A) @ d
        off = (w - A) @ nrm
        keep = (along > 5) & (along < L - 5)
        off = off[keep]
        if off.size < 30:
            return None
        marks = np.array([-M.ROAD_HALF + 0.3, 0.0, M.ROAD_HALF - 0.3])
        res = off[:, None] - marks[None, :]
        best = res[np.arange(len(res)), np.argmin(np.abs(res), axis=1)]
        best = best[np.abs(best) < 0.7]
        if best.size < 25:
            return None
        r = float(np.median(best))
        self.x -= 0.3 * r * nrm[0]
        self.y -= 0.3 * r * nrm[1]
        return r

    def safety_log(self):
        p = self.me.getPosition()
        for name, n in self.people:
            q = n.getPosition()
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            if d < self.min_person[0]:
                self.min_person = (d, name)
        return p

    # ---------------------------------------------------------------- actuation
    def drive(self, v, delta):
        delta = float(np.clip(delta, -0.55, 0.55))
        if abs(delta) < 1e-4:
            dl = dr = 0.0
        else:
            tan_d = math.tan(delta)
            dl = math.atan(self.WB * tan_d / (self.WB - self.TR * tan_d))
            dr = math.atan(self.WB * tan_d / (self.WB + self.TR * tan_d))
        self.steer[0].setPosition(dl)
        self.steer[1].setPosition(dr)
        k = self.TR * math.tan(delta) / self.WB
        self.rear[0].setVelocity(v * (1 - k) / self.WR)
        self.rear[1].setVelocity(v * (1 + k) / self.WR)


def follow(bot, leg, writer, wait_merge=True, writer_file=None):
    """drive one leg of the mission. Returns True when the goal is reached."""
    path0, vmax = leg["path"], leg["vmax"]
    tang = np.gradient(path0, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)          # left normal of the path
    off = np.zeros(len(path0))                                 # lateral shift, + = left
    path = path0.copy()
    passing = None                                             # (object centre, idx where the pass ends)
    blocked_since, blocked_c = None, None
    trk = Tracker()
    yield_until = -1.0
    yield_gap = 99.0
    seg = np.linalg.norm(np.diff(path0, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    idx = 0
    merges = list(leg["merge_idx"])
    clear_since = None
    stopped_for = None
    state = "drive"
    last_log = -1.0
    frame = 0
    hazards = []
    bump_d = None
    off_road = None
    prev_stop = False
    t_leg = bot.time()
    while bot.step():
        t = bot.time()
        bot.update_pose()
        frame += 1
        pos = np.array([bot.x, bot.y])
        lo, hi = idx, min(len(path), idx + 60)
        idx = lo + int(np.argmin(np.linalg.norm(path[lo:hi] - pos, axis=1)))
        remaining = total - cum[idx]

        # ---- vision (every other control step)
        if frame % 2 == 0:
            w, h = bot.cam.getWidth(), bot.cam.getHeight()
            img = np.frombuffer(bot.cam.getImage(), np.uint8).reshape(h, w, 4)
            dimg_lane = np.array(bot.depth.getRangeImage(), np.float32).reshape(bot.depth.getHeight(), bot.depth.getWidth())
            bot.lane_correction(bot.vis.lane_points(img, dimg_lane))
            bump_d = bot.vis.speed_breaker(img)
            dimg = np.array(bot.depth.getRangeImage(), np.float32)
            drivable, seg_vis = bot.vis.segment(img)
            if bot.disp:
                ref = bot.disp.imageNew(np.ascontiguousarray(seg_vis[::2, ::2]).tobytes(), bot.disp.RGB, 160, 90)
                bot.disp.imagePaste(ref, 0, 0, False)
                bot.disp.imageDelete(ref)
            nd = bot.vis.non_drivable_points(drivable)
            off_road = None
            if len(nd):
                ndw = bot.to_world(nd[::3])
                e_end = int(np.searchsorted(cum, cum[idx] + 5.0))
                near = path[idx:max(idx + 2, e_end)][::2]
                near_s = cum[idx:max(idx + 2, e_end)][::2] - cum[idx]
                dm = np.linalg.norm(ndw[:, None, :] - near[None, :, :], axis=2)
                hit = dm < 0.3
                if hit.sum() > 12:
                    off_road = float(near_s[np.where(hit)[1]].min())
            dimg = dimg.reshape(bot.depth.getHeight(), bot.depth.getWidth())
            if frame == 40 and os.path.exists(os.path.join(HERE, "dump_depth")):
                np.save(os.path.join(HERE, "depth_frame.npy"), dimg)
                bot.r.simulationQuit(0)
            rpy = bot.imu.getRollPitchYaw()
            obs = bot.vis.obstacle_points(dimg, rpy[0], rpy[1])
            for dev, sv, _ in bot.side:                      # front-left / front-right depth cameras
                simg = np.array(dev.getRangeImage(), np.float32).reshape(dev.getHeight(), dev.getWidth())
                sp = sv.obstacle_points(simg, rpy[0], rpy[1])
                if len(sp):
                    sp[:, 3] = 0.0                           # row cue is for the front camera only
                    obs = np.vstack([obs, sp]) if len(obs) else sp
            hazards = []
            if len(obs):
                wpts = np.column_stack([bot.to_world(obs[:, :2]), obs[:, 2], obs[:, 3]])
                ahead_end = int(np.searchsorted(cum, cum[idx] + SLOW_ZONE_AHEAD + 2))
                ahead = path[idx:max(idx + 2, ahead_end)][::2]
                ahead_s = cum[idx:max(idx + 2, ahead_end)][::2] - cum[idx]
                objs_all = Vision.classify(wpts)
                trk.update(objs_all, t)
                for o in objs_all:
                    dm = np.linalg.norm(o["points"][:, None, :] - ahead[None, :, :], axis=2)
                    j = np.unravel_index(np.argmin(dm), dm.shape)
                    lat, s_al = float(dm[j]), float(ahead_s[j[1]])
                    if lat < SLOW_ZONE_LAT and s_al < SLOW_ZONE_AHEAD:
                        jj = np.argmin(dm, axis=1)                         # nearest path point of each obstacle point
                        ai = idx + 2 * jj
                        ai = np.minimum(ai, len(path) - 1)
                        sl = np.einsum("ij,ij->i", o["points"] - path[ai], nrm[ai])
                        hazards.append((lat, s_al, o["label"], float(sl.min()), float(sl.max()),
                                        float(ahead_s[jj].max()), o["centre"]))
                        if lat < STOP_ZONE_LAT and os.path.exists(os.path.join(HERE, "debug_hazards")):
                            tp = bot.me.getPosition()
                            log(f"   hz {o['label']} at world ({o['centre'][0]:.1f},{o['centre'][1]:.1f}) n={len(o['points'])} "
                                f"top={o['top']:.2f} lat={lat:.2f} s={s_al:.1f} | bot true ({tp[0]:.1f},{tp[1]:.1f}) "
                                f"v={bot.v:.1f} pitch={math.degrees(rpy[1]):.1f}", t)
        if bump_d is not None and bump_d < 9.0:
            bot.bump_until = max(bot.bump_until, bot.odo + bump_d + 2.0)

        # ---- speed decision
        j_end = int(np.searchsorted(cum, cum[idx] + 2.0))
        v_t = float(vmax[idx:max(idx + 1, j_end)].min())
        v_t = min(v_t, math.sqrt(max(0.0, 2 * 1.5 * (remaining - 0.1))))
        reason = ""
        # moving objects: predict whether they reach our route; yield to anything crossing or coming at us
        if frame % 2 == 0:
            hd = np.array([math.cos(bot.yaw), math.sin(bot.yaw)])
            for tr in trk.tracks:
                kind = Tracker.classify(tr, (bot.x, bot.y), hd)
                if kind != tr.kind and kind != "static" and tr.logged != kind:
                    log(f"track #{tr.id} {tr.label}: {kind} at {np.linalg.norm(tr.v) * 3.6:.0f} km/h, "
                        f"{np.linalg.norm(tr.c - [bot.x, bot.y]):.1f} m away", t)
                    tr.logged = kind
                tr.kind = kind
                if kind in ("crossing", "approaching") and np.linalg.norm(tr.c - [bot.x, bot.y]) < 12:
                    c = Tracker.conflict(tr, path, cum, idx, bot.v)
                    # image-row cue: the lower its feet are in the image, the closer it is
                    lat_r = float(np.min(np.linalg.norm(path[idx:idx + 40] - tr.c, axis=1)))
                    near_row = tr.row > 0.80 * bot.depth.getHeight() and lat_r < 2.0
                    if c is not None or near_row:
                        tau, s_c = c if c is not None else (0.5, 2.0)
                        if yield_until < t:
                            log(f"YIELD: {tr.label} {kind} - predicted on our route in {tau:.1f} s "
                                f"({s_c:.1f} m ahead){' [low in the image: close]' if near_row else ''}", t)
                        yield_until = t + 1.2
                        yield_gap = s_c
        for tr in trk.tracks:
            if tr.kind == "approaching" and np.linalg.norm(tr.c - [bot.x, bot.y]) < 15:
                lat_a = float(np.min(np.linalg.norm(path[idx:idx + 60] - tr.c, axis=1)))
                if lat_a < 3.0:
                    v_t = min(v_t, V_MIN if np.linalg.norm(tr.c - [bot.x, bot.y]) < 9 else 2.5)
                    reason = reason or f"{tr.label} approaching - slowing"
        if t < yield_until:
            v_t = min(v_t, max(0.0, 1.0 * (yield_gap - 2.5)))
            reason = reason or "yielding to a moving road user"
        # ultrasonic emergency stop / side clearance
        us = {n: d.getValue() for n, d in bot.us.items()}
        front_us = min(us["us_front"], us["us_front_left"], us["us_front_right"])
        if front_us < US_STOP and remaining > 1.0:
            v_t = 0.0
            reason = f"ULTRASONIC E-STOP ({front_us:.2f} m)"
            if stopped_for is None:
                stopped_for = "something very close in front (ultrasonic)"
                log(f"EMERGENCY STOP: ultrasonic sees an object {front_us:.2f} m in front", t)
        elif min(us["us_left"], us["us_right"]) < US_SIDE:
            v_t = min(v_t, 0.5)
            reason = "too close at the side (ultrasonic)"
        # drivable-area segmentation: never drive onto ground that is not road / paving
        if off_road is not None and off_road < 4.0:
            v_t = min(v_t, 0.0 if off_road < 2.5 else 1.0)
            reason = reason or f"path leaves the drivable area {off_road:.1f} m ahead"
        if bot.odo < bot.bump_until:
            v_t = min(v_t, 1.2)
            reason = "speed breaker"
        if passing is not None:
            # the thing we are curving around is not a reason to stop (the pass geometry clears it; the
            # ultrasonic ring still guards against real contact)
            hazards = [q for q in hazards if np.linalg.norm(q[6] - passing[0]) > 3.0]
        in_lane = [h_ for h_ in hazards if h_[0] < STOP_ZONE_LAT]
        # a parked car (or anything that stays put) blocking the lane: after a short wait, pass it on the
        # right through the other lane when that lane is clear
        can_plan = in_lane and frame % 2 == 0 and (
            passing is None or all(np.linalg.norm(q[6] - passing[0]) > 3.0 for q in in_lane))
        if can_plan:
            h0 = min(in_lane, key=lambda q: q[1])
            still = any(np.linalg.norm(tr.c - h0[6]) < 1.5 and tr.kind == "static" and tr.seen >= 8
                        for tr in trk.tracks)
            if blocked_c is None or np.linalg.norm(h0[6] - blocked_c) > 0.8:
                blocked_since, blocked_c = t, h0[6]
            elif still and h0[1] < 16 and (
                    (h0[2] == "vehicle" and t - blocked_since > 0.5)
                    or (h0[2] == "obstacle" and t - blocked_since > 1.5)
                    or (h0[2] == "pedestrian" and t - blocked_since > 2.0)   # someone standing still: go round
                    or t - blocked_since > 3.0):
                clear_gap = 1.2 if h0[2] == "pedestrian" else 0.8
                ci = min(len(path) - 1, idx + int(np.argmin(np.linalg.norm(path[idx:idx + 80] - h0[6], axis=1))))
                lo, hi = h0[3], h0[4]
                if h0[2] in ("vehicle", "obstacle"):
                    lc = float(np.dot(h0[6] - path[ci], nrm[ci]))   # only its back is visible: whole car width
                    lo, hi = min(lo, lc - 0.95), max(hi, lc + 0.95)
                lo0, hi0 = lo + off[ci], hi + off[ci]                # relative to the lane centre line
                m_ = BOT_HALF_W + clear_gap
                right_lim = -(M.LANE_OFFSET + M.ROAD_HALF - 0.45)    # far edge of the other lane
                left_lim = M.ROAD_HALF - M.LANE_OFFSET - 0.45        # our own road edge
                length = 4.6 if h0[2] == "vehicle" else 1.0
                s_start, s1 = cum[idx], cum[idx] + max(h0[5], h0[1] + length) + 1.5
                cands = [c_ for c_ in (lo0 - m_, hi0 + m_, 0.0)
                         if right_lim <= c_ <= left_lim and (c_ + m_ <= lo0 or c_ - m_ >= hi0)]
                stuck_long = bot.v < 0.05 and t - blocked_since > 6.0     # deadlock breaker

                def corridor_free(c_):
                    for q in hazards:
                        if q is h0 or q[1] > (s1 - s_start) + 8.0:
                            continue
                        qi = min(len(path) - 1, idx + int(np.argmin(np.linalg.norm(path[idx:idx + 160] - q[6], axis=1))))
                        if q[3] + off[qi] - 0.9 < c_ < q[4] + off[qi] + 0.9:
                            return False
                    return True
                cands = sorted(cands, key=abs)
                pick = next((c_ for c_ in cands if corridor_free(c_)), cands[0] if (cands and stuck_long) else None)
                if pick is not None:
                    cur = float(off[idx])
                    ramp = max(3.0, h0[1] - 1.5)
                    k_end = int(np.searchsorted(cum, s1 + 6.0))
                    sl = cum - s_start
                    p_in = np.clip(sl / ramp, 0, 1)
                    p_out = np.clip((s1 + 6.0 - cum) / 6.0, 0, 1)
                    new_off = (cur + (pick - cur) * p_in) * p_out
                    new_off[cum < s_start] = off[cum < s_start]
                    off = new_off
                    path = path0 + off[:, None] * nrm
                    passing = (h0[6], k_end)
                    side_txt = "right" if pick < cur else "left"
                    log(f"PASSING the {h0[2]} {h0[1]:.0f} m ahead: curving {abs(pick - cur):.1f} m {side_txt} "
                        f"around it (lanes checked clear)", t)
                    stopped_for = None
                    in_lane = [q for q in in_lane if q is not h0]
                    hazards = [q for q in hazards if q is not h0]
        if passing is not None and idx >= passing[1]:
            log("passed, back in the lane", t)
            passing = None
            off[:] = 0
            path = path0.copy()
            blocked_c = None
        stop_now = [h_ for h_ in in_lane if h_[1] < stop_zone(bot.v)]
        stop_h = stop_now if (stop_now and prev_stop) else []
        if frame % 2 == 0:
            prev_stop = bool(stop_now)
        # something in our lane further ahead (e.g. the cyclist riding the same way): follow, keep a gap
        for h_ in in_lane:
            if all(h_ is not q for q in stop_h):
                v_t = min(v_t, max(0.0, 1.0 * (h_[1] - 3.0)))
                reason = reason or f"following {h_[2]} {h_[1]:.1f} m ahead"
        slow_h = [h_ for h_ in hazards if all(h_ is not q for q in in_lane)]
        if slow_h:
            v_t = min(v_t, 5.0 if min(h_[1] for h_ in slow_h) > 6 else 3.5)
            reason = reason or f"{slow_h[0][2]} near the path"
        if stop_h:
            v_t = 0.0
            clear_since = None
            if stopped_for is None:
                stopped_for = stop_h[0][2]
                log(f"STOP: {stopped_for} on the path {stop_h[0][1]:.1f} m ahead", t)
        elif stopped_for is not None:
            clear_since = clear_since or t
            v_t = 0.0
            if t - clear_since > CLEAR_FOR:
                log(f"path clear again ({stopped_for} gone), moving on", t)
                stopped_for = None
        # merge point: stop, look along the road, go when clear
        if wait_merge and merges and idx >= merges[0] - 3:
            road_busy = [h_ for h_ in hazards if h_[1] < 9]
            if state != "merge":
                state = "merge"
                merge_t = t
                log("at the road edge: checking the road before joining", t)
            v_t = 0.0
            if not road_busy and bot.v < 0.05 and t - merge_t > 1.0:
                log("road clear, joining the road", t)
                merges.pop(0)
                state = "drive"
        # acceleration limits
        # never crawl: any slow-down stays at 5 km/h or more; only a real stop (something in our path, the
        # ultrasonic e-stop, waiting at the road edge, arriving) goes below that
        must_stop = bool(stop_h) or stopped_for is not None or (t < yield_until and yield_gap < 4.0)             or state == "merge" or remaining < 3.0 or (off_road is not None and off_road < 2.5)
        if not must_stop and v_t < V_MIN:
            v_t = V_MIN
        if v_t > bot.v:
            bot.v = min(v_t, bot.v + 1.5 * bot.dt)
        else:
            bot.v = max(v_t, bot.v - DECEL * bot.dt)

        # ---- steering: pure pursuit
        Ld = float(np.clip(1.0 + 0.6 * abs(bot.v), 1.2, 4.5))
        k = int(np.searchsorted(cum, cum[idx] + Ld))
        tgt = path[min(k, len(path) - 1)]
        dx, dy = tgt[0] - bot.x, tgt[1] - bot.y
        alpha = math.atan2(dy, dx) - bot.yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        delta = math.atan2(2 * bot.WB * math.sin(alpha), max(Ld, 0.5))
        bot.drive(bot.v, delta)

        truth = bot.safety_log()
        if t - last_log >= 0.5:
            last_log = t
            near = min(hazards, key=lambda q: q[0])[2] if hazards else ""
            writer.writerow([f"{t:.1f}", leg["goal"], f"{bot.x:.2f}", f"{bot.y:.2f}", f"{truth[0]:.2f}",
                             f"{truth[1]:.2f}", f"{bot.v:.2f}", reason or ("stopped" if v_t == 0 else ""), near])
            writer_file.flush()
        if remaining < 0.15 and bot.v < 0.05:
            bot.drive(0, 0)
            err = math.hypot(truth[0] - path[-1][0], truth[1] - path[-1][1])
            log(f"ARRIVED at {leg['label']} in {t - t_leg:.0f} s (stopped {err:.2f} m from the target point)", t)
            return True
        if t - t_leg > 900:
            log(f"giving up on {leg['label']}: took too long", t)
            return False
    return False


def main():
    bot = Bot()
    with open(os.path.join(HERE, "mission.json")) as f:
        mission = json.load(f)
    open(os.path.join(HERE, "bot_log.txt"), "w").close()
    bot.init_pose()
    t = bot.time()
    start = mission.get("start", "road")
    spot = start if start in M.SLOTS else None
    log(f"mission: start {start}, stops {mission['stops']}, park {mission.get('park')}", t)
    out = open(os.path.join(HERE, "run_log.csv"), "w", newline="")
    writer = csv.writer(out)
    writer.writerow(["t", "leg", "x_est", "y_est", "x_true", "y_true", "v", "reason", "hazard"])
    if os.path.exists(os.path.join(HERE, "record")):
        vid = os.path.join(os.path.dirname(os.path.dirname(HERE)), "campus_bot_mission.mp4")
        bot.r.movieStartRecording(vid, 1280, 720, 0, 90, 4, False)      # 4x fast-forward
        log(f"recording the mission to {vid} (4x speed)", t)
    goals = [(g, None) for g in mission["stops"]] + ([(mission["park"], 0)] if mission.get("park") else [])
    state = {"spot": spot}

    def run_goal(g, hold):
        """drive to one goal (place name, slot name or {"x","y"}), then wait `hold` seconds there."""
        if isinstance(g, dict) and "hold" in g and hold is None:
            hold = g["hold"]
        if P.gps_goal(g):
            (a, b), _, q, d = P.snap_to_road(g["x"], g["y"])
            log(f"GPS goal ({g['x']:.1f}, {g['y']:.1f}) -> nearest black road point ({q[0]:.1f}, {q[1]:.1f}), "
                f"{d:.1f} m away", bot.time())
        leg = P.plan_leg((bot.x, bot.y), bot.yaw, state["spot"], g)
        log(f"heading to {leg['label']} ({np.sum(np.linalg.norm(np.diff(leg['path'], axis=0), axis=1)):.0f} m)", bot.time())
        ok = follow(bot, leg, writer, writer_file=out)
        if not ok:
            return False
        state["spot"] = g if P.is_open(g) else None
        gx, gy = bot.gps.getValues()[:2]
        hold = PAUSE_AT_STOP if hold is None else float(hold)
        log(f"   GPS now reads ({gx:.1f}, {gy:.1f}); holding here {hold:.0f} s", bot.time())
        t0 = bot.time()
        while bot.time() - t0 < hold:
            bot.drive(0, 0)
            bot.step()
            bot.update_pose()
            bot.safety_log()
        return True

    ok_all = True
    for g, hold in goals:
        ok = run_goal(g, hold)
        ok_all &= ok
        if not ok:
            break
    d, who = bot.min_person
    log(f"MISSION {'COMPLETE' if ok_all else 'FAILED'}. closest any person/cyclist came to the bot: {d:.2f} m ({who})",
        bot.time())
    out.close()
    if os.path.exists(os.path.join(HERE, "record")):
        bot.r.movieStopRecording()
        while not bot.r.movieIsReady() and bot.step():
            pass
        log("video saved", bot.time())
    if os.path.exists(os.path.join(HERE, "autoquit")):
        bot.r.simulationQuit(0 if ok_all else 1)
    # ---- live command mode: type commands in bot_cmd.py (they arrive through commands.txt)
    cmd_file = os.path.join(HERE, "commands.txt")
    open(cmd_file, "w").close()
    log("READY for commands (run bot_cmd.py in the campus-sim folder)", bot.time())
    pos = 0
    while bot.step():
        bot.drive(0, 0)
        bot.update_pose()
        with open(cmd_file, encoding="utf-8") as f:
            f.seek(pos)
            lines = f.readlines()
            pos = f.tell()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                g, hold = json.loads(line)
            except Exception:
                log(f"could not read command: {line}", bot.time())
                continue
            log(f"COMMAND: go to {P.goal_label(g)}, hold {hold if hold is not None else PAUSE_AT_STOP} s", bot.time())
            if run_goal(g, hold):
                log("done - waiting for the next command", bot.time())


if __name__ == "__main__":
    main()
