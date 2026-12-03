"""Multi-object tracker for the campus bot.

Every vision frame the depth camera gives a list of objects (centre in world coordinates, label, lowest image
row). The tracker matches them to the tracks from the previous frames, estimates each one's velocity and says:
  * static      - not moving (parked car, barricade, standing person)
  * approaching - moving towards the bot
  * crossing    - moving across the bot's route
  * receding    - moving away
and predicts whether it will be on the bot's route when the bot gets there.
"""
import math

import numpy as np

MATCH_R = 1.6        # m: max jump between frames for the same object
STATIC_V = 0.6       # m/s: slower than this = static
MAX_V = 7.0          # m/s: faster than this is measurement noise, not a person or cyclist


class Track:
    _next = 1

    def __init__(self, c, label, t, row):
        self.id = Track._next
        Track._next += 1
        self.c = np.array(c, float)
        self.v = np.zeros(2)
        self.label = label
        self.t = t
        self.seen = 1
        self.row = row
        self.kind = "static"
        self.logged = None
        self.consistent = 0


class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, objs, t):
        """objs: list of dicts with 'centre', 'label', 'row'."""
        used = set()
        for tr in self.tracks:
            best, bd = None, MATCH_R
            pred = tr.c + tr.v * (t - tr.t)
            for i, o in enumerate(objs):
                if i in used:
                    continue
                d = float(np.linalg.norm(o["centre"] - pred))
                if d < bd:
                    best, bd = i, d
            if best is not None:
                o = objs[best]
                used.add(best)
                dt = max(1e-3, t - tr.t)
                vel = (o["centre"] - tr.c) / dt
                if np.linalg.norm(vel) > MAX_V:
                    vel = np.zeros(2)                 # centroid jump (more/less of it in view): not real motion
                prev = tr.v.copy()
                tr.v = 0.75 * tr.v + 0.25 * vel if tr.seen > 1 else vel * 0.3
                # direction must stay consistent for the motion to count
                if np.linalg.norm(prev) > 0.2 and np.linalg.norm(vel) > 0.2:
                    tr.consistent = tr.consistent + 1 if float(np.dot(prev, vel)) > 0 else 0
                else:
                    tr.consistent = 0
                tr.c = np.array(o["centre"], float)
                tr.t = t
                tr.seen += 1
                tr.row = o.get("row", tr.row)
                if o["label"] != "obstacle":
                    tr.label = o["label"]
        for i, o in enumerate(objs):
            if i not in used:
                self.tracks.append(Track(o["centre"], o["label"], t, o.get("row", 0)))
        self.tracks = [tr for tr in self.tracks if t - tr.t < 0.8]
        return self.tracks

    @staticmethod
    def classify(tr, bot_xy, bot_heading):
        sp = float(np.linalg.norm(tr.v))
        if sp < STATIC_V or tr.seen < 6 or tr.consistent < 4 or tr.label in ("vehicle", "obstacle"):
            return "static"
        rel = np.asarray(bot_xy) - tr.c
        towards = float(np.dot(tr.v, rel)) / (sp * max(np.linalg.norm(rel), 1e-6))
        u = tr.v / sp
        across = abs(float(bot_heading[0] * u[1] - bot_heading[1] * u[0]))
        if across > 0.6:
            return "crossing"
        return "approaching" if towards > 0.3 else "receding"

    @staticmethod
    def conflict(tr, path, cum, idx, v_bot, horizon=4.0, radius=1.4):
        """time (s) and distance along the route (m) at which this moving object is predicted to be within
        `radius` of the bot, assuming the bot keeps its speed; None if no conflict within the horizon."""
        v = max(v_bot, 1.0)
        for k in range(1, int(horizon / 0.2) + 1):
            tau = 0.2 * k
            obj = tr.c + tr.v * tau
            s = cum[idx] + v * tau
            j = min(int(np.searchsorted(cum, s)), len(path) - 1)
            if np.linalg.norm(obj - path[j]) < radius:
                return tau, s - cum[idx]
            # also: will it be standing on the route ahead of us (we would run into it later)?
            dline = np.min(np.linalg.norm(path[idx:j + 1:3] - obj, axis=1)) if j > idx else 99
            if dline < 0.9 and tau < 2.5:
                return tau, float(np.linalg.norm(obj - path[idx]))
        return None
