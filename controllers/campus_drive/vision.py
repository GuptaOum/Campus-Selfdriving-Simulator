"""Camera vision for the campus bot.

RGB camera  -> white lane markings (projected onto the ground) and the yellow/black speed breaker.
Depth camera -> everything standing on the road (people walking, the cyclist, cars, gate leaves, walls),
                as 3-D points in the robot frame, grouped and labelled pedestrian / cyclist / vehicle / other.
Both cameras sit on the mast 2 ft above the body, tilted down by `pitch`.
"""
import math

import numpy as np


class Vision:
    def __init__(self, cam_w, cam_h, cam_fov, rf_w, rf_h, rf_fov, cam_x, cam_z, pitch, yaw=0.0):
        self.cam_x, self.cam_z, self.pitch, self.yaw = cam_x, cam_z, pitch, yaw
        self.rgb = self._rays(cam_w, cam_h, cam_fov)
        self.rays_rf = self._rays(rf_w, rf_h, rf_fov)
        self.rf_planar = None       # decided from the first frame (planar depth or range along the ray)
        # ground lookup for RGB pixels
        d = self.rgb
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -cam_z / d[..., 2]
        self.g_ok = (d[..., 2] < -0.02) & (t > 0)
        self.gx = np.where(self.g_ok, cam_x + t * d[..., 0], np.nan)
        self.gy = np.where(self.g_ok, t * d[..., 1], np.nan)
        self.g_ok &= (self.gx < 14.0)

    def _rays(self, w, h, fov):
        f = (w / 2) / math.tan(fov / 2)
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        x = np.ones_like(u)
        y = -(u - w / 2) / f
        z = -(v - h / 2) / f
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        # camera frame -> robot frame (rotation about +y by pitch tilts the view down)
        rx = c * x + s * z
        rz = -s * x + c * z
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)          # side cameras are turned about the vertical
        rx, ry = cy * rx - sy * y, sy * rx + cy * y
        return np.stack([rx, ry, rz], axis=-1)     # (h, w, 3), x-component of the camera axis = 1 before rotation

    # ------------------------------------------------------------------ RGB
    def lane_points(self, bgra, depth=None):
        """robot-frame ground points (N,2) of white road markings between 1.5 and 11 m ahead."""
        b = bgra[..., 0].astype(np.int16)
        g = bgra[..., 1].astype(np.int16)
        r = bgra[..., 2].astype(np.int16)
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        white = (mx > 195) & ((mx - mn) < 28) & self.g_ok
        white &= (self.gx > 1.5) & (self.gx < 11.0)
        if depth is not None:
            # fusion with the depth camera: a lane marking lies ON the ground. A white car, a white wall or a
            # person's shirt is closer to the camera than the ground behind it, so it is rejected.
            dh, dw = depth.shape
            d_up = np.repeat(np.repeat(depth, bgra.shape[0] // dh, axis=0), bgra.shape[1] // dw, axis=1)
            exp = np.where(self.g_ok, (self.gx - self.cam_x) / np.maximum(self.rgb[..., 0], 1e-6), np.inf)
            white &= ~(np.isfinite(d_up) & (d_up < 0.85 * exp))
        return np.stack([self.gx[white], self.gy[white]], axis=1)

    def segment(self, bgra):
        """drivable-area segmentation of the camera image.
        Returns (drivable mask, colour image for display). Drivable = black asphalt, white/yellow road markings,
        the black/yellow speed breaker and the grey paving of the open area. Not drivable = grass, soil, the
        pale-yellow footpath, and anything else (people, cars, gates, walls, kerbs of hedges...)."""
        b = bgra[..., 0].astype(np.int16)
        g = bgra[..., 1].astype(np.int16)
        r = bgra[..., 2].astype(np.int16)
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        sat = (mx - mn)
        grey = sat < 22
        asphalt = grey & (mx < 115)
        paving = grey & (mx >= 115) & (mx < 200)
        marking = (mx >= 195) & (sat < 28)
        yellow = (r > 170) & (g > 120) & (b < 90) & ((r - b) > 110)
        # NOT drivable = ground that is clearly off the road: grass, bare soil, the pale-yellow footpath.
        # (Cars, people and other objects are the obstacle detector's job, so they do not count here.)
        grass = (g > r + 8) & (g > b + 8)
        soil = (r > g) & (g > b) & ((r - b) > 30) & ((r - b) < 95) & (mx < 175) & (mx > 70)
        footpath = (r > 195) & (g > 180) & (b > 110) & (b < 175)
        off = (grass | soil | footpath) & self.g_ok
        drivable = self.g_ok & ~off
        vis = np.zeros(bgra.shape[:2] + (3,), np.uint8)              # RGB for the Display
        vis[~self.g_ok] = (40, 40, 60)                                # above the horizon
        vis[self.g_ok & ~drivable] = (200, 40, 40)                    # not drivable: red
        vis[asphalt & self.g_ok] = (60, 160, 60)                      # road: green
        vis[(paving | marking | yellow) & self.g_ok] = (120, 220, 120)
        return drivable, vis

    def non_drivable_points(self, drivable):
        """robot-frame ground points (N,2) of pixels that are NOT drivable, 1.5-10 m ahead."""
        m = self.g_ok & ~drivable & (self.gx > 1.5) & (self.gx < 10.0)
        return np.stack([self.gx[m], self.gy[m]], axis=1)

    def speed_breaker(self, bgra):
        """distance (m) to the yellow/black speed breaker in front of the bot, or None."""
        b = bgra[..., 0].astype(np.int16)
        g = bgra[..., 1].astype(np.int16)
        r = bgra[..., 2].astype(np.int16)
        yellow = (r > 170) & (g > 120) & (b < 90) & ((r - b) > 110) & self.g_ok
        yellow &= (np.abs(self.gy) < 2.0) & (self.gx < 9.0)
        if yellow.sum() < 25:
            return None
        return float(np.percentile(self.gx[yellow], 5))

    # ------------------------------------------------------------------ depth
    def obstacle_points(self, depth, roll=0.0, pitch=0.0):
        """robot-frame points (N,3) of things standing 0.25-2.4 m above the ground, up to 14 m away."""
        d = depth.astype(np.float32)
        d[~np.isfinite(d)] = 0.0          # sky: no return
        if self.rf_planar is None:
            self.rf_planar = self._decide_depth_model(d)
        rays = self.rays_rf
        if self.rf_planar:
            # depth measured along the camera axis: the axis component of each ray is 1
            k = d
        else:
            k = d / np.linalg.norm(rays, axis=-1)
        valid = np.isfinite(k) & (k > 0.2) & (k < 19.5)
        px = self.cam_x + k * rays[..., 0]
        py = k * rays[..., 1]
        pz = self.cam_z + k * rays[..., 2]
        # level the points with the body roll/pitch from the IMU (the car tilts over the speed breaker and when
        # braking, which would otherwise make the road itself look like an obstacle)
        cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
        y1 = cr * py - sr * pz
        z1 = sr * py + cr * pz
        x2 = cp * px + sp * z1
        z2 = -sp * px + cp * z1
        px, py, pz = x2, y1, z2
        near_cut = 1.4 if self.yaw == 0.0 else 0.0                # side cameras look beside the car
        m = valid & (pz > 0.3) & (pz < 2.4) & (px > near_cut) & (px < 14.0) & (np.hypot(px, py) > 1.0)
        rows = np.broadcast_to(np.arange(d.shape[0])[:, None], d.shape)
        return np.stack([px[m], py[m], pz[m], rows[m].astype(np.float32)], axis=1)

    def _decide_depth_model(self, d):
        """pick the depth interpretation that makes the flat ground in the lower image flattest."""
        h = d.shape[0]
        rows = slice(int(h * 0.8), h)
        best, best_v = True, None
        for planar in (True, False):
            k = d[rows] if planar else d[rows] / np.linalg.norm(self.rays_rf[rows], axis=-1)
            z = self.cam_z + k * self.rays_rf[rows][..., 2]
            z = z[np.isfinite(z) & (np.abs(z) < 1.0)]
            if z.size < 50:
                continue
            v = float(np.median(np.abs(z)))
            if best_v is None or v < best_v:
                best, best_v = planar, v
        return best

    @staticmethod
    def classify(points_world):
        """group obstacle points (world x, y, z) on a 0.5 m grid and label each group."""
        if len(points_world) == 0:
            return []
        cells = {}
        keys = np.floor(points_world[:, :2] / 0.5).astype(int)
        for k, p in zip(map(tuple, keys), points_world):
            cells.setdefault(k, []).append(p)
        # flood-fill neighbouring cells into objects
        seen, objs = set(), []
        for k in cells:
            if k in seen:
                continue
            stack, comp = [k], []
            seen.add(k)
            while stack:
                c = stack.pop()
                comp.append(c)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (c[0] + dx, c[1] + dy)
                        if n in cells and n not in seen:
                            seen.add(n)
                            stack.append(n)
            pts = np.array([p for c in comp for p in cells[c]])
            if len(pts) < 12:
                continue
            ext = pts[:, :2].max(0) - pts[:, :2].min(0)
            size, top = float(ext.max()), float(pts[:, 2].max())
            # people and cyclists are taller than a car roof (heads at 1.6-1.9 m); a car seen from behind is
            # ~1.75 m wide and ~1.45 m high, from the side longer
            if size >= 1.2 and top < 1.62:
                label = "vehicle"
            elif 1.0 <= size <= 2.6 and top >= 1.62:
                label = "cyclist"
            elif size < 1.2 and top >= 1.4:
                label = "pedestrian"
            else:
                label = "obstacle"
            objs.append({"label": label, "centre": pts[:, :2].mean(0), "points": pts[:, :2], "top": top,
                         "row": float(pts[:, 3].max()) if pts.shape[1] > 3 else 0.0})
        return objs
