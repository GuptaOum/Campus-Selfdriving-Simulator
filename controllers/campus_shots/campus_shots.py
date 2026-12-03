"""Takes the README screenshots: moves the bot and the 3-D view to each scene and saves the view as a PNG."""
import math
import os

import numpy as np
from controller import Supervisor

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "screenshots")


def W(u, v):
    return (u - 190) * 0.25, (1205 - v) * 0.25


# name, bot (u, v, heading deg), camera (u, v, z), target (u, v, z)
SHOTS = [
    ("01_campus_overview", (179, 1300, 90), (760, 980, 150), (480, 330, 0)),
    ("02_campus_core", (457, 478, 90), (430, 760, 95), (480, 380, 0)),
    ("03_main_gate", (179, 1300, 90), (186, 1350, 3.2), (185, 1205, 1.2)),
    ("04_bot_closeup", (179, 1100, 90), (166, 1120, 2.4), (179, 1098, 0.7)),
    ("05_passing_parked_car", (190, 1018, 90), (172, 1062, 4.0), (184, 1000, 0.8)),
    ("06_gate2_junction", (179, 600, 90), (205, 650, 7.0), (185, 515, 0.5)),
    ("07_aitd_portico", (457, 480, 90), (457, 530, 5.0), (457, 455, 2.5)),
    ("08_grey_open_area_parking", (700, 450, 0), (640, 580, 32.0), (610, 430, 0)),
    ("09_canteen", (165, 746, 90), (215, 790, 7.0), (150, 735, 2.0)),
    ("10_h_block_chemical_block", (171, 330, 90), (165, 430, 14.0), (165, 270, 2.0)),
    ("11_faculty_houses", (842, 380, 90), (848, 480, 14.0), (848, 320, 2.0)),
    ("12_girls_hostel", (842, 220, 90), (848, 290, 16.0), (848, 110, 2.0)),
    ("13_main_road_aerial", (179, 900, 90), (140, 1010, 32.0), (185, 830, 0)),
    ("14_top_ring_hostels", (300, 66, 0), (300, 150, 28.0), (420, 55, 0)),
    ("15_bottom_ring_open_area", (300, 511, 0), (230, 570, 20.0), (480, 490, 0)),
    ("16_driver_view_gate2", (179, 620, 90), (179, 650, 2.6), (179, 560, 1.0)),
    ("17_rounded_corner", (177, 500, 90), (235, 545, 15.0), (175, 492, 0)),
]

sup = Supervisor()
dt = int(sup.getBasicTimeStep())
me = sup.getSelf()
root = sup.getRoot().getField("children")
vp = next(root.getMFNode(i) for i in range(root.getCount()) if root.getMFNode(i).getTypeName() == "Viewpoint")
vp.getField("follow").setSFString("")
z0 = me.getField("translation").getSFVec3f()[2]


def look(cam, target):
    f = np.array(target, float) - np.array(cam, float)
    f /= np.linalg.norm(f)
    l = np.cross([0, 0, 1], f)
    l /= np.linalg.norm(l)
    u = np.cross(f, l)
    R = np.column_stack([f, l, u])
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(axis)
    axis = axis / n if n > 1e-9 else np.array([0, 0, 1.0])
    return [*axis, ang]


for _ in range(int(20000 / dt)):          # let the walkers and cyclists spread out first
    sup.step(dt)
for name, (bu, bv, bh), (cu, cv, cz), (tu, tv, tz) in SHOTS:
    bx, by = W(bu, bv)
    me.getField("translation").setSFVec3f([bx, by, z0])
    me.getField("rotation").setSFRotation([0, 0, 1, math.radians(bh)])
    me.resetPhysics()
    cam = (*W(cu, cv), cz)
    tgt = (*W(tu, tv), tz)
    vp.getField("position").setSFVec3f(list(cam))
    vp.getField("orientation").setSFRotation(look(cam, tgt))
    for _ in range(6):
        sup.step(dt)
    sup.exportImage(os.path.join(OUT, name + ".png"), 92)
    for _ in range(3):
        sup.step(dt)
    print("saved", name, flush=True)
sup.simulationQuit(0)
