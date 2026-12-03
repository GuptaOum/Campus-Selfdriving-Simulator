"""Pick where the campus bot should go by clicking on the campus map.

    python pick_gps_goals.py

* Left-click on or near a black road: adds a GPS goal (it snaps to the middle of the nearest road; the
  snapped point and its GPS reading in metres are shown).
* Right-click: removes the last goal.
* Close the window (or press Enter): saves the goals, in order, to controllers/campus_drive/mission.json.
  The bot starts outside the Main Gate and visits them one by one. Reload the world in Webots to run it.

GPS readings are in metres in the simulator's frame: x = east, y = north, origin at the Main Gate.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "controllers", "campus_drive"))
import campus_map as M  # noqa: E402
import planner as P     # noqa: E402

OUT = os.path.join(HERE, "controllers", "campus_drive", "mission.json")
goals, marks = [], []

fig, ax = plt.subplots(figsize=(9, 10))
img = plt.imread(os.path.join(HERE, "preview_topdown.png"))
# draw the roads on top so the drivable part is obvious
for a, b in M.EDGES:
    p, q = P.NODE[a], P.NODE[b]
    ax.plot([p[0], q[0]], [p[1], q[1]], color="0.15", lw=7, solid_capstyle="round", zorder=2)
for k, d in M.DESTINATIONS.items():
    x, y = M.W(*d["px"])
    ax.plot(x, y, "o", color="tab:blue", ms=5, zorder=3)
    ax.annotate(d["label"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color="tab:blue")
ax.set_aspect("equal")
ax.set_xlim(-20, 185)
ax.set_ylim(-65, 260)
ax.grid(alpha=0.3)
ax.set_xlabel("GPS x (m, east)")
ax.set_ylabel("GPS y (m, north)")
title = ax.set_title("Left-click road points to visit, right-click to undo, close window to save")
start = M.W(179, 1430)
ax.plot(*start, "g^", ms=10, zorder=4)
ax.annotate("START (outside Main Gate)", start, xytext=(6, -10), textcoords="offset points", fontsize=8, color="g")


def redraw():
    for m in marks:
        m.remove()
    marks.clear()
    for i, g in enumerate(goals):
        marks.append(ax.plot(g["x"], g["y"], "r*", ms=14, zorder=5)[0])
        marks.append(ax.annotate(f"{i + 1}", (g["x"], g["y"]), xytext=(6, 6), textcoords="offset points",
                                 fontsize=10, weight="bold", color="r"))
    fig.canvas.draw_idle()


def on_click(ev):
    if ev.inaxes != ax:
        return
    if ev.button == 3 and goals:
        goals.pop()
    elif ev.button == 1:
        (_, _), _, q, d = P.snap_to_road(ev.xdata, ev.ydata)
        if d > 15:
            title.set_text(f"Too far from a black road ({d:.0f} m) - click closer to a road")
            fig.canvas.draw_idle()
            return
        goals.append({"x": round(float(q[0]), 2), "y": round(float(q[1]), 2),
                      "name": f"GPS goal {len(goals) + 1} ({q[0]:.1f}, {q[1]:.1f})"})
        print(f"goal {len(goals)}: GPS ({q[0]:.2f}, {q[1]:.2f})  (clicked {ev.xdata:.1f}, {ev.ydata:.1f})")
    title.set_text(f"{len(goals)} goal(s). Close the window to save.")
    redraw()


def on_key(ev):
    if ev.key == "enter":
        plt.close(fig)


fig.canvas.mpl_connect("button_press_event", on_click)
fig.canvas.mpl_connect("key_press_event", on_key)
plt.show()

if goals:
    mission = {"start": "outside_main_gate", "stops": goals, "park": None}
    with open(OUT, "w") as f:
        json.dump(mission, f, indent=2)
    print(f"saved {len(goals)} GPS goals to {OUT}. Reload the world in Webots (Ctrl+Shift+R) to drive them.")
else:
    print("no goals picked, mission.json unchanged")
