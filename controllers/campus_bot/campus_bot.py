"""Demo driver for the campus bot (v1: follows the route using ground-truth pose).

This only proves the world and the robot work. The real self-driving logic (camera,
obstacle and speed-bump handling) replaces follow_route() later; the camera is already enabled.
"""
import json
import math

from controller import Supervisor

CRUISE = 1.6        # m/s
LOOKAHEAD = 3.5     # m
WHEEL_R = 0.15
HALF_TRACK = 0.35

robot = Supervisor()
dt = int(robot.getBasicTimeStep())

left = robot.getDevice("left_wheel_motor")
right = robot.getDevice("right_wheel_motor")
for m in (left, right):
    m.setPosition(float("inf"))
    m.setVelocity(0.0)

camera = robot.getDevice("camera")
camera.enable(dt * 2)

with open("route.json") as f:
    data = json.load(f)
route = data["points"]
closed = data.get("closed", False)
n = len(route)
me = robot.getSelf()
idx = 0


def pose():
    p = me.getPosition()
    r = me.getOrientation()
    return p[0], p[1], math.atan2(r[3], r[0])


def ahead(i, dist):
    """walk along the route from index i until `dist` metres have been covered."""
    acc = 0.0
    j = i
    while acc < dist:
        k = (j + 1) % n if closed else min(j + 1, n - 1)
        if k == j:
            break
        acc += math.dist(route[j], route[k])
        j = k
    return route[j]


while robot.step(dt) != -1:
    x, y, yaw = pose()
    # nearest route point, searching a short window ahead of the last one
    best, bi = 1e9, idx
    for off in range(-3, 40):
        k = (idx + off) % n if closed else max(0, min(idx + off, n - 1))
        d = math.hypot(route[k][0] - x, route[k][1] - y)
        if d < best:
            best, bi = d, k
    idx = bi
    tx, ty = ahead(idx, LOOKAHEAD)
    alpha = math.atan2(ty - y, tx - x) - yaw
    alpha = math.atan2(math.sin(alpha), math.cos(alpha))
    v = CRUISE * max(0.3, 1.0 - abs(alpha))
    omega = v * 2.0 * math.sin(alpha) / LOOKAHEAD
    left.setVelocity((v - omega * HALF_TRACK) / WHEEL_R)
    right.setVelocity((v + omega * HALF_TRACK) / WHEEL_R)
