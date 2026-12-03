"""Moves the cyclist model along a waypoint loop at constant speed - and does not ride through the campus bot:
when the bot is ahead on its line it swerves around it (or slows down and waits if it is too close)."""
import math
import sys

from controller import Supervisor

traj, speed = [], 4.0
trigger = None
avoid_bot = False
for a in sys.argv[1:]:
    if a.startswith("--trajectory="):
        for pt in a.split("=", 1)[1].split(","):
            x, y = pt.split()
            traj.append((float(x), float(y)))
    elif a.startswith("--speed="):
        speed = float(a.split("=", 1)[1])
    elif a.lstrip("-") == "avoid-bot":
        avoid_bot = True
    elif a.lstrip("-").startswith("trigger="):                 # "x y radius [south|north|east|west]": wait for the bot
        trigger = a.split("=", 1)[1].split()

robot = Supervisor()
dt = int(robot.getBasicTimeStep())
me = robot.getSelf()
trans = me.getField("translation")
rot = me.getField("rotation")
# things to ride around: the campus bot (moving) and parked cars / barricades on the road (fixed)
avoid = []
root = robot.getRoot().getField("children")
for i in range(root.getCount()):
    n = root.getMFNode(i)
    f = n.getField("name")
    nm = f.getSFString() if f else ""
    if nm.startswith("road car") or nm.startswith("road block"):     # NOT the bot: the bot must give way
        avoid.append((nm, n))
bot = None
for i in range(root.getCount()):
    n = root.getMFNode(i)
    f = n.getField("name")
    if f and f.getSFString() == "campus_bot":
        bot = n
started = trigger is None
if avoid_bot and bot is not None:
    avoid.append(("campus_bot", bot))

legs = [math.dist(traj[i], traj[(i + 1) % len(traj)]) for i in range(len(traj))]
total = sum(legs)
s = 0.0          # distance travelled along the loop
side = 0.0       # current sideways offset (m, + = left)
SWERVE = 1.6     # how far to move aside to pass the bot


def at(sv):
    sv %= total
    i = 0
    while sv > legs[i]:
        sv -= legs[i]
        i += 1
    a, b = traj[i], traj[(i + 1) % len(traj)]
    f = sv / legs[i]
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), math.atan2(b[1] - a[1], b[0] - a[0])


while robot.step(dt) != -1:
    h = dt / 1000.0
    (x, y), yaw = at(s)
    v = speed
    if not started:
        v = 0.0
        if bot is not None:
            bp, bv = bot.getPosition(), bot.getVelocity()
            tx, ty, tr = float(trigger[0]), float(trigger[1]), float(trigger[2])
            dirn = trigger[3] if len(trigger) > 3 else ""
            moving = {"south": bv[1] < -0.5, "north": bv[1] > 0.5, "east": bv[0] > 0.5,
                      "west": bv[0] < -0.5}.get(dirn, True)
            if math.hypot(bp[0] - tx, bp[1] - ty) < tr and moving:
                started = True
                print(f"{robot.getName()}: the bot is coming - starting towards it", flush=True)
    want_side = 0.0
    for nm, node in avoid:
        bp = node.getPosition()
        dx, dy = bp[0] - x, bp[1] - y
        ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
        lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)       # + = it is to our left
        reach = 2.8 if nm.startswith("road") else 1.5             # a parked car is long: start earlier, end later
        if -reach < ahead < 9.0 + reach and abs(lateral - side) < 1.8:
            # keep-left traffic: the road centre is always on our right, so only ever swerve right (towards the
            # centre / other lane); never off the road edge. If the thing is already on our right, just wait.
            if nm == "campus_bot":
                # a rider steers round the oncoming car: to the side away from it, slowing a little
                want_side = -SWERVE if lateral >= 0 else SWERVE
                v = min(v, 3.0)
            else:
                want_side = -SWERVE if lateral >= -0.6 else 0.0
                if want_side == 0.0 and ahead < 4.0:
                    v = 0.0
            if nm != "campus_bot" and ahead < 3.0 and abs(side - want_side) > 0.6:
                v = 0.0                                              # too close to get round yet: wait
            elif ahead < 6.0:
                v = min(v, 2.0)
    side += max(-1.2 * h, min(1.2 * h, want_side - side))           # move sideways smoothly
    s += v * h
    (x, y), yaw = at(s)
    trans.setSFVec3f([x - side * math.sin(yaw), y + side * math.cos(yaw), 0.0])
    rot.setSFRotation([0, 0, 1, yaw])
