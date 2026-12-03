"""Type driving commands for the campus bot while Webots is running.

    python bot_cmd.py

Commands
    goto <place> [hold <seconds>]      e.g.  goto canteen hold 10
    goto <x> <y> [hold <seconds>]      e.g.  goto 40 176 hold 5      (GPS metres: x east, y north)
    park <slot>                        e.g.  park R1
    places                             list the places and parking slots
    quit

The bot finishes its current mission first, then carries out the commands in the order you type them.
Its replies (heading to..., ARRIVED..., STOP..., PASSING...) are printed here as they happen.
"""
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CTRL = os.path.join(HERE, "controllers", "campus_drive")
sys.path.insert(0, CTRL)
import campus_map as M  # noqa: E402

CMD = os.path.join(CTRL, "commands.txt")
LOG = os.path.join(CTRL, "bot_log.txt")
SHOW = ("heading", "ARRIVED", "STOP", "PASSING", "passed", "YIELD", "EMERGENCY", "COMMAND", "done", "READY",
        "holding", "GPS goal", "MISSION", "giving up")


def follow_log():
    pos = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    while True:
        time.sleep(0.5)
        if not os.path.exists(LOG):
            continue
        size = os.path.getsize(LOG)
        if size < pos:                      # the world was reloaded: log started again
            pos = 0
        if size > pos:
            with open(LOG, encoding="utf-8", errors="replace") as f:
                f.seek(pos)
                for line in f.read().splitlines():
                    if any(k in line for k in SHOW):
                        print("\r  " + line + "\n> ", end="", flush=True)
                pos = f.tell()


def send(goal, hold):
    with open(CMD, "a", encoding="utf-8") as f:
        f.write(json.dumps([goal, hold]) + "\n")


def parse(words):
    hold = None
    if "hold" in words:
        k = words.index("hold")
        hold = float(words[k + 1])
        words = words[:k]
    return words, hold


def main():
    print(__doc__)
    threading.Thread(target=follow_log, daemon=True).start()
    names = {**{k: k for k in M.DESTINATIONS}, **{k.lower(): k for k in M.SLOTS}}
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        words = line.split()
        cmd = words[0].lower()
        try:
            if cmd == "quit":
                break
            if cmd == "places":
                for k, d in M.DESTINATIONS.items():
                    print(f"   {k:16s} {d['label']}")
                for k, d in M.SLOTS.items():
                    print(f"   {k:16s} {d['label']}")
                continue
            if cmd in ("goto", "go", "park"):
                args, hold = parse(words[1:])
                if cmd == "park":
                    hold = 0 if hold is None else hold
                if len(args) == 2 and all(a.replace(".", "", 1).replace("-", "", 1).isdigit() for a in args):
                    goal = {"x": float(args[0]), "y": float(args[1])}
                elif len(args) == 1 and args[0].lower() in names:
                    goal = names[args[0].lower()]
                else:
                    print("   unknown place - type 'places' to see them, or give GPS x y")
                    continue
                send(goal, hold)
                print(f"   sent: {cmd} {goal} hold {hold if hold is not None else 'default (4 s)'}")
                continue
            print("   commands: goto <place|x y> [hold s], park <slot>, places, quit")
        except (ValueError, IndexError):
            print("   could not read that - e.g.  goto canteen hold 10")


if __name__ == "__main__":
    main()
