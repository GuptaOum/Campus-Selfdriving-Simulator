"""Always-on-top command box for the campus bot (sits in front of the Webots window).

    pythonw bot_cmd_gui.py

Type a command and press Enter (or click Send):
    goto canteen hold 10     goto 40 176 hold 5     park R1
"""
import json
import os
import sys
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
CTRL = os.path.join(HERE, "controllers", "campus_drive")
sys.path.insert(0, CTRL)
import campus_map as M  # noqa: E402

CMD = os.path.join(CTRL, "commands.txt")
LOG = os.path.join(CTRL, "bot_log.txt")
SHOW = ("heading", "ARRIVED", "STOP", "PASSING", "passed", "YIELD", "EMERGENCY", "COMMAND", "done", "READY",
        "holding", "GPS goal", "giving up")
NAMES = {**{k: k for k in M.DESTINATIONS}, **{k.lower(): k for k in M.SLOTS}}

root = tk.Tk()
root.title("Campus bot - commands")
root.attributes("-topmost", True)
root.geometry("520x360+20+60")
root.configure(bg="#1e1f24")

tk.Label(root, text="Command  (e.g.  goto canteen hold 10   |   goto 40 176 hold 5   |   park R1)",
         fg="#c8c8c8", bg="#1e1f24", font=("Segoe UI", 9)).pack(anchor="w", padx=8, pady=(8, 2))
row = tk.Frame(root, bg="#1e1f24")
row.pack(fill="x", padx=8)
entry = tk.Entry(row, font=("Consolas", 13), bg="#2b2d35", fg="white", insertbackground="white")
entry.pack(side="left", fill="x", expand=True, ipady=4)
status = tk.Label(root, text="", fg="#8fd18f", bg="#1e1f24", font=("Segoe UI", 9))

quick = tk.Frame(root, bg="#1e1f24")
quick.pack(fill="x", padx=8, pady=4)
logbox = tk.Text(root, height=12, bg="#121317", fg="#d6d6d6", font=("Consolas", 9), wrap="word")


def send_text(text):
    words = text.strip().split()
    if not words:
        return
    cmd = words[0].lower()
    hold = None
    if "hold" in words:
        k = words.index("hold")
        try:
            hold = float(words[k + 1])
        except (IndexError, ValueError):
            status.config(text="hold needs a number of seconds", fg="#ff8080")
            return
        words = words[:k]
    args = words[1:]
    if cmd not in ("goto", "go", "park"):
        status.config(text="use: goto <place|x y> [hold s]   or   park <slot>", fg="#ff8080")
        return
    if cmd == "park" and hold is None:
        hold = 0
    try:
        if len(args) == 2:
            goal = {"x": float(args[0]), "y": float(args[1])}
        elif len(args) == 1 and args[0].lower() in NAMES:
            goal = NAMES[args[0].lower()]
        else:
            raise ValueError
    except ValueError:
        status.config(text="unknown place - use a button below or GPS x y", fg="#ff8080")
        return
    with open(CMD, "a", encoding="utf-8") as f:
        f.write(json.dumps([goal, hold]) + "\n")
    status.config(text=f"sent: {text.strip()}", fg="#8fd18f")
    entry.delete(0, "end")


def on_send(_=None):
    send_text(entry.get())


tk.Button(row, text="Send", command=on_send, bg="#3a7bd5", fg="white", relief="flat", padx=12).pack(side="left", padx=(6, 0))
entry.bind("<Return>", on_send)
for i, (key, label) in enumerate([("canteen", "Canteen"), ("h_block", "H-Block"), ("chemical_block", "Chemical"),
                                  ("faculty_houses", "Faculty"), ("girls_hostel", "Girls Hostel"),
                                  ("main_portico", "Portico"), ("R1", "Park R1")]):
    pre = "park" if key == "R1" else "goto"
    tk.Button(quick, text=label, relief="flat", bg="#33363f", fg="white", padx=6,
              command=lambda k=key, p=pre: (entry.delete(0, "end"), entry.insert(0, f"{p} {k} hold 5"),
                                            entry.focus_set())).grid(row=0, column=i, padx=2)
status.pack(anchor="w", padx=8)
logbox.pack(fill="both", expand=True, padx=8, pady=(2, 8))

pos = [os.path.getsize(LOG) if os.path.exists(LOG) else 0]
if os.path.exists(LOG):
    with open(LOG, encoding="utf-8", errors="replace") as f:
        for line in f.read().splitlines()[-4:]:
            logbox.insert("end", line + "\n")


def poll():
    try:
        if os.path.exists(LOG):
            size = os.path.getsize(LOG)
            if size < pos[0]:
                pos[0] = 0
            if size > pos[0]:
                with open(LOG, encoding="utf-8", errors="replace") as f:
                    f.seek(pos[0])
                    for line in f.read().splitlines():
                        if any(k in line for k in SHOW):
                            logbox.insert("end", line + "\n")
                    pos[0] = f.tell()
                logbox.see("end")
    finally:
        root.after(500, poll)


poll()
entry.focus_set()
root.mainloop()
